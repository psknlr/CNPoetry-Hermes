"""ToolRegistry：只读能力代理（capability broker）。

调用管线：未知工具默认拒绝 → 参数矫治（"6"→6、"月"→["月"]）→ JSON-Schema
子集校验 → 执行 → 输出形状与大小护栏 → 证据层标注 → 环形审计日志。
ScopedRegistry 是最小权限包装：角色只见白名单工具，越权调用直接拒绝。
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from ..apps.engine import Engine
from ..health import assert_ready

MAX_RESULT_BYTES = 400_000


class Tool:
    def __init__(self, name: str, description: str, parameters: Dict, func: Callable[..., Dict]):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.func = func

    def spec(self) -> Dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters}}


MAX_STRING_ARG = 500


def _coerce(value, typ):
    if typ == "integer" and isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    if typ == "boolean" and isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "是")
    if typ == "array" and isinstance(value, str):
        return [x.strip() for x in value.replace("，", ",").split(",") if x.strip()]
    if typ == "array" and isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return value


class ToolRegistry:
    def __init__(self, engine: Optional[Engine] = None):
        assert_ready("ToolRegistry")
        from ..apps.engine import get_engine
        self.engine = engine or get_engine()
        self._tools: Dict[str, Tool] = {}
        self.audit: List[Dict] = []
        self._register_all()

    # ── 注册 ─────────────────────────────────────────────────────
    def _register_all(self) -> None:
        e = self.engine

        def add(name, desc, props, func, required=None):
            self._tools[name] = Tool(name, desc, {
                "type": "object", "properties": props, "required": required or []}, func)

        add("poetry_search", "检索诗词原文（BM25+结构化过滤+意象扩展）。返回带 poem_id 与引句的命中列表。",
            {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
             "dynasty": {"type": "string"}, "author": {"type": "string"},
             "genre": {"type": "string"}, "cipai": {"type": "string"},
             "expand": {"type": "boolean"}},
            lambda query="", top_k=8, dynasty="", author="", genre="", cipai="", expand=False:
                {"hits": e.rag.search(query, top_k=top_k, dynasty=dynasty, author=author,
                                      genre=genre, cipai=cipai, expand=bool(expand))},
            required=["query"])
        add("poetry_poem", "按 poem_id 或《题名》取作品全息（原文A/计量B/旁证C/外部分析D/互文）。",
            {"poem_ref": {"type": "string"}},
            lambda poem_ref="": e.explain_poem(poem_ref), required=["poem_ref"])
        add("poetry_match", "情境荐诗：按心境/场景/意象推荐作品，逐条带证据引句。",
            {"mood": {"type": "string"}, "imagery": {"type": "array"},
             "themes": {"type": "array"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 20}},
            lambda mood="", imagery=None, themes=None, top_k=6:
                e.match(mood, imagery, themes, top_k))
        add("poetry_differential", "多首作品对比鉴赏（体裁/意象/题材/情感/互文逐轴对比）。",
            {"poem_refs": {"type": "array"}, "query": {"type": "string"}},
            self._differential)
        add("poetry_imagery", "意象档案：跨诗归纳的情感关联、共现意象与证据链。",
            {"imagery": {"type": "string"}},
            lambda imagery="": ({"imagery_profile": e.imagery_profiles[imagery]}
                                if imagery in e.imagery_profiles
                                else {"error": f"无意象档案「{imagery}」",
                                      "available": list(e.imagery_profiles)[:30]}),
            required=["imagery"])
        add("poetry_metrics", "格律计量（B层）：体裁判定、句式、韵脚位置字。",
            {"poem_ref": {"type": "string"}}, self._metrics, required=["poem_ref"])
        add("poetry_cipai", "词牌全景：龙榆生词谱权威层（定格/变格/异名）+ 语料归纳定格 + 全部例词。",
            {"cipai": {"type": "string"}}, self._cipai, required=["cipai"])
        add("poetry_author", "诗人档案（支持字号别名：苏东坡→苏轼）：作品数、高频意象、题材与小传。",
            {"author": {"type": "string"}}, self._author, required=["author"])
        add("poetry_feihua", "飞花令：校验对方句是否语料实有并回一句含令字的原句应对。",
            {"char": {"type": "string"}, "user_line": {"type": "string"},
             "round_no": {"type": "integer"}},
            lambda char="", user_line="", round_no=0:
                e.feihua(char, user_line=user_line, round_no=int(round_no or 0)),
            required=["char"])
        add("poetry_theme", "题材档案：定义、标记词、朝代分布与例证。",
            {"theme": {"type": "string"}},
            lambda theme="": ({"theme_profile": e.theme_profiles[theme]}
                              if theme in e.theme_profiles
                              else {"error": f"无题材档案「{theme}」", "available": list(e.theme_profiles)}),
            required=["theme"])
        add("poetry_rhyme", "韵伴查询（语料归纳，非平水韵）：按字或按作品查韵组。",
            {"char": {"type": "string"}, "poem_ref": {"type": "string"}},
            lambda char="", poem_ref="": e.rhyme_query(char, poem_ref))
        add("poetry_intertext", "互文检测：作品或诗句的逐字复用（重出互见/袭用/化用）。",
            {"poem_ref": {"type": "string"}, "text": {"type": "string"}},
            lambda poem_ref="", text="": e.intertext_query(poem_ref, text))
        add("poetry_teach", "教学：题材/体裁/意象/诗人四类主题的结构化课程。",
            {"topic": {"type": "string"}}, lambda topic="": e.teach(topic), required=["topic"])
        add("poetry_external_analysis", "外部LLM分析（D层）：PoetryMTEB 数据集对该诗的意图/题材/情感分析。",
            {"poem_ref": {"type": "string"}}, self._external, required=["poem_ref"])
        add("poetry_gloss", "字义训诂（C层）：说文解字本义（部首/反切/释文）与尔雅训释组。",
            {"chars": {"type": "string"}, "poem_ref": {"type": "string"}},
            lambda chars="", poem_ref="": e.gloss_query(chars, poem_ref))
        add("poetry_research", "研究端：意象共现网络、朝代分布、情感×意象矩阵。",
            {"topic": {"type": "string"}}, lambda topic="": e.research(topic))
        add("poetry_stats", "语料与规则库统计。", {}, lambda: {"stats": e.stats()})
        add("poetry_scene", "诗境：逐句多层注解（意象/情感/平仄/典故）+ 情感曲线 + 对仗。",
            {"poem_ref": {"type": "string"}},
            lambda poem_ref="": e.scene(poem_ref), required=["poem_ref"])
        add("poetry_allusion", "典故检测（精选种子图谱）：出处与常用义。",
            {"text": {"type": "string"}, "poem_ref": {"type": "string"}},
            self._allusion)
        add("poetry_compose", "创作实验室（今人拟作辅助）：平仄模板/韵部候选/意象建议。",
            {"genre": {"type": "string"}, "rhyme_char": {"type": "string"},
             "mood": {"type": "string"}, "avoid_imagery": {"type": "array"}},
            lambda genre="七绝", rhyme_char="", mood="", avoid_imagery=None:
                __import__("hermes_poetry.apps.compose", fromlist=["compose_helper"])
                .compose_helper(genre, rhyme_char, mood, avoid_imagery, self.engine))
        add("poetry_check_draft", "创作草稿检查：平仄/律则/撞句提醒（今人拟作）。",
            {"lines": {"type": "array"}},
            lambda lines=None: __import__("hermes_poetry.apps.compose", fromlist=["check_draft"])
                .check_draft(lines or []), required=["lines"])

        # ── 神经-符号耦合（nesy）：四通道感知 × 能量/软逻辑耦合 × 约束生成 ──
        add("poetry_nesy_analyze",
            "神经-符号耦合分析：音韵（广韵声纽/摄/韵尾、声情关联）×语义（PPMI、情感融合）×"
            "语言（节奏切分、对仗）×统计（KN语言模型、文体归属）四通道感知，"
            "System1 能量判别 + System2 软逻辑规则双系统裁决。poem_ref 或 text 二选一。",
            {"poem_ref": {"type": "string"}, "text": {"type": "string"}},
            self._nesy_analyze)
        add("poetry_nesy_compose",
            "神经-符号约束创作（今人拟作）：格律约束程序→符号掩码集束解码→验证器栈→最小编辑修复→能量重排。",
            {"genre": {"type": "string"}, "theme": {"type": "string"},
             "keywords": {"type": "array"}, "rhyme_char": {"type": "string"},
             "qishi": {"type": "string"}},
            self._nesy_compose)
        add("poetry_nesy_critique",
            "神经-符号诊稿：对用户草稿做格律/押韵/原创性验证与四通道诊断，给最小编辑修改建议（不改原稿）。",
            {"lines": {"type": "array"}, "genre": {"type": "string"}},
            self._nesy_critique, required=["lines"])
        add("poetry_nesy_optimize",
            "神经-符号迭代优化：评审（硬约束+诗性/规则/主题/典型度/新颖度）→带坐标的文本梯度→"
            "本地算子（UCB 自适应）或大模型（OPRO 式历史轨迹）提议→验证器守门→约束支配选择，多轮直至停滞。"
            "给 lines 为润色模式（改动比例受限，只出建议稿）；否则按 genre/theme 创作后迭代。",
            {"genre": {"type": "string"}, "theme": {"type": "string"}, "keywords": {"type": "array"},
             "lines": {"type": "array"}, "rounds": {"type": "integer", "minimum": 1, "maximum": 12},
             "rhyme_char": {"type": "string"}},
            self._nesy_optimize)
        add("poetry_nesy_char",
            "字的四通道档案：广韵音系（声纽/摄/等/开合/韵尾）、PPMI 语义近邻、词类范畴、位置偏好与常见后继字。",
            {"char": {"type": "string"}, "k": {"type": "integer", "minimum": 3, "maximum": 30}},
            self._nesy_char, required=["char"])

    def _nesy(self):
        from ..nesy.harness import get_harness
        return get_harness()

    def _nesy_analyze(self, poem_ref="", text="") -> Dict:
        if not poem_ref and not text:
            return self.engine.err("MISSING_ARG", "需提供 poem_ref 或 text")
        from ..nesy.harness import compact
        return compact(self._nesy().analyze(ref=poem_ref, text=text))

    def _nesy_compose(self, genre="七绝", theme="", keywords=None, rhyme_char="", qishi="") -> Dict:
        from ..nesy.harness import compact
        return compact(self._nesy().compose(genre, theme, keywords or [], rhyme_char, qishi))

    def _nesy_critique(self, lines=None, genre="") -> Dict:
        from ..nesy.harness import compact
        return compact(self._nesy().critique(lines or [], genre))

    def _nesy_optimize(self, genre="", theme="", keywords=None, lines=None, rounds=None,
                       rhyme_char="") -> Dict:
        from ..nesy.harness import compact
        from ..nesy.optimizer import make_config
        return compact(self._nesy().optimize(genre, theme, keywords or [], draft=lines or None,
                                             rhyme_char=rhyme_char, config=make_config(rounds=rounds)))

    def _nesy_char(self, char="", k=10) -> Dict:
        return self._nesy().char_profile(char, k)

    def _allusion(self, text="", poem_ref="") -> Dict:
        from ..induce.allusions import detect_allusions
        if poem_ref:
            p, err = self.engine.require_unique(poem_ref)
            if err:
                return err
            return {"poem_id": p.poem_id, "allusions": detect_allusions(p.text)}
        return {"allusions": detect_allusions(text)} if text else \
            self.engine.err("MISSING_ARG", "需提供 text 或 poem_ref")

    # ── 复合处理器 ───────────────────────────────────────────────
    def _differential(self, poem_refs=None, query="") -> Dict:
        refs = list(poem_refs or [])
        if not refs and query:
            import re as _re
            refs = [f"《{t}》" for t in _re.findall(r"[《〈]([^》〉]{1,20})[》〉]", query)]
        if len(refs) < 2 and query:
            # 已解析的题名保留，检索命中只补足缺口（不整组替换）
            have = {self.engine.resolve_poem(r).poem_id
                    for r in refs if self.engine.resolve_poem(r)}
            for h in self.engine.rag.search(query, top_k=4):
                if h["poem_id"] not in have:
                    refs.append(h["poem_id"])
                    have.add(h["poem_id"])
                if len(refs) >= 2:
                    break
        return self.engine.differential(refs)

    def _metrics(self, poem_ref="") -> Dict:
        p, err = self.engine.require_unique(poem_ref)
        if err:
            return err
        from ..extract.metrics import describe
        return {"metrics": describe(p)}

    def _cipai(self, cipai="") -> Dict:
        r = self.engine.cipai_query(cipai)
        if r.get("error"):
            return r
        # 工具面裁剪：全部例词太长，给前 12 首 + 总数
        r = dict(r)
        r["example_poems"], r["n_examples_total"] = r["all_poems"][:12], len(r["all_poems"])
        r.pop("all_poems", None)
        return r

    def _author(self, author="") -> Dict:
        r = self.engine.resolve_author(author)
        if r["status"] != "unique":
            return {"error": f"无诗人档案「{author}」（语料内作品≥5首才建档）。",
                    "suggestions": r.get("suggestions", [])}
        out = {"author_profile": self.engine.author_profiles[r["author"]]}
        if r["via"]:
            out["resolved_via"] = r["via"]
        return out

    def _external(self, poem_ref="") -> Dict:
        p, err = self.engine.require_unique(poem_ref)
        if err:
            return err
        ext = self.engine._ext_by_poem.get(p.poem_id)
        if not ext:
            return {"poem_id": p.poem_id, "analysis": None,
                    "note": "该诗无外部分析绑定（样本层仅覆盖部分作品）。"}
        return {"poem_id": p.poem_id, "analysis": {
            "dataset": "PoetryMTEB/ChineseClassicalPoetryDatabase (DeepSeek-V3.1)",
            "subject": ext.get("subject"), "theme": ext.get("theme"),
            "intent": ext.get("intent"), "emotion": ext.get("emotion"), "layer": "D"}}

    # ── 调用管线 ─────────────────────────────────────────────────
    def names(self) -> List[str]:
        return sorted(self._tools)

    def specs(self) -> List[Dict]:
        return [t.spec() for _, t in sorted(self._tools.items())]

    def call(self, name: str, arguments: Optional[Dict] = None) -> Dict:
        if name not in self._tools:
            return {"error": f"unknown_tool:{name}", "available": self.names()}
        tool = self._tools[name]
        args = dict(arguments or {})
        props = tool.parameters.get("properties", {})
        # 参数矫治 + 校验
        clean: Dict[str, Any] = {}
        for k, v in args.items():
            if k not in props:
                continue
            v = _coerce(v, props[k].get("type"))
            typ = props[k].get("type")
            if typ == "integer":
                if not isinstance(v, int):
                    return {"error": f"bad_arg_type:{k}"}
                lo, hi = props[k].get("minimum"), props[k].get("maximum")
                if lo is not None:
                    v = max(lo, v)
                if hi is not None:
                    v = min(hi, v)
            if typ == "string":
                v = str(v)[:MAX_STRING_ARG]
            if typ == "array":
                if not isinstance(v, list):
                    return {"error": f"bad_arg_type:{k}"}
                v = [str(x)[:MAX_STRING_ARG] for x in v[:20]]
            if typ == "boolean" and not isinstance(v, bool):
                return {"error": f"bad_arg_type:{k}"}
            clean[k] = v
        for req in tool.parameters.get("required", []):
            if not clean.get(req):
                return {"error": f"missing_required_arg:{req}"}
        try:
            result = tool.func(**clean)
        except Exception as exc:  # 工具内部错误不外泄细节
            result = {"error": f"tool_failed:{type(exc).__name__}"}
        if not isinstance(result, dict):
            result = {"error": "tool_returned_non_dict"}
        blob = json.dumps(result, ensure_ascii=False)
        if len(blob.encode("utf-8")) > MAX_RESULT_BYTES:
            result = {"error": "result_too_large"}
        self.audit.append({"tool": name,
                           "args": {k: (v[:80] if isinstance(v, str) else v)
                                    for k, v in clean.items()},
                           "ok": "error" not in result})
        if len(self.audit) > 512:
            del self.audit[:256]
        return result

    def for_role(self, role: str) -> "ScopedRegistry":
        from ..safety import role_tool_scope
        return ScopedRegistry(self, role_tool_scope(role, self.names()))


class ScopedRegistry:
    """最小权限包装：只暴露白名单工具。"""

    def __init__(self, base: ToolRegistry, allowed: List[str]):
        self.base = base
        self.allowed = set(allowed)
        self.engine = base.engine

    def names(self) -> List[str]:
        return sorted(self.allowed & set(self.base.names()))

    def specs(self) -> List[Dict]:
        return [s for s in self.base.specs() if s["function"]["name"] in self.allowed]

    def call(self, name: str, arguments: Optional[Dict] = None) -> Dict:
        if name not in self.allowed:
            return {"error": f"tool_out_of_scope:{name}", "available": self.names()}
        return self.base.call(name, arguments)

    def for_role(self, role: str) -> "ScopedRegistry":
        return self.base.for_role(role)
