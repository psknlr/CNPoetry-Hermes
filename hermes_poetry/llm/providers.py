"""LLM 后端：LiteLLM（可选，100+ 供应商）与确定性本地后端。

本地后端（LocalProvider）是全系统可离线、可测试、可复现的支柱：
它实现与真实模型完全相同的接口与输出模式——工具循环两步走
（先路由到一个工具，再从工具结果组稿），组稿永远引用工具结果中的
poem_id，使引用核验在离线时同样有意义。真实模型调用失败时优雅
回退到本地后端，绝不让智能体崩溃。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)
    backend: str = ""
    raw: Any = None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class LiteLLMProvider:
    def __init__(self, settings):
        import litellm  # noqa: F401 延迟导入；缺依赖时在构造期失败并回退
        self._litellm = litellm
        litellm.drop_params = True
        self.settings = settings

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False,
             task=None, context=None) -> ChatResult:
        kwargs: Dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.settings.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._litellm.completion(**kwargs)
        msg = resp.choices[0].message
        calls = []
        for tc in getattr(msg, "tool_calls", None) or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=tc.id or f"call_{len(calls)}", name=tc.function.name, arguments=args))
        usage = {}
        if getattr(resp, "usage", None):
            usage = {"prompt_tokens": resp.usage.prompt_tokens or 0,
                     "completion_tokens": resp.usage.completion_tokens or 0}
        return ChatResult(content=msg.content or "", tool_calls=calls, usage=usage,
                          backend="litellm", raw=resp)


class ScriptedProvider:
    """测试用：按队列弹出预置回复。"""

    def __init__(self, queue: Optional[List] = None):
        self.queue = list(queue or [])

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False,
             task=None, context=None) -> ChatResult:
        if not self.queue:
            return ChatResult(content="", backend="scripted")
        item = self.queue.pop(0)
        if isinstance(item, ChatResult):
            return item
        if isinstance(item, dict):
            return ChatResult(**item)
        return ChatResult(content=str(item), backend="scripted")


# ── OpenAI 兼容原生后端（纯标准库，Azure/Poe/MiniMax/任意兼容端点）────

class OpenAICompatProvider:
    """通过 urllib 直连 OpenAI 兼容 chat/completions 端点，支持工具调用。

    预置（HERMES_LLM_BACKEND）：
      azure   → {AZURE_OPENAI_ENDPOINT}/openai/deployments/{model}/chat/completions
                 ?api-version={AZURE_OPENAI_API_VERSION}，鉴权头 api-key
      poe     → https://api.poe.com/v1/chat/completions，Bearer POE_API_KEY
      minimax → https://api.minimax.chat/v1/text/chatcompletion_v2，Bearer MINIMAX_API_KEY
      openai_compat → HERMES_LLM_BASE_URL + /chat/completions，Bearer HERMES_LLM_API_KEY
    """

    def __init__(self, settings, preset: str = "openai_compat"):
        self.settings = settings
        self.preset = preset
        self.url, self.headers = self._endpoint(preset, settings)

    @staticmethod
    def _endpoint(preset, settings):
        model = settings.model
        if preset == "azure":
            base = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
            key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("AZURE_API_KEY", "")
            ver = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-06-01")
            if not (base and key):
                raise RuntimeError("azure 后端需要 AZURE_OPENAI_ENDPOINT 与 AZURE_OPENAI_API_KEY")
            return (f"{base}/openai/deployments/{model}/chat/completions?api-version={ver}",
                    {"api-key": key, "Content-Type": "application/json"})
        if preset == "poe":
            key = os.environ.get("POE_API_KEY", "")
            if not key:
                raise RuntimeError("poe 后端需要 POE_API_KEY")
            return ("https://api.poe.com/v1/chat/completions",
                    {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        if preset == "minimax":
            key = os.environ.get("MINIMAX_API_KEY", "")
            if not key:
                raise RuntimeError("minimax 后端需要 MINIMAX_API_KEY")
            # 国内/国际双站：MINIMAX_REGION=cn（默认，api.minimaxi.com）
            # 或 intl/国际/海外（api.minimax.io）；MINIMAX_BASE_URL 显式覆盖优先
            base = os.environ.get("MINIMAX_BASE_URL", "")
            if not base:
                region = os.environ.get("MINIMAX_REGION", "cn").strip().lower()
                intl = region in ("intl", "international", "overseas", "global",
                                  "io", "国际", "海外")
                base = "https://api.minimax.io/v1" if intl else "https://api.minimaxi.com/v1"
            return (f"{base.rstrip('/')}/text/chatcompletion_v2",
                    {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        base = os.environ.get("HERMES_LLM_BASE_URL", "").rstrip("/")
        key = os.environ.get("HERMES_LLM_API_KEY", "")
        if not base:
            raise RuntimeError("openai_compat 后端需要 HERMES_LLM_BASE_URL")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return (f"{base}/chat/completions", headers)

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False,
             task=None, context=None) -> ChatResult:
        import urllib.request
        payload: Dict[str, Any] = {
            "model": self.settings.model, "messages": messages,
            "temperature": temperature, "max_tokens": self.settings.max_tokens,
        }
        if tools:
            payload["tools"] = tools
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            self.url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self.headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("base_resp", {}).get("status_code") not in (None, 0):  # MiniMax 错误面
            raise RuntimeError(f"minimax 错误：{data['base_resp']}")
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=tc.get("id") or f"call_{len(calls)}",
                                  name=fn.get("name", ""), arguments=args))
        usage = data.get("usage") or {}
        return ChatResult(content=msg.get("content") or "", tool_calls=calls,
                          usage={"prompt_tokens": usage.get("prompt_tokens", 0),
                                 "completion_tokens": usage.get("completion_tokens", 0)},
                          backend=self.preset, raw=data)


# ── 确定性本地后端 ───────────────────────────────────────────────────

_RE_CIPAI_Q = re.compile(r"(?:词牌|定格|格式)")
_RE_METRIC_Q = re.compile(r"(?:格律|平仄|押韵|韵脚|体裁|几言|绝句|律诗)")
_RE_IMAGERY_Q = re.compile(r"(?:意象|象征|代表什么|含义)")
_RE_DIFF_Q = re.compile(r"(?:对比|比较|异同|区别|鉴别)")
_RE_AUTHOR_Q = re.compile(r"(?:诗风|生平|小传|哪些诗|档案|风格|代表作|名篇|名作|写过)")
_RE_INTERTEXT_Q = re.compile(r"(?:化用|袭用|互文|相似|出处相近|重出)")
_RE_MATCH_Q = re.compile(r"(?:推荐|荐诗|想家|思乡|心情|适合|表达.{0,4}的诗)")
_RE_TEACH_Q = re.compile(r"(?:学习|入门|教学|讲讲|介绍一下)")
_RE_NESY_Q = re.compile(r"(?:神经符号|神经-符号|耦合|声情|音韵分析|音韵特征|双声|叠韵|诗眼|诗性|"
                        r"文体归属|节奏切分|统计特征|四通道|多通道)")
_RE_NESY_COMPOSE_Q = re.compile(r"(?:写|作|赋|来|创作)(?:一首|首)[^。？！\n]{0,12}?(五绝|七绝|五律|七律|绝句|律诗|诗)")
_RE_NESY_CRITIQUE_Q = re.compile(r"(?:诊稿|改诗|改稿|帮我看看|帮我改|点评|诊断|修改建议|合不合律|是否合律)")
_RE_NESY_OPT_Q = re.compile(r"(?:迭代优化|迭代|优化|打磨|润色|精修|反复修改|多轮修改)")
_RE_NESY_CHAR_Q = re.compile(r"[「『\"‘]?([㐀-鿿])[」』\"’]?字的?(?:读音|音韵|声纽|韵部|音系|近义|语义近邻|档案)")
_RE_GLOSS_Q = re.compile(r"(?:训诂|说文|本义|字义|([㐀-鿿])字?(?:是什么意思|的意思|何解))")


def _draft_lines(q: str):
    """从问题里抽取草稿：≥4 段等长五/七言汉字串视为诗稿。"""
    runs = re.findall(r"[㐀-鿿]+", q)
    for n in (7, 5):
        cand = [r for r in runs if len(r) == n]
        if len(cand) >= 4 and len(cand) in (4, 8):
            return cand
        if len(cand) > 8:
            return cand[:8]
        if 4 < len(cand) < 8:
            return cand[:4]
    return []


def _compose_args(q: str, g: str) -> Dict:
    """创作类问题 → (体裁, 主题, 意象)：「」内为意象，其余去掉功能词后作主题。"""
    genre = g if g in ("五绝", "七绝", "五律", "七律") else ("七律" if g == "律诗" else "七绝")
    kws = re.findall(r"[「『]([㐀-鿿]{1,2})[」』]", q)
    theme = re.sub(r"(?:请|帮我|给我)?(?:写|作|赋|来|创作)(?:一首|首)|五绝|七绝|五律|七律|绝句|律诗|"
                   r"迭代优化|迭代|优化|打磨|润色|精修|反复修改|多轮修改|并且|然后|再|"
                   r"诗|关于|有关|为题|主题|意象|用|含|[的以和与，。！？、：:\s]", "",
                   re.sub(r"[「『][^」』]*[」』]", "", q))
    return {"genre": genre, "theme": theme[:16], "keywords": kws[:3]}


class LocalProvider:
    def __init__(self, settings=None):
        self.settings = settings

    def chat(self, messages, tools=None, temperature=0.0, json_mode=False,
             task=None, context=None) -> ChatResult:
        context = context or {}
        if task == "synthesize":
            return ChatResult(content=self._synthesize(context, messages), backend="local")
        if task == "plan":
            return ChatResult(content=json.dumps(self._plan(context), ensure_ascii=False), backend="local")
        if task == "critic":
            return ChatResult(content=json.dumps({"result": "pass", "flags": []}, ensure_ascii=False), backend="local")
        if tools:
            if not any(m.get("role") == "tool" for m in messages):
                return self._route_tool(messages, tools)
            return ChatResult(content=self._synthesize_from_tools(messages), backend="local")
        return ChatResult(content=self._synthesize(context, messages), backend="local")

    # ── 工具路由（第一步）────────────────────────────────────────
    def _route_tool(self, messages, tools) -> ChatResult:
        q = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                q = m.get("content") or ""
                break
        names = {t["function"]["name"] for t in tools}
        # SkillRAG 路由提示（正则路由无命中时的兜底）
        hint_tool, hint_args = "", {}
        for m in messages:
            content = m.get("content") or ""
            if m.get("role") == "system" and "路由提示（SkillRAG）" in content:
                tm_ = re.search(r"建议工具 (\w+)，参数 (\{.*?\})。", content)
                if tm_:
                    hint_tool = tm_.group(1)
                    try:
                        hint_args = json.loads(tm_.group(2))
                    except json.JSONDecodeError:
                        hint_args = {}

        def call(name: str, args: Dict) -> ChatResult:
            if name not in names:
                name = "poetry_search" if "poetry_search" in names else next(iter(names))
                args = {"query": q}
            return ChatResult(tool_calls=[ToolCall(id="local_1", name=name, arguments=args)],
                              backend="local")

        titles = re.findall(r"[《〈]([^》〉]{1,20})[》〉]", q)
        title = titles[0] if titles else None
        # 神经-符号耦合路由：迭代优化 > 诊稿（含成句草稿）> 字档案 > 带题名的耦合分析 > 创作
        wm = _RE_NESY_COMPOSE_Q.search(q)
        if "poetry_nesy_optimize" in names and _RE_NESY_OPT_Q.search(q) and not title:
            draft = _draft_lines(q)
            if draft:
                return call("poetry_nesy_optimize", {"lines": draft})
            if wm:
                return call("poetry_nesy_optimize", _compose_args(q, wm.group(1)))
        if "poetry_nesy_critique" in names and _RE_NESY_CRITIQUE_Q.search(q):
            draft = _draft_lines(q)
            if draft:
                return call("poetry_nesy_critique", {"lines": draft})
        cm = _RE_NESY_CHAR_Q.search(q)
        if cm and "poetry_nesy_char" in names:
            return call("poetry_nesy_char", {"char": cm.group(1)})
        if _RE_NESY_Q.search(q) and "poetry_nesy_analyze" in names:
            if title:
                return call("poetry_nesy_analyze", {"poem_ref": f"《{title}》"})
            draft = _draft_lines(q)
            if draft:
                return call("poetry_nesy_analyze", {"text": "\n".join(draft)})
        if wm and not title and "poetry_nesy_compose" in names:
            return call("poetry_nesy_compose", _compose_args(q, wm.group(1)))
        # 多题名或题名+对比意图 → 对比工具优先（单题名短路会吞掉对比问题）
        if len(titles) >= 2 or (title and _RE_DIFF_Q.search(q)):
            return call("poetry_differential", {"poem_refs": [f"《{t}》" for t in titles[:3]]}
                        if len(titles) >= 2 else {"query": q})
        if title and _RE_METRIC_Q.search(q):
            return call("poetry_metrics", {"poem_ref": f"《{title}》"})
        if title and _RE_INTERTEXT_Q.search(q):
            return call("poetry_intertext", {"poem_ref": f"《{title}》"})
        if title:
            return call("poetry_poem", {"poem_ref": f"《{title}》"})
        gm = _RE_GLOSS_Q.search(q)
        if gm:
            # 引号内的字优先（『「愁」字的意思』问的是愁不是字）
            quoted = "".join(re.findall(r"[「『\"‘]([㐀-鿿]{1,4})[」』\"’]", q))
            chars = quoted or gm.group(1) or q
            return call("poetry_gloss", {"chars": chars[:8]})
        if _RE_CIPAI_Q.search(q):
            cp = re.sub(r"的?(?:词牌|定格|格式).*$", "", q).strip()
            return call("poetry_cipai", {"cipai": cp[-6:] if cp else q})
        if _RE_DIFF_Q.search(q):
            return call("poetry_differential", {"query": q})
        if _RE_IMAGERY_Q.search(q):
            from ..lexicon import IMAGERY_SURFACE
            from ..textutil import t2s
            folded = t2s(q)
            for surface, canon in IMAGERY_SURFACE:
                if surface in folded:
                    return call("poetry_imagery", {"imagery": canon})
        if _RE_AUTHOR_Q.search(q):
            # 命中已知诗人名/字号别名则精确取名（苏东坡有哪些代表作 → 苏东坡）
            from ..lexicon import AUTHOR_ALIASES
            from ..textutil import t2s
            folded = t2s(q)
            known = sorted(set(AUTHOR_ALIASES) | set(AUTHOR_ALIASES.values()),
                           key=len, reverse=True)
            name = next((n for n in known if n in folded), "")
            return call("poetry_author",
                        {"author": name or re.sub(r"的.*$", "", q).strip()[:6]})
        if _RE_MATCH_Q.search(q):
            return call("poetry_match", {"mood": q})
        if _RE_TEACH_Q.search(q):
            return call("poetry_teach", {"topic": q})
        if hint_tool in names and (hint_args or hint_tool in
                                   ("poetry_match", "poetry_rhyme", "poetry_search")):
            return call(hint_tool, hint_args or {"query": q})
        return call("poetry_search", {"query": q})

    # ── 组稿（第二步：只引用工具证据）────────────────────────────
    def _synthesize_from_tools(self, messages) -> str:
        payloads = []
        for m in messages:
            if m.get("role") == "tool":
                try:
                    payloads.append(json.loads(m.get("content") or "{}"))
                except json.JSONDecodeError:
                    continue
        parts = []
        for p in payloads:
            parts.append(self._compose_answer(p))
        text = "\n\n".join(x for x in parts if x)
        return text or "未在语料中找到可回源的证据，无法作答。"

    def _compose_answer(self, payload: Dict) -> str:
        if not isinstance(payload, dict):
            return ""
        if payload.get("error"):
            e = payload["error"]
            if isinstance(e, dict):
                msg = e.get("message", e.get("code", ""))
                if e.get("candidates"):
                    cands = "；".join(c.get("ref", "") or f"{c.get('author','')}"
                                      for c in e["candidates"][:4])
                    msg += f"（候选：{cands}）"
                return f"（{msg}）"
            return f"（工具错误：{e}）"
        if payload.get("nesy"):
            return _render_nesy(payload)
        # 检索/荐诗类
        hits = payload.get("hits") or payload.get("recommendations")
        if hits:
            lines = []
            for h in hits[:5]:
                quote = h.get("quote") or ""
                lines.append(f"- 《{h.get('title','')}》（{h.get('author','佚名')}，{h.get('dynasty','')}）"
                             f"「{quote}」［{h.get('poem_id','')}］")
            return "依据语料检索（A层原文）：\n" + "\n".join(lines)
        # 作品全息
        if payload.get("poem"):
            p = payload["poem"]
            body = "／".join(p.get("lines", [])[:8])
            return (f"《{p.get('title','')}》（{p.get('author','')}，{p.get('dynasty','')}）"
                    f"［{p.get('poem_id','')}］：{body}")
        # 意象档案
        if payload.get("imagery_profile"):
            r = payload["imagery_profile"]
            assoc = "；".join(f"{a['emotion']}（{a['support']}例）" for a in r.get("emotion_associations", [])[:4])
            ex = (r.get("emotion_associations") or [{}])[0].get("example", {})
            return (f"意象「{r.get('imagery')}」在 {r.get('n_poems')} 首语料中的情感关联：{assoc}。"
                    f"例：「{ex.get('quote','')}」［{ex.get('poem_id','')}］（语料归纳，非权威定论）")
        # 格律
        if payload.get("metrics"):
            m = payload["metrics"]
            base = (f"《{m.get('title')}》格律（B层）：体裁 {m.get('genre')}（{m.get('genre_source')}），"
                    f"{m.get('line_count')} 句，句式 {m.get('char_pattern')}，"
                    f"韵脚位置字 {'、'.join(m.get('rhyme_feet', []))}。［{m.get('poem_id','')}］")
            tonal = m.get("tonal") or {}
            if tonal.get("line_patterns"):
                pats = "；".join(tonal["line_patterns"][:4])
                iss = tonal.get("issues") or []
                iss_s = "、".join(f"{x['rule']}" for x in iss[:4]) if iss else "未检出违例"
                yun = "、".join(y for f in tonal.get("rhyme_feet_phonology", [])
                                for y in f.get("yun", [])[:1])
                base += (f"\n平仄（依《广韵》，多音标两读）：{pats}。近体律则：{iss_s}。"
                         f"{tonal.get('rhyme_tone','')}" + (f"，韵部 {yun}" if yun else "")
                         + f"。{tonal.get('note','')}")
            return base
        # 词牌
        if payload.get("cipai_profile"):
            r = payload["cipai_profile"]
            ex = (r.get("example_poems") or [{}])[0]
            ex_str = (f"例词：《{ex.get('title','')}》（{ex.get('author','')}）"
                      f"［{ex.get('poem_id','')}］。" if ex.get("poem_id") else "")
            return (f"词牌「{r.get('cipai')}」定格（语料归纳，{r.get('n_poems')} 首）："
                    f"众数句式 {r.get('char_pattern')}，一致率 {round(100*r.get('pattern_consistency',0))}%。"
                    f"{ex_str}{r.get('note','')}")
        # 诗人
        if payload.get("author_profile"):
            r = payload["author_profile"]
            img = "、".join(x["imagery"] for x in r.get("top_imagery", [])[:5])
            return (f"诗人档案：{r.get('author')}（{r.get('dynasty')}），语料 {r.get('n_poems')} 首，"
                    f"高频意象：{img}。" + (f"小传（C层）：{r.get('bio','')[:120]}…" if r.get("bio") else ""))
        # 对比
        if payload.get("contrast"):
            rows = payload["contrast"]
            return "对比（逐轴，证据见各诗）：\n" + "\n".join(
                f"- {row.get('axis')}：{row.get('detail')}" for row in rows[:8])
        # 教学
        if payload.get("lesson"):
            les = payload["lesson"]
            reps = "\n".join(f"- 《{x.get('title')}》（{x.get('author','')}）「{x.get('quote','')}」［{x.get('poem_id')}］"
                             for x in les.get("representative", [])[:5])
            return f"{les.get('outline','')}\n代表作：\n{reps}"
        if payload.get("groups"):
            gs = payload["groups"]
            return "韵伴（语料归纳，非平水韵）：" + "；".join(
                f"【{g.get('label')}】{''.join(g.get('members', [])[:12])}" for g in gs[:3])
        if payload.get("pairs"):
            ps = payload["pairs"]
            return "互文检测：\n" + "\n".join(
                f"- {x.get('mode')}「{x.get('shared_span')}」：{x.get('source_poem_id')} ↔ {x.get('target_poem_id')}"
                for x in ps[:5])
        if payload.get("glosses"):
            parts_g = []
            for g in payload["glosses"][:6]:
                sw = g.get("shuowen")
                seg = f"「{g['char']}」"
                if sw:
                    seg += f"说文：{sw['gloss']}（{sw.get('radical','')}，{sw.get('fanqie','')}）"
                if g.get("erya"):
                    e0 = g["erya"][0]
                    seg += f"；尔雅·{e0['chapter']}：{'、'.join(e0['members'][:6])}，{e0['gloss']}"
                if not sw and not g.get("erya"):
                    seg += "字书无载"
                parts_g.append(seg)
            return ("字义训诂（C层，说文解字/尔雅，gujilab CC0）：\n" + "\n".join(parts_g)
                    + f"\n{payload.get('note','')}")
        if payload.get("stats"):
            return "语料统计：" + json.dumps(payload["stats"], ensure_ascii=False)
        if payload.get("analysis"):
            a = payload["analysis"]
            return (f"外部分析（D层，{a.get('dataset','')}，LLM 生成非本系统结论）："
                    f"题材 {a.get('subject','')}；主题 {a.get('theme','')}；情感 {a.get('emotion','')}")
        return ""

    def _synthesize(self, context: Dict, messages) -> str:
        ev = context.get("evidence") or []
        if ev:
            lines = [f"- 《{e.get('title','')}》「{e.get('quote','')}」［{e.get('poem_id','')}］" for e in ev[:6]]
            return "基于已核验证据：\n" + "\n".join(lines)
        return "未取得可回源证据，无法作答。"

    def _plan(self, context: Dict) -> Dict:
        return {"goal": context.get("question", ""), "specialists": context.get("specialists", [])}


def _render_nesy(p: Dict) -> str:
    """神经-符号耦合工具结果的确定性呈现（证据层标注，今人拟作声明）。"""
    kind = p.get("nesy")
    trace = p.get("harness_trace") or {}
    tail = (f"\n（运行轨迹 {len(trace.get('stages', []))} 阶段，链摘要 {trace.get('trace_digest','')}）"
            if trace else "")
    if kind == "analyze":
        meta = p.get("metacognition") or {}
        flags = "；".join(meta.get("uncertainty_flags", []))
        return (p.get("narrative", "") + (f"\n【元认知】{flags} → {meta.get('action','')}" if flags else "")
                + tail)
    if kind == "compose":
        if not p.get("composed"):
            return "约束解码未得到合格候选。" + tail
        body = "\n".join(p["composed"])
        rep = p.get("repairs") or []
        return (f"{p.get('declaration','')}\n{p.get('genre')}·{p.get('qishi')}·平水韵{p.get('rhyme_bu')}部"
                f"（主题：{p.get('theme') or '—'}；意象：{'、'.join(p.get('keywords') or []) or '—'}）\n{body}\n"
                f"验证器：{'；'.join(p.get('verdicts', []))}。诗性能量 {p.get('poeticity')}，"
                f"软逻辑满足度 {p.get('soft_logic')}；候选 {p.get('n_hard_pass')}/{p.get('n_candidates')} 过硬约束"
                + (f"，修复 {len(rep)} 处" if rep else "") + "。" + tail)
    if kind == "critique":
        sug = p.get("suggestions") or []
        sug_s = "\n".join(f"- 第{x['line']}句 {x['before']} → {x['after']}（"
                           + "、".join(f"{c['from']}→{c['to']}:{c['reason']}" for c in x["changes"]) + "）"
                           for x in sug[:6])
        rules = "、".join(r for r in (p.get("rule_issues") or []) if r)
        return (f"{p.get('declaration','')}\n体裁判定：{p.get('genre')}。验证：{'；'.join(p.get('verdicts', []))}。"
                + (f"律则初筛：{rules}（初筛，拗救不判）。" if rules else "") + "\n"
                + (f"最小编辑建议（供参考）：\n{sug_s}\n" if sug_s else "")
                + p.get("narrative", "") + tail)
    if kind == "optimize":
        init, best, imp = p.get("initial") or {}, p.get("best") or {}, p.get("improvement") or {}
        polish = p.get("mode") == "polish"
        head = (f"{p.get('declaration','')}\n{p.get('genre')}·{p.get('qishi')}·平水韵{p.get('rhyme_bu')}部"
                f"（{'润色' if polish else '创作'}模式，{len(p.get('trajectory', [])) - 1} 轮，"
                f"评测 {p.get('n_evaluations')} 次，停止：{p.get('stop_reason')}）")
        before = "／".join(init.get("lines") or [])
        after = "\n".join(p.get("optimized") or [])
        comp = "；".join(f"{k} {v:+.3f}" for k, v in (imp.get("components") or {}).items() if abs(v) >= 0.005)
        lin = "\n".join(f"- {x}" for x in (p.get("lineage") or [])[:8])
        traj = " → ".join(f"{r['best_fitness']}" for r in p.get("trajectory", []))
        left = "；".join((p.get("remaining_findings") or [])[:3])
        llm = p.get("llm")
        llm_s = (f"大模型：{llm['calls']} 次调用，候选 {llm['proposed']}，修复后合律 {llm['feasible_after_repair']}"
                 f"（{p.get('llm_downgrade') or '未降级'}）" if llm else "大模型未接入：本地修订器（离线确定性）")
        ops = "、".join(f"{k} {v}" for k, v in (p.get("operators") or {}).items())
        return (f"{head}\n{'原稿' if polish else '单次生成最优'}：{before}"
                f"（评审 {init.get('fitness')}{'' if init.get('feasible') else '，不合律'}）\n"
                f"{'修改建议稿' if polish else '迭代后'}（评审 {best.get('fitness')}，"
                f"{'合律' if p.get('feasible') else '仍有硬约束违例'}）：\n{after}\n"
                f"分项变化：{comp or '—'}\n评审轨迹：{traj}\n修改谱系：\n{lin or '- （无改动）'}\n"
                f"算子成效（改进/尝试）：{ops or '—'}；{llm_s}\n"
                + (f"尚存问题：{left}\n" if left else "")
                + f"旁证裁判（不参与优化）：文体古典度 {(p.get('initial_judges') or {}).get('classicality')}→"
                  f"{(best.get('judges') or {}).get('classicality')}，4-gram 袭用率 "
                  f"{(p.get('initial_judges') or {}).get('copy4_rate')}→{(best.get('judges') or {}).get('copy4_rate')}。"
                + f"\n{p.get('goodhart','')}" + tail)
    if kind == "char":
        ph = (p.get("phonetic") or {}).get("readings", [])
        r0 = "；".join(f"{r.get('initial','')}母·{r.get('she','')}摄·{r.get('yun','')}韵·{r.get('tone4','')}声"
                      f"（{r.get('coda_class','')}）" for r in ph[:3]) or "无考"
        nb = "、".join(x["char"] for x in (p.get("semantic") or {}).get("neighbors", [])[:8])
        li = p.get("linguistic") or {}
        st = p.get("statistical") or {}
        pp = "；".join(f"{x['line_len']}言偏好第{x['preferred_pos']}字" for x in st.get("position_preference", []))
        return (f"「{p.get('char')}」四通道档案：\n【音韵·B 广韵】{r0}\n【语义·B PPMI 近邻】{nb or '—'}\n"
                f"【语言·{'B' if li.get('via') == 'seed' else 'E'}】词类 {li.get('category')}（{li.get('via')}）\n"
                f"【统计·B】语料频次 {st.get('corpus_freq')}；{pp}；常见后继 {''.join(st.get('top_successors', [])[:10])}")
    return ""
