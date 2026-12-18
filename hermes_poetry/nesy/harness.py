"""NeSy Harness：神经-符号耦合智能体的运行框架（harness）。

「harness」指包裹模型的整套受控运行时：阶段化执行、黑板记忆、事件溯源、
预算与钩子、验证器栈、修复回路、元认知升级。模型（统计解码器或大模型）
只是插在「神经槽」里的可替换部件；可靠性来自 harness 而非模型自觉。

    ┌───────────── NeSyHarness（七阶段，每阶段产出事件 + 黑板事实）─────────────┐
    │ perceive  四通道感知：音韵 / 语义 / 语言学 / 统计分布（features.py）       │
    │ ground    接地：把感知结果写成带通道/范式/证据层/置信度的事实（Blackboard）│
    │ infer     推理：System 1 能量模型 × System 2 软逻辑 × 多通道情感融合；   │
    │           双系统一致性 + 通道分歧 → 元认知（是否升级大模型/标注待复核）  │
    │ act       行动：分析报告 / 神经槽提议候选（LLM 或约束解码器）            │
    │ verify    验证器栈：格律/押韵/原创性/诗性 + CitationGuard/ClaimGuard     │
    │ repair    修复：符号诊断位点 → 统计最小编辑修复（或回灌大模型重写）      │
    │ optimize  迭代优化：评审→文本梯度→提议（本地算子/大模型）→守门→选择，多轮 │
    │ report    分层呈现（A 原文 / B 计量 / E 解释），附事件链摘要可审计重放    │
    └──────────────────────────────────────────────────────────────────────────┘

设计不变量（承袭本项目证据优先原则）：
  * 神经槽产出永远是「候选」，过验证器才可发布；
  * 统计诱导结论标注口径（语料归纳 / 启发式），不冒称权威；
  * 离线确定性：同输入 + 同模型指纹 → 逐字节相同输出与事件链摘要。
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..textutil import cjk_chars, split_lines, t2s
from .distributional import NesyModels, clean_line, get_models
from .features import CHANNEL_CN, FeatureExtractor

STAGES = ("perceive", "ground", "infer", "act", "verify", "repair", "optimize", "report")
STAGE_CN = {"perceive": "感知", "ground": "接地", "infer": "推理", "act": "行动",
            "verify": "验证", "repair": "修复", "optimize": "迭代优化", "report": "呈现"}


@dataclass
class HarnessConfig:
    max_llm_calls: int = 4
    max_repair_rounds: int = 2
    line_beam: int = 10
    poem_beam: int = 4
    escalate_jsd: float = 0.35        # 情感通道平均分歧超过此值 → 元认知升级/待复核
    min_poeticity: float = 0.5
    time_budget_s: float = 90.0
    use_llm: Optional[bool] = None    # None = 真实后端可用时自动启用


@dataclass
class Fact:
    subject: str
    predicate: str
    value: Any
    channel: str          # phonetic/semantic/linguistic/statistical/symbolic/neural
    paradigm: str         # symbolic/subsymbolic/hybrid/neural
    layer: str            # A/B/C/D/E（全系统证据分层）
    source: str
    confidence: float = 1.0


class Blackboard:
    """共享工作记忆：所有阶段读写同一事实集合，事实带来源与范式标签。"""

    def __init__(self):
        self.facts: List[Fact] = []

    def add(self, subject: str, predicate: str, value: Any, channel: str, paradigm: str,
            layer: str, source: str, confidence: float = 1.0) -> Fact:
        f = Fact(subject, predicate, value, channel, paradigm, layer, source, round(confidence, 4))
        self.facts.append(f)
        return f

    def get(self, predicate: str, subject: Optional[str] = None, default=None):
        for f in reversed(self.facts):
            if f.predicate == predicate and (subject is None or f.subject == subject):
                return f.value
        return default

    def summary(self) -> Dict:
        by_c: Dict[str, int] = {}
        by_p: Dict[str, int] = {}
        for f in self.facts:
            by_c[f.channel] = by_c.get(f.channel, 0) + 1
            by_p[f.paradigm] = by_p.get(f.paradigm, 0) + 1
        return {"n_facts": len(self.facts), "by_channel": by_c, "by_paradigm": by_p}

    def to_list(self, limit: int = 80) -> List[Dict]:
        out = []
        for f in self.facts[:limit]:
            d = asdict(f)
            if isinstance(d["value"], float):
                d["value"] = round(d["value"], 4)
            out.append(d)
        return out


class EventLog:
    """事件溯源：每个事件对其数据取 sha256，并与前一事件链式哈希——
    同输入同模型的两次运行链头一致即为可重放的确定性证明。"""

    def __init__(self):
        self.events: List[Dict] = []
        self._head = hashlib.sha256(b"nesy-harness").hexdigest()
        self._t0 = time.time()

    def emit(self, stage: str, actor: str, summary: str, data: Any = None) -> Dict:
        blob = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        self._head = hashlib.sha256((self._head + digest).encode("utf-8")).hexdigest()
        ev = {"seq": len(self.events) + 1, "stage": stage, "stage_cn": STAGE_CN.get(stage, stage),
              "actor": actor, "summary": summary, "data_sha256": digest[:16],
              "chain": self._head[:16], "t_ms": int((time.time() - self._t0) * 1000)}
        self.events.append(ev)
        return ev

    @property
    def head(self) -> str:
        return self._head

    def to_list(self) -> List[Dict]:
        # 计时字段不进链式哈希（只用于展示），保证确定性证明不受机器快慢影响
        return list(self.events)


class BudgetExceeded(RuntimeError):
    pass


# ══════════════════════════════════════════════════════════════════
# 神经槽：可替换的「感知/提议」部件
# ══════════════════════════════════════════════════════════════════

class NeuralSlot:
    name = "none"
    is_llm = False

    def propose_poems(self, program: Dict, theme: str, keywords: Sequence[str],
                      rhyme_chars: Sequence[str], feedback: str = "") -> List[List[str]]:
        return []

    def interpret(self, question: str, evidence: List[Dict]) -> str:
        return ""


class LLMSlot(NeuralSlot):
    """真实大模型：约束程序编译为提示；产出只作候选。"""
    is_llm = True

    def __init__(self, client):
        self.client = client
        self.name = f"llm:{client.backend}"
        self.calls = 0

    def propose_poems(self, program, theme, keywords, rhyme_chars, feedback=""):
        from .decoder import parse_llm_candidates, program_prompt
        prompt = program_prompt(program, theme, keywords, rhyme_chars)
        if feedback:
            prompt += "\n上一轮验证器诊断（请据此修正）：" + feedback
        self.calls += 1
        res = self.client.chat([{"role": "user", "content": prompt}], json_mode=True,
                               task="nesy_compose")
        return parse_llm_candidates(res.content, program["n_lines"], program["char_n"])

    def interpret(self, question, evidence):
        self.calls += 1
        return self.client.synthesize(question, evidence, role="researcher")


# ══════════════════════════════════════════════════════════════════
# Harness
# ══════════════════════════════════════════════════════════════════

class NeSyHarness:
    def __init__(self, engine=None, models: Optional[NesyModels] = None, client=None,
                 config: Optional[HarnessConfig] = None):
        from ..apps.engine import get_engine
        from ..llm import get_client
        self.engine = engine or get_engine()
        self.models = models or get_models(self.engine.poems)
        self.client = client or get_client()
        self.config = config or HarnessConfig()
        self.fx = FeatureExtractor(self.models)
        self._hooks: Dict[str, List[Callable[[Dict], None]]] = {s: [] for s in STAGES}
        self._decoder = None

    # ── 钩子与预算 ────────────────────────────────────────────────
    def on(self, stage: str, fn: Callable[[Dict], None]) -> None:
        """注册阶段后置钩子（如流式 UI、策略审计）；钩子异常不影响主流程。"""
        self._hooks.setdefault(stage, []).append(fn)

    def _emit(self, log: EventLog, stage: str, actor: str, summary: str, data: Any = None,
              t0: Optional[float] = None) -> None:
        ev = log.emit(stage, actor, summary, data)
        for fn in self._hooks.get(stage, []):
            try:
                fn(ev)
            except Exception:
                pass
        if t0 is not None and time.time() - t0 > self.config.time_budget_s:
            raise BudgetExceeded(f"time budget {self.config.time_budget_s}s exceeded at {stage}")

    def _llm_enabled(self) -> bool:
        if self.config.use_llm is False:
            return False
        return bool(getattr(self.client, "available", False))

    @property
    def decoder(self):
        if self._decoder is None:
            from .decoder import ConstrainedDecoder
            self._decoder = ConstrainedDecoder(self.models, self.engine.poems)
        return self._decoder

    # ══════════════════════════════════════════════════════════════
    # 任务一：分析（一首诗的神经-符号全息）
    # ══════════════════════════════════════════════════════════════
    def analyze(self, ref: str = "", text: str = "") -> Dict:
        t0 = time.time()
        log, bb = EventLog(), Blackboard()
        poem = None
        if ref:
            poem, err = self.engine.require_unique(ref)
            if err:
                return err
            lines = [clean_line(x) for x in poem.lines]
            subject = poem.poem_id
        else:
            lines = [clean_line(x) for x in split_lines((text or "").splitlines())]
            subject = "draft"
        lines = [s for s in lines if s]
        if not lines:
            return self.engine.err("EMPTY_TEXT", "请提供 poem_ref 或诗文 text")

        # perceive
        perc = self._perceive(lines)
        self._emit(log, "perceive", "FeatureExtractor",
                   f"四通道感知完成：{len(perc['features'])} 项特征",
                   perc["features"], t0)
        # ground
        facts = self._ground(bb, subject, lines, perc, poem)
        self._emit(log, "ground", "Blackboard", f"接地事实 {len(bb.facts)} 条", bb.summary(), t0)
        # infer
        inf = self._infer(lines, perc, facts)
        meta = self._metacognition(perc, inf)
        self._emit(log, "infer", "Coupler",
                   f"System1 诗性 {inf['energy']['poeticity']}；System2 规则满足度 "
                   f"{inf['soft_logic']['satisfaction']}；{inf['dual_process']['verdict']}",
                   {"energy": inf["energy"], "soft_logic": inf["soft_logic"]["satisfaction"],
                    "meta": meta}, t0)
        # act：分层报告（确定性），可选大模型解释层（升级时）
        narrative = self._narrative(subject, poem, lines, perc, inf)
        interpretation = None
        if meta["escalate"] and self._llm_enabled() and poem is not None:
            slot = LLMSlot(self.client)
            ev = [{"poem_id": poem.poem_id, "title": poem.title, "author": poem.author,
                   "quote": poem.lines[0], "facts": {k: v for k, v in perc["features"].items()}}]
            q = (f"基于给定计量事实，对《{poem.title}》做一段 120 字以内的解释性赏析，"
                 "只能引用该 poem_id，不得编造诗句。")
            interpretation = {"text": slot.interpret(q, ev), "slot": slot.name, "layer": "E"}
        self._emit(log, "act", "Reporter", "分层报告已生成" + ("（含大模型解释层）" if interpretation else ""),
                   {"narrative": narrative}, t0)
        # verify：引用核验 + 论断核验
        from ..agent.citation import CitationGuard
        from ..agent.claims import ClaimGuard
        cg = CitationGuard(self.engine.poems)
        allowed = [poem.poem_id] if poem else []
        crep = cg.check(narrative, allowed_ids=allowed) if poem else None
        qrep = ClaimGuard(self.engine).check(narrative)
        if interpretation:
            irep = cg.check(interpretation["text"], allowed_ids=allowed)
            interpretation["citation_ok"] = irep.ok
            if not irep.ok:
                interpretation["text"] = "（大模型解释未过引用核验，已弃用）"
        verified = (crep.ok if crep else True) and qrep.ok
        self._emit(log, "verify", "CitationGuard+ClaimGuard",
                   "报告核验通过" if verified else "报告核验未通过",
                   {"citation": crep.to_dict() if crep else None, "claims": qrep.to_dict()}, t0)
        result = {
            "task": "analyze", "subject": subject,
            "poem": ({"poem_id": poem.poem_id, "title": poem.title, "author": poem.author,
                      "dynasty": poem.dynasty, "genre": poem.genre, "lines": poem.lines}
                     if poem else {"lines": lines}),
            "channels": self._channel_view(perc),
            "coupling": inf,
            "metacognition": meta,
            "narrative": narrative,
            "interpretation": interpretation,
            "verification": {"citation": crep.to_dict() if crep else None,
                             "claims": qrep.to_dict(), "passed": verified},
        }
        self._emit(log, "report", "NeSyHarness", "呈现完成", {"verified": verified}, t0)
        return self._finish(result, bb, log)

    # ── perceive ──
    def _perceive(self, lines: List[str]) -> Dict:
        m = self.models
        ex = self.fx.extract(lines, detail=True)
        imagery = sorted({i for h in ex["line_hits"] for i in h["imagery"]})
        emo = m.emotion_fusion.analyze(m, lines, imagery) if m.emotion_fusion else None
        style = m.style.predict("\n".join(lines), explain=6)
        energy = m.energy.score(ex["features"]) if m.energy else {"poeticity": None}
        eyes = self._poetic_eyes(lines)
        return {**ex, "imagery": imagery, "emotion": emo, "style": style,
                "energy": energy, "poetic_eyes": eyes}

    def _perceive_light(self, lines: List[str]) -> Dict:
        """轻量感知（候选重排/批量评测用）：四通道特征 + 情感融合，不做诗眼与能量解释。"""
        m = self.models
        ex = self.fx.extract(lines, detail=True)
        imagery = sorted({i for h in ex["line_hits"] for i in h["imagery"]})
        emo = m.emotion_fusion.analyze(m, lines, imagery) if m.emotion_fusion else None
        return {**ex, "imagery": imagery, "emotion": emo, "style": {"label": None, "posterior": {}}}

    def _poetic_eyes(self, lines: List[str]) -> List[Dict]:
        """诗眼候选：统计意外度（z 分）× 传统诗眼位（五言第三字/七言第五字）× 谓词性词类。"""
        from .linguistic import FUNCTION_WORDS, LinguisticAnalyzer
        lm = self.models.lm
        ling = self.fx.ling if hasattr(self.fx, "ling") else LinguisticAnalyzer(self.models)
        surpr = []
        for li, s in enumerate(lines):
            _, su = lm.logprob_line(s)
            for i, x in enumerate(su):
                surpr.append((li, i, x))
        if len(surpr) < 4:
            return []
        mu = sum(x for _, _, x in surpr) / len(surpr)
        sd = (sum((x - mu) ** 2 for _, _, x in surpr) / len(surpr)) ** 0.5 or 1.0
        cands = []
        for li, i, x in surpr:
            s = lines[li]
            ch = s[i]
            if ch in FUNCTION_WORDS:
                continue
            cat, _, src = ling.category(ch)
            eye_pos = (len(s) == 5 and i == 2) or (len(s) == 7 and i == 4)
            score = (x - mu) / sd + (1.0 if eye_pos else 0.0) + (0.8 if cat in ("动作", "性状") else 0.0)
            cands.append({"line": li + 1, "pos": i + 1, "char": ch, "score": round(score, 3),
                          "surprisal_bits": round(x, 2), "eye_position": eye_pos,
                          "category": cat or "—"})
        cands.sort(key=lambda c: (-c["score"], c["line"], c["pos"]))
        return cands[:3]

    # ── ground ──
    def _ground(self, bb: Blackboard, subject: str, lines: List[str], perc: Dict, poem) -> Dict:
        from ..extract.phonology import get_phonology, pingshui_of
        f = perc["features"]
        n = len(lines)
        uniform = len({len(s) for s in lines}) == 1 and len(lines[0]) in (5, 7)
        jinti = 1.0 if (uniform and n in (4, 8)) else 0.0
        regulated = jinti and n == 8
        if poem is not None:
            bb.add(subject, "text", "／".join(poem.lines), "symbolic", "symbolic", "A", "语料原文")
        bb.add(subject, "form", f"{n}句×{len(lines[0])}言" if uniform else f"{n}句杂言",
               "linguistic", "symbolic", "B", "句式计量")
        bb.add(subject, "jinti_shape", jinti, "phonetic", "symbolic", "B", "4/8 句齐言五七言")
        ph = get_phonology()
        feet = [s[-1] for s in lines[1::2]]
        votes: Dict[str, int] = {}
        bu_sets = [{pingshui_of(r["yun"]) for r in ph.char_readings(c)} - {""} for c in feet]
        for bs in bu_sets:
            for b in bs:
                votes[b] = votes.get(b, 0) + 1
        major = max(sorted(votes), key=lambda b: votes[b]) if votes else ""
        rhymed = {2 * i + 2: (1.0 if major in bs else 0.0) for i, bs in enumerate(bu_sets)}
        if major:
            bb.add(subject, "rhyme_bu", major, "phonetic", "symbolic", "B", "平水韵（广韵合并推导）")
        for li, v in rhymed.items():
            bb.add(f"line{li}", "rhymed", v, "phonetic", "symbolic", "B", "韵脚归部")
        parallel, hezhang = {}, {}
        for c in perc["linguistic_profile"]["couplets"]:
            parallel[c["couplet"]] = c["score"]
            hezhang[c["couplet"]] = 1.0 if c["hezhang_risk"] else 0.0
            bb.add(f"couplet{c['couplet']}", "parallel", c["score"], "linguistic", "hybrid", "B",
                   "多通道对仗（平仄×范畴传播×分布相似×节奏）")
        rf = perc["phonetic_profile"]["rhyme_feet"]
        sound_keys: Dict[str, float] = {}
        for c in feet:
            for k in self.fx.phon.foot_sound_keys(c):
                sound_keys[k] = sound_keys.get(k, 0.0) + 1.0 / max(1, len(feet))
        for k, v in sound_keys.items():
            bb.add(subject, f"foot_sound:{k}", round(v, 3), "phonetic", "symbolic", "B", "《广韵》音系")
        bb.add(subject, "tone_entropy", f.get("ph_tone_entropy"), "phonetic", "subsymbolic", "B", "四声分布")
        for img in perc["imagery"]:
            bb.add(subject, "imagery", img, "semantic", "symbolic", "A", "意象词库逐字命中")
        emo = perc.get("emotion") or {}
        for e, p in (emo.get("fused") or {}).items():
            bb.add(subject, f"emotion:{e}", p, "semantic", "hybrid",
                   "E" if emo.get("implicit") else "B", "多通道情感融合（对数线性池化）", p)
        st = perc.get("style") or {}
        if st.get("label"):
            bb.add(subject, "style", st["label"], "statistical", "subsymbolic", "B",
                   "时代×文体朴素贝叶斯（语料归纳）", max(st.get("posterior", {}).values() or [0]))
        bb.add(subject, "lm_mean_logprob", f.get("st_lm_mean"), "statistical", "subsymbolic", "B",
               "KN 字三元语言模型")
        img_assoc = {}
        fusion = self.models.emotion_fusion
        if fusion:
            for img in perc["imagery"]:
                d = fusion.img_cond.get(img)
                if d:
                    e, pv = max(d.items(), key=lambda kv: kv[1])
                    img_assoc[img] = (e, round(min(1.0, pv * 2.0), 3))
        return {"jinti": jinti, "regulated": regulated, "parallel": parallel, "hezhang": hezhang,
                "rhymed": rhymed, "rhyme_level": f.get("ph_rhyme_level"),
                "template_conform": (1.0 - f["ph_template_dev"]) if f.get("ph_template_dev") is not None else None,
                "imagery_assoc": img_assoc, "emotion": (emo.get("fused") or {}),
                "sound_keys": sound_keys}

    # ── infer ──
    def _infer(self, lines: List[str], perc: Dict, facts: Dict) -> Dict:
        from .coupling import SoftLogic
        sl = SoftLogic(self.models).evaluate(facts)
        en = perc["energy"]
        s1 = en.get("poeticity") or 0.0
        s2 = sl["satisfaction"]
        in_domain = bool(facts.get("jinti"))
        if not in_domain:
            verdict = ("越域：System1 能量模型以近体诗（真诗 vs 扰动）训练，此作非近体形制，"
                       "诗性分仅供参考；System2 只有通用规则生效")
        elif s1 >= 0.5 and s2 >= 0.8:
            verdict = "双系统一致：统计上像真诗，规则上合律"
        elif s1 < 0.5 and s2 < 0.8:
            verdict = "双系统一致：统计与规则均提示异常"
        elif s1 >= 0.5:
            verdict = "双系统分歧：语言流畅自然，但诗律规则有违（宜查格律/押韵）"
        else:
            verdict = "双系统分歧：合律，但语言分布罕见（或陌生化手法，或生硬）"
        sound_notes = []
        keys = facts.get("sound_keys", {})
        for r in self.models.sound_emotion.significant(top=12):
            if keys.get(r["sound"], 0) >= 0.5:
                sound_notes.append({**r, "direction": "倾向" if r["lift"] > 1 else "回避"})
        return {"energy": en, "soft_logic": sl,
                "dual_process": {"system1_poeticity": s1, "system2_satisfaction": s2,
                                 "verdict": verdict, "in_domain": in_domain,
                                 "note": "System1=数据学得的能量判别（快、整体）；System2=显式软规则（慢、可解释）"},
                "sound_emotion": sound_notes[:4]}

    def _metacognition(self, perc: Dict, inf: Dict) -> Dict:
        emo = perc.get("emotion") or {}
        flags = []
        jsd = emo.get("mean_js_divergence")
        if jsd is not None and jsd > self.config.escalate_jsd:
            flags.append(f"情感通道分歧大（平均 JS 散度 {jsd}）")
        post = perc["style"].get("posterior", {})
        if post and max(post.values()) < 0.6:
            flags.append("文体统计归属不确定（后验<0.6）")
        if not inf["dual_process"].get("in_domain", True):
            flags.append("非近体形制：能量模型越域")
        if "分歧" in inf["dual_process"]["verdict"]:
            flags.append("System1/System2 判断分歧")
        if emo.get("implicit"):
            flags.append("无显式情感标记，情感为隐式推断")
        escalate = bool(flags)
        return {"uncertainty_flags": flags, "escalate": escalate,
                "action": ("升级：调用大模型解释层（结论须过引用核验）" if escalate and self._llm_enabled()
                           else "标注待复核（离线模式不升级）" if escalate else "无需升级"),
                "llm_available": self._llm_enabled()}

    # ── act：分层叙述 ──
    def _narrative(self, subject: str, poem, lines: List[str], perc: Dict, inf: Dict) -> str:
        cite = f"［{poem.poem_id}］" if poem is not None else ""
        pp = perc["phonetic_profile"]
        lp = perc["linguistic_profile"]
        f = perc["features"]
        out = []
        head = (f"《{poem.title}》（{poem.author}，{poem.dynasty}）{cite}" if poem is not None
                else "所给诗稿（非语料作品）")
        out.append(f"{head}神经-符号耦合分析：")
        # 音韵
        rf = pp["rhyme_feet"]
        coda = max(rf["coda_class"], key=rf["coda_class"].get) if rf["feet"] else ""
        seg = [f"【音韵·B】四声分布 平{pp['tone4_distribution']['平']:.0%}/上{pp['tone4_distribution']['上']:.0%}/"
               f"去{pp['tone4_distribution']['去']:.0%}/入{pp['tone4_distribution']['入']:.0%}"]
        if rf["feet"]:
            label = "韵脚" if inf["dual_process"].get("in_domain") else "偶句句脚（非近体，未按词谱判韵位）"
            seg.append(f"{label} {''.join(rf['feet'])} 以{coda}为主（摄：{'、'.join(rf['dominant_she'])}）")
        ph_list = [p for p in pp["phenomena"] if p["relations"] != ["叠字"]][:3]
        if ph_list:
            seg.append("相邻音韵现象 " + "、".join(f"{p['chars']}（{'/'.join(p['relations'])}）" for p in ph_list))
        out.append("；".join(seg) + "。")
        for r in (inf.get("sound_emotion", []) if inf["dual_process"].get("in_domain") else [])[:2]:
            dim, _, val = r["sound"].partition(":")
            more = "偏多" if r["lift"] > 1 else "偏少"
            out.append(f"【声情·B 语料归纳】韵脚{dim}属{val}；语料中此类韵脚与{r['emotion']}类作品共现{more}"
                       f"（提升度 {r['lift']}，G²={r['g2']}），属统计关联而非因果。")
        # 语言学
        rh = [r for r in lp["rhythm"] if r.get("template")]
        if rh:
            tmpl = {r["template"] for r in rh}
            out.append(f"【语言·B】节奏 {'/'.join(sorted(tmpl))}；节奏单位内外凝聚差 {lp['rhythm_fit_mean']}（PMI，正值=统计切分与声律节奏吻合）"
                       + (f"；叠字 {''.join(x['form'] for x in lp['reduplication'][:3])}" if lp["reduplication"] else "")
                       + "。")
        for c in lp["couplets"]:
            if (len(lines) == 8 and c["couplet"] in (2, 3)) or c["verdict"] == "工对":
                out.append(f"【对仗·B】第{c['couplet']}联 {c['verdict']}（多通道分 {c['score']}，平仄相对 "
                           f"{c['tone_opposition_rate']:.0%}，范畴对位 {c['category_match_rate']:.0%}）"
                           + ("，⚠合掌风险" if c["hezhang_risk"] else "") + "。")
        # 统计
        st = perc["style"]
        if st.get("label"):
            ev = "、".join(x["feature"] for x in st.get("evidence_features", [])[:4])
            out.append(f"【文体·B 统计归属】最近似〔{st['label']}〕（后验 {max(st['posterior'].values()):.2f}"
                       + (f"，判别特征：{ev}" if ev else "") + "）——语料分布归纳，非作者/年代鉴定。")
        if perc["poetic_eyes"]:
            e0 = perc["poetic_eyes"][0]
            src_line = (poem.lines[e0["line"] - 1] if poem is not None and e0["line"] - 1 < len(poem.lines)
                        else lines[e0["line"] - 1])
            q = f"「{src_line}」{cite}" if poem is not None else f"〔{src_line}〕"  # 草稿句不作语料引文
            out.append(f"【诗眼候选·E 启发式】{q}第{e0['pos']}字〔{e0['char']}〕"
                       f"（意外度 {e0['surprisal_bits']} bit，{'传统诗眼位' if e0['eye_position'] else '非诗眼位'}）。")
        emo = perc.get("emotion") or {}
        if emo:
            tag = "E 隐式推断" if emo.get("implicit") else "B+E 融合"
            out.append(f"【情感·{tag}】融合首选〔{emo['top']}〕（{emo['fused'][emo['top']]:.2f}），"
                       f"{emo['agreement']}。")
        en = inf["energy"]
        if en.get("poeticity") is not None:
            ch = en["channel_contributions"]
            lead = max(ch, key=lambda k: abs(ch[k]))
            out.append(f"【耦合裁决】System1 诗性 {en['poeticity']}（主导通道：{CHANNEL_CN[lead]}），"
                       f"System2 规则满足度 {inf['soft_logic']['satisfaction']}；"
                       f"{inf['dual_process']['verdict']}。")
        return "\n".join(out)

    def _channel_view(self, perc: Dict) -> Dict:
        pp = dict(perc["phonetic_profile"])
        pp.pop("tone4_sequence", None)
        return {
            "phonetic": pp,
            "linguistic": perc["linguistic_profile"],
            "semantic": {"imagery": perc["imagery"], "emotion": perc.get("emotion"),
                         "line_cohesion": perc["features"].get("se_line_cohesion"),
                         "coherence": perc["features"].get("se_coherence")},
            "statistical": {"style": perc["style"], "line_log2p_per_char": perc["line_log2p"],
                            "poetic_eyes": perc["poetic_eyes"],
                            "lm_mean_log2": perc["features"].get("st_lm_mean")},
            "features": perc["features"],
        }

    # ══════════════════════════════════════════════════════════════
    # 任务二：创作（约束程序 → 神经槽提议 → 验证 → 修复 → 能量重排）
    # ══════════════════════════════════════════════════════════════
    def compose(self, genre: str = "七绝", theme: str = "", keywords: Sequence[str] = (),
                rhyme_char: str = "", qishi: str = "", avoid: Sequence[str] = ()) -> Dict:
        from ..safety import intent_guard
        from .decoder import DECLARATION
        from .verifiers import GENRES, compile_program, hard_pass, run_stack
        t0 = time.time()
        log, bb = EventLog(), Blackboard()
        ig = intent_guard(theme)
        if not ig["allowed"]:
            return {"task": "compose", "blocked": True, "notice": ig["notice"]}
        genre = t2s(genre or "七绝")
        if genre not in GENRES:
            genre = "七绝"
        kws = [t2s(k) for k in keywords if k]
        # perceive：主题 → 意象建议（符号检索）
        if not kws and theme:
            m = self.engine.match(theme, top_k=1)
            kws = [i for i in m["query"]["imagery"]][:2]
        self._emit(log, "perceive", "ThemeParser", f"主题「{theme}」，意象 {kws}",
                   {"theme": theme, "keywords": kws}, t0)
        # ground：约束程序（符号）+ 韵部选择（语义×符号）
        dec = self.decoder
        gen = dec.generate(genre, theme, kws, rhyme_char, qishi, avoid,
                           poem_beam=self.config.poem_beam, line_beam=self.config.line_beam)
        program = gen["program"]
        bb.add("program", "rhyme_bu", gen["rhyme_bu"], "phonetic", "symbolic", "B", "平水韵")
        bb.add("program", "qishi", program["qishi"], "phonetic", "symbolic", "B", "四起式标准谱")
        self._emit(log, "ground", "ConstraintCompiler",
                   f"约束程序：{genre}·{program['qishi']}·{gen['rhyme_bu']}部",
                   {"program": program, "bu_ranking": gen["bu_ranking"]}, t0)
        # act：神经槽提议（大模型可用则并入其候选）
        cands = [{"lines": c["lines"], "origin": "local:constrained-decoder",
                  "decoder_score": c["decoder_score"]} for c in gen["candidates"]]
        llm_used = False
        if self._llm_enabled():
            slot = LLMSlot(self.client)
            try:
                for ls in slot.propose_poems(program, theme, kws, dec.rhyme_chars(gen["rhyme_bu"])):
                    cands.append({"lines": ls, "origin": slot.name})
                llm_used = True
            except Exception as exc:  # 神经槽失败不影响本地路径
                self._emit(log, "act", "LLMSlot", f"大模型提议失败：{type(exc).__name__}", None, t0)
        self._emit(log, "act", "NeuralSlot", f"候选 {len(cands)} 首（"
                   + ("含大模型" if llm_used else "本地约束解码") + "）",
                   [c["lines"] for c in cands], t0)
        # verify + repair
        results = []
        for c in cands:
            lines = c["lines"]
            verdicts = run_stack(lines, program, self.engine.poems, self.engine)
            repairs = []
            rounds = 0
            while not hard_pass(verdicts) and rounds < self.config.max_repair_rounds:
                rounds += 1
                lines, rep = self._repair(lines, program, verdicts, gen["rhyme_bu"])
                repairs += rep
                verdicts = run_stack(lines, program, self.engine.poems, self.engine)
            feats = self.fx.extract(lines)["features"]
            score = self.models.energy.score(feats) if self.models.energy else {"poeticity": 0.0}
            results.append({"lines": lines, "origin": c["origin"], "repairs": repairs,
                            "hard_pass": hard_pass(verdicts),
                            "verdicts": [v.to_dict() for v in verdicts],
                            "energy": score})
        n_pass = sum(r["hard_pass"] for r in results)
        self._emit(log, "verify", "VerifierStack", f"{n_pass}/{len(results)} 首过硬约束",
                   [(r["lines"], r["hard_pass"]) for r in results], t0)
        self._emit(log, "repair", "SymbolicDiagnosis→StatisticalRepair",
                   f"修复 {sum(len(r['repairs']) for r in results)} 处",
                   [r["repairs"] for r in results], t0)
        # infer：能量重排（System1）+ 软逻辑（System2）
        passing = [r for r in results if r["hard_pass"]] or results
        from .coupling import SoftLogic
        sl = SoftLogic(self.models)
        for r in passing:
            perc = self._perceive_light(r["lines"])
            facts = self._ground(Blackboard(), "cand", r["lines"], perc, None)
            r["soft_logic"] = sl.evaluate(facts)["satisfaction"]
        passing.sort(key=lambda r: (-(r["energy"].get("poeticity") or 0.0), -r.get("soft_logic", 0.0),
                                    "".join(r["lines"])))
        best = passing[0] if passing else None
        self._emit(log, "infer", "EnergyReranker",
                   f"能量重排：最优诗性 {best['energy'].get('poeticity') if best else None}",
                   {"best": best["lines"] if best else None}, t0)
        result = {
            "task": "compose", "declaration": DECLARATION, "genre": genre, "theme": theme,
            "keywords": kws, "program": program, "rhyme_bu": gen["rhyme_bu"],
            "bu_ranking": gen["bu_ranking"],
            "poem": best["lines"] if best else None,
            "best": best, "alternatives": passing[1:4],
            "n_candidates": len(results), "n_hard_pass": n_pass,
            "neural_slot": "llm+local" if llm_used else "local:constrained-decoder",
            "note": ("本地神经槽 = KN 字三元语言模型 × PPMI 语义引导 × 位置先验，在符号约束掩码下集束搜索；"
                     "合律由构造保证，诗意由统计模型与能量重排逼近——质量上限受限于 n-gram 模型，"
                     "接入真实大模型后其候选同样须过验证器栈。"),
        }
        self._emit(log, "report", "NeSyHarness", "呈现完成", {"poem": result["poem"]}, t0)
        return self._finish(result, bb, log)

    def _repair(self, lines: List[str], program: Dict, verdicts, bu: str):
        dec = self.decoder
        lines = list(lines)
        sites_by_line: Dict[int, List[Dict]] = {}
        for v in verdicts:
            for s in v.repair_sites:
                sites_by_line.setdefault(s["line"], []).append(s)
        reps = []
        for li, sites in sorted(sites_by_line.items()):
            if li >= len(lines) or li >= len(program["lines"]):
                continue
            used_feet = {lines[k][-1] for k, sp in enumerate(program["lines"])
                         if sp["rhyme"] and k != li and k < len(lines)}
            r = dec.repair_line(lines[li], program["lines"][li], sites, bu, used_feet)
            if r["changes"]:
                reps.append({"line": li + 1, "before": lines[li], "after": r["line"],
                             "changes": r["changes"]})
                lines[li] = r["line"]
        return lines, reps

    # ══════════════════════════════════════════════════════════════
    # 任务五：迭代优化（提议 × 评审 × 文本梯度 × 受控多轮）
    # ══════════════════════════════════════════════════════════════
    def optimize(self, genre: str = "", theme: str = "", keywords: Sequence[str] = (),
                 draft: Optional[Sequence[str]] = None, rhyme_char: str = "", qishi: str = "",
                 rhyme_bu: str = "", config=None) -> Dict:
        """两种模式：
        * compose（无草稿）：约束解码器（+大模型初稿）作初始种群，迭代提升；
        * polish（有草稿）：以原稿为初始个体，改动比例为硬约束、忠实度为软目标；
          结果只作「修改建议稿」，原稿不被改动。"""
        from ..safety import intent_guard
        from .decoder import DECLARATION
        from .optimizer import (IterativeOptimizer, LLMReviser, LocalReviser, Objective,
                                OptimizerConfig, feedback_text)
        from .verifiers import GENRES, compile_program
        cfg = config or OptimizerConfig()
        t0 = time.time()
        log, bb = EventLog(), Blackboard()
        ig = intent_guard(theme)
        if not ig["allowed"]:
            return {"task": "optimize", "blocked": True, "notice": ig["notice"]}
        kws = [t2s(k) for k in keywords if k]
        theme = t2s(theme or "")
        dec = self.decoder
        reference: Optional[List[str]] = None
        init: List = []
        if draft:
            cl = [s for s in (clean_line(x) for x in draft) if s]
            if not cl:
                return self.engine.err("EMPTY_DRAFT", "请提供草稿诗句（每行一句）")
            g, qs, bu, _ = self._infer_program(cl, t2s(genre or ""), rhyme_bu)
            if not g or not bu:
                return self.engine.err("NOT_JINTI", "润色模式仅支持五绝/七绝/五律/七律，且须能从偶句句脚判定平水韵部")
            program = compile_program(g, qs, bu)
            if program["n_lines"] != len(cl) or any(len(x) != program["char_n"] for x in cl):
                return self.engine.err("FORM_MISMATCH", f"草稿句数/字数与{g}不合，无法在同一约束程序下润色")
            genre, mode, reference = g, "polish", cl
            init.append((cl, "draft"))   # 不合律处由优化器守门环节生成「符号修复」子代
            self._emit(log, "perceive", "DraftParser", f"润色模式：{g}·{qs}·{bu}部，原稿 {len(cl)} 句",
                       {"draft": cl, "program": program["qishi"]})
        else:
            genre = t2s(genre or "七绝")
            if genre not in GENRES:
                genre = "七绝"
            if not kws and theme:
                m = self.engine.match(theme, top_k=1)
                kws = [i for i in m["query"]["imagery"]][:2]
            gen = dec.generate(genre, theme, kws, rhyme_char, qishi,
                               poem_beam=max(cfg.population, self.config.poem_beam),
                               line_beam=self.config.line_beam)
            program, bu, mode = gen["program"], gen["rhyme_bu"], "compose"
            init = [(c["lines"], "local:constrained-decoder") for c in gen["candidates"]]
            self._emit(log, "perceive", "ThemeParser", f"创作模式：主题「{theme}」，意象 {kws}",
                       {"theme": theme, "keywords": kws})
        bb.add("program", "rhyme_bu", bu, "phonetic", "symbolic", "B", "平水韵")
        bb.add("program", "qishi", program["qishi"], "phonetic", "symbolic", "B", "四起式标准谱")
        self._emit(log, "ground", "ConstraintCompiler", f"约束程序：{genre}·{program['qishi']}·{bu}部",
                   {"program": program})
        anchor = theme or ("".join(reference) if reference else "")
        obj = Objective(self, program, anchor, kws, weights=cfg.weights, reference=reference,
                        max_edit_ratio=cfg.max_edit_ratio)
        reviser = LocalReviser(self, program, bu, anchor, kws)
        use_llm = self._llm_enabled() if cfg.use_llm is None else (cfg.use_llm and self._llm_enabled())
        llm = LLMReviser(self.client, cfg.max_llm_calls if cfg.max_llm_calls is not None
                         else self.config.max_llm_calls) if use_llm else None
        if llm and mode == "compose":
            init += [(ls, llm.name) for ls, _ in llm.propose_initial(program, theme, kws, dec.rhyme_chars(bu))]
        self._emit(log, "act", "Proposers", f"初始种群 {len(init)}；提议者：本地修订器"
                   + (f" + {llm.name}（预算 {llm.max_calls} 次）" if llm else "（大模型未接入）"),
                   {"init": [x[0] for x in init], "origins": [x[1] for x in init]})

        def on_round(row: Dict) -> None:
            data = {k: v for k, v in row.items() if k != "t_ms"}  # 计时不进链式哈希
            summary = (f"第{row['round']}轮：最优 {row['best_fitness']}"
                       f"{'' if row['best_feasible'] else '（未合律）'}，"
                       f"子代 {row['n_children']}（合律 {row['children_feasible']}）"
                       + (f"，{row['event']}" if row.get("event") else ""))
            self._emit(log, "optimize", "IterativeOptimizer", summary, data)

        opt = IterativeOptimizer(self, obj, reviser, cfg, llm=llm, theme=theme, keywords=kws,
                                 on_round=on_round)
        rep = opt.run(init)
        if rep.get("error"):
            return self.engine.err("OPTIMIZE_FAILED", "初始种群为空（约束程序下无可解码候选）")
        best = rep["best"]
        self._emit(log, "verify", "VerifierStack", "；".join(best["verdicts"]),
                   {"best": best["lines"], "feasible": best["feasible"]})
        bb.add("best", "fitness", best["fitness"], "statistical", "hybrid", "B", "Objective")
        bb.add("best", "feasible", best["feasible"], "symbolic", "symbolic", "B", "VerifierStack")
        for k, v in best["scores"].items():
            bb.add("best", f"score:{k}", v, "statistical", "hybrid", "B", "Objective")
        if mode == "polish":
            decl = ("【润色声明】以下为迭代优化得到的修改建议稿，原稿不被改动，采纳与否由作者决定；"
                    "评审分只反映本系统的度量口径，不等于诗艺高下。")
        else:
            decl = DECLARATION
        result = {
            "task": "optimize", "mode": mode, "declaration": decl, "genre": genre, "theme": theme,
            "keywords": kws, "program": program, "rhyme_bu": bu, "draft": reference,
            "poem": best["lines"] if best["feasible"] or mode == "compose" else None,
            **rep,
            "feedback_on_best": feedback_text(obj, obj.evaluate(best["lines"]),
                                              obj.diagnose(obj.evaluate(best["lines"]))),
            "note": ("迭代优化 = 评审（硬约束 + 诗性/规则/主题/典型度/新颖度）→ 文本梯度（带坐标的诊断）"
                     "→ 提议（本地算子由 UCB 自适应分配；大模型以 OPRO 式历史轨迹 + 文本梯度为提示）"
                     "→ 验证器守门与符号修复 → 约束支配选择。"),
            "goodhart": ("评审分上升只说明更符合本系统的度量口径；旁证裁判（文体古典度、4-gram 袭用率）"
                         "不参与优化，用于检查是否在「刷分」。见 docs/NESY.md 评测 E5。"),
        }
        self._emit(log, "report", "NeSyHarness",
                   f"停止：{rep['stop_reason']}；评审分 {rep['initial']['fitness']}→{best['fitness']}",
                   {"poem": result["poem"], "lineage": [x["op"] for x in rep["lineage"]]})
        return self._finish(result, bb, log)

    # ══════════════════════════════════════════════════════════════
    # 任务三：诊稿（用户草稿：诊断 + 最小编辑修复建议，绝不静默改稿）
    # ══════════════════════════════════════════════════════════════
    def _infer_program(self, cl: List[str], genre: str = "", rhyme_bu: str = ""):
        """草稿 → (体裁, 起式, 韵部, 律则初筛)。体裁按句数×字数推断；起式取四式最佳拟合；
        韵部取偶句句脚平声所属平水韵部的多数票。非近体返回空体裁。"""
        from ..extract.phonology import get_phonology, pingshui_of
        from .verifiers import GENRES
        char_n, n = len(cl[0]), len(cl)
        inferred = {(5, 4): "五绝", (7, 4): "七绝", (5, 8): "五律", (7, 8): "七律"}.get((char_n, n), "")
        genre = t2s(genre) if t2s(genre or "") in GENRES else inferred
        if not genre:
            return "", "", rhyme_bu, None
        ph = get_phonology()
        ana = ph.analyze_poem(cl, [s[-1] for s in cl[1::2]])
        fits = ana.get("template_match") or {}
        qishi = fits.get("best_fit") or ("仄起入韵" if char_n == 7 else "仄起不入韵")
        screening = {"issues": ana.get("issues", []),
                     "template_fit": {k: fits.get(k) for k in ("best_fit", "all_fits")},
                     "note": "失粘/失对为初筛；拗救与变格不判（诚实边界）"}
        if not rhyme_bu:
            votes: Dict[str, int] = {}
            for s in cl[1::2]:
                for r in ph.char_readings(s[-1]):
                    b = pingshui_of(r["yun"])
                    if b and r["tone"] == "平":
                        votes[b] = votes.get(b, 0) + 1
            rhyme_bu = max(sorted(votes), key=lambda b: votes[b]) if votes else ""
        return genre, qishi, rhyme_bu, screening

    def critique(self, lines: Sequence[str], genre: str = "", rhyme_bu: str = "") -> Dict:
        from .verifiers import compile_program, run_stack
        t0 = time.time()
        log, bb = EventLog(), Blackboard()
        cl = [s for s in (clean_line(x) for x in lines) if s]
        if not cl:
            return self.engine.err("EMPTY_DRAFT", "请提供草稿诗句（每行一句）")
        genre, qishi, rhyme_bu, screening = self._infer_program(cl, genre, rhyme_bu)
        perc = self._perceive(cl)
        self._emit(log, "perceive", "FeatureExtractor", "草稿四通道感知完成", perc["features"], t0)
        out: Dict = {"task": "critique", "lines": cl, "genre": genre or "非近体（只做通用分析）",
                     "declaration": "【诊稿声明】以下为形式诊断与修改建议，采纳与否由作者决定；不改动原稿。"}
        if genre:
            out["rule_screening"] = screening
            program = compile_program(genre, qishi, rhyme_bu)
            verdicts = run_stack(cl, program, self.engine.poems, self.engine)
            self._emit(log, "verify", "VerifierStack",
                       "；".join(v.summary for v in verdicts), [v.to_dict() for v in verdicts], t0)
            fixed, reps = self._repair(cl, program, verdicts, rhyme_bu) if rhyme_bu else (cl, [])
            self._emit(log, "repair", "SymbolicDiagnosis→StatisticalRepair",
                       f"建议修改 {sum(len(r['changes']) for r in reps)} 处", reps, t0)
            after = run_stack(fixed, program, self.engine.poems, self.engine) if reps else verdicts
            out.update({"program": program, "verdicts": [v.to_dict() for v in verdicts],
                        "suggestions": reps,
                        "suggested_version": fixed if reps else None,
                        "suggested_version_verdicts": [v.to_dict() for v in after] if reps else None})
        facts = self._ground(bb, "draft", cl, perc, None)
        inf = self._infer(cl, perc, facts)
        self._emit(log, "infer", "Coupler", inf["dual_process"]["verdict"], inf["energy"], t0)
        out["coupling"] = inf
        out["channels"] = self._channel_view(perc)
        out["narrative"] = self._narrative("draft", None, cl, perc, inf)
        self._emit(log, "report", "NeSyHarness", "呈现完成", None, t0)
        return self._finish(out, bb, log)

    # ══════════════════════════════════════════════════════════════
    # 任务四：字的四通道档案（音韵 × 语义 × 语言 × 统计）
    # ══════════════════════════════════════════════════════════════
    def char_profile(self, ch: str, k: int = 10) -> Dict:
        ch = t2s((ch or "").strip())[:1]
        if not ch or not cjk_chars(ch):
            return self.engine.err("BAD_CHAR", "请提供一个汉字")
        m = self.models
        phon = self.fx.phon
        readings = [{key: r.get(key) for key in ("tone4", "initial", "place", "manner", "yun", "she",
                                                 "grade", "hongxi", "kaihe", "coda", "coda_class")
                     if r.get(key)} for r in phon.readings(ch)]
        cat, conf, src = self.fx.ling.category(ch)
        pos_pref = []
        for n in (5, 7):
            row = [(i + 1, round(m.pos.log_ratio(ch, n, i), 3)) for i in range(n)]
            best = max(row, key=lambda x: x[1])
            pos_pref.append({"line_len": n, "log_ratio_by_pos": row, "preferred_pos": best[0]})
        neigh = m.sem.neighbors(ch, k)
        succ = m.lm.succ.get(ch, [])[:12]
        freq = m.pos.unigram.get(ch, 0)
        return {"nesy": "char", "char": ch,
                "phonetic": {"readings": readings, "n_readings": len(readings),
                             "source": "《广韵》（ytenx 音系表推导）", "layer": "B"},
                "semantic": {"neighbors": [{"char": c, "sim": round(s, 3)} for c, s in neigh],
                             "space": "PPMI 字共现空间（窗口 3）", "layer": "B"},
                "linguistic": {"category": cat or "—", "confidence": round(conf, 3), "via": src,
                               "note": "种子词表 + 语义近邻 kNN 传播（propagated 为统计推断，E 层）"},
                "statistical": {"corpus_freq": freq, "position_preference": pos_pref,
                                "top_successors": succ, "layer": "B"}}

    # ── 收尾：附运行记录 ──
    def _finish(self, result: Dict, bb: Blackboard, log: EventLog) -> Dict:
        result["harness"] = {
            "architecture": "NeSy Harness：perceive→ground→infer→act→verify→repair→(optimize)→report",
            "events": log.to_list(), "trace_digest": log.head,
            "blackboard": bb.summary(), "facts": bb.to_list(60),
            "models": {"version": self.models.meta.get("version"),
                       "fingerprint": self.models.meta.get("fingerprint", ""),
                       "energy_auc_heldout": (self.models.energy.report.get("auc_heldout")
                                              if self.models.energy else None)},
            "backend": getattr(self.client, "backend", "local"),
        }
        return result


_harness: Optional[NeSyHarness] = None


def get_harness() -> NeSyHarness:
    global _harness
    if _harness is None:
        _harness = NeSyHarness()
    return _harness


def compact(result: Dict) -> Dict:
    """工具面/对话面的精简视图：保留结论、证据层与可审计摘要，去掉逐通道明细。"""
    if not isinstance(result, dict) or result.get("error") or result.get("blocked"):
        return result
    task = result.get("task")
    h = result.get("harness", {})
    trace = {"trace_digest": h.get("trace_digest", "")[:16],
             "stages": [f"{e['stage_cn']}:{e['summary']}" for e in h.get("events", [])],
             "blackboard": h.get("blackboard"), "models": h.get("models")}
    out: Dict[str, Any] = {"nesy": task, "harness_trace": trace}
    if task == "analyze":
        cp = result["coupling"]
        en = cp["energy"]
        out.update({
            "poem": result["poem"], "narrative": result["narrative"],
            "energy": {k: en.get(k) for k in ("poeticity", "channel_contributions",
                                               "paradigm_contributions", "top_factors")},
            "soft_logic": {k: cp["soft_logic"].get(k) for k in ("satisfaction", "violations")},
            "dual_process": cp["dual_process"], "sound_emotion": cp.get("sound_emotion"),
            "metacognition": result["metacognition"],
            "interpretation": result.get("interpretation"),
            "verification_passed": result["verification"]["passed"],
        })
    elif task == "compose":
        best = result.get("best") or {}
        out.update({
            "declaration": result["declaration"], "genre": result["genre"], "theme": result["theme"],
            "keywords": result["keywords"], "rhyme_bu": result["rhyme_bu"],
            "qishi": result["program"]["qishi"],
            "program_marks": [s["marks"] for s in result["program"]["lines"]],
            "composed": result.get("poem"),
            "hard_pass": best.get("hard_pass"),
            "verdicts": [v["summary"] for v in best.get("verdicts", [])],
            "poeticity": (best.get("energy") or {}).get("poeticity"),
            "soft_logic": best.get("soft_logic"), "repairs": best.get("repairs"),
            "alternatives": [a["lines"] for a in result.get("alternatives", [])],
            "n_candidates": result["n_candidates"], "n_hard_pass": result["n_hard_pass"],
            "neural_slot": result["neural_slot"], "note": result["note"],
        })
    elif task == "optimize":
        best, init = result["best"], result["initial"]
        out.update({
            "declaration": result["declaration"], "mode": result["mode"], "genre": result["genre"],
            "theme": result["theme"], "keywords": result["keywords"], "rhyme_bu": result["rhyme_bu"],
            "qishi": result["program"]["qishi"], "draft": result.get("draft"),
            "optimized": best["lines"], "feasible": best["feasible"],
            "initial": {k: init[k] for k in ("lines", "feasible", "fitness", "scores")},
            "best": {k: best[k] for k in ("fitness", "scores", "verdicts", "judges")},
            "initial_judges": init.get("judges"),
            "improvement": result["improvement"], "diff": result["diff"],
            "lineage": [f"R{x['round']}·{x['op_cn']}：{x['change']}（{x['fitness']}）"
                        for x in result["lineage"] if x["change"]],
            "trajectory": [{k: r.get(k) for k in ("round", "best_fitness", "mean_fitness", "feasible_rate",
                                                   "n_children", "children_feasible", "llm_calls", "event")}
                           for r in result["trajectory"]],
            "remaining_findings": result["remaining_findings"], "stop_reason": result["stop_reason"],
            "operators": {k: f"{v['improved']}/{v['tried']}" for k, v in result["operator_stats"].items()
                          if v["tried"]},
            "llm": result.get("llm"), "llm_downgrade": result.get("llm_downgrade"),
            "n_evaluations": result["n_evaluations"], "goodhart": result["goodhart"],
        })
    elif task == "critique":
        cp = result["coupling"]
        out.update({
            "declaration": result["declaration"], "draft": result["lines"], "genre": result["genre"],
            "verdicts": [v["summary"] for v in result.get("verdicts", [])],
            "rule_issues": [i.get("rule") for i in (result.get("rule_screening") or {}).get("issues", [])],
            "issues": [i for v in result.get("verdicts", []) for i in v["issues"]][:12],
            "suggestions": result.get("suggestions"),
            "suggested_version": result.get("suggested_version"),
            "poeticity": cp["energy"].get("poeticity"),
            "dual_process": cp["dual_process"], "narrative": result["narrative"],
        })
    return out
