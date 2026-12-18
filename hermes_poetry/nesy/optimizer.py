"""迭代优化（Iterative NeSy Optimization）：大模型/统计提议 × 符号-统计评审 × harness 受控迭代。

一次生成很难兼顾格律、诗意、切题与新颖。本模块把创作（或润色）变成一个**受控的优化回路**：

    ┌──────────────────────────── 每一轮（round）────────────────────────────┐
    │ ① 评审 Objective：硬约束（格律/押韵/原创/改动预算）→ 可行性与违例数；      │
    │    软目标 = System1 诗性 + System2 规则满足度 + 主题 + 典型度 + 新颖度     │
    │ ② 诊断 diagnose：把评审拆成带位置、带严重度的「文本梯度」                  │
    │    （哪一句、哪一字、哪一联、为什么），并映射到可执行的修改算子             │
    │ ③ 提议 propose：                                                         │
    │    · 本地修订器（离线、确定性）：重写最弱句 / 换字 / 换韵 / 对仗打磨 /      │
    │      破套语 / 联级交叉；算子预算由自适应多臂老虎机（UCB）按历史增益分配     │
    │    · 大模型修订器：OPRO 式元提示 = 约束谱 + 按分升序的历史方案轨迹 +        │
    │      当前最优方案的文本梯度；大模型只给候选                                │
    │ ④ 守门 verify/repair：候选必须过验证器栈，违例位交给符号诊断 + 统计最小编辑 │
    │ ⑤ 选择 select：约束支配排序（可行 > 违例少 > 适应度高）+ 多样性去重 + 精英保留│
    └──────── 早停（耐心/目标分/时间/大模型调用预算）· 停滞时升级大模型 ─────────┘

设计要点（与「直接让大模型反复改」的区别）：
  * 评审是**可解释的符号-统计混合体**，反馈带坐标，本地算子与大模型共用同一份文本梯度；
  * 「典型度」按预留集真诗标定：beam 解码输出比真诗**可预测约 3σ**（语言模型
    退化），故不最大化似然，而惩罚超出真诗分布带的过度可预测与过度陌生；
  * 信任校准：大模型候选修复后可行率持续偏低时，harness 自动降级为本地修订；
  * 全程事件链可审计；离线（本地修订器）同输入同模型结果逐字节可复现。

古德哈特风险（如实声明）：优化器优化的正是评审本身，评审分上升不等于诗更好。
评测（eval.E5）因此另报**不参与优化的旁证裁判**（文体古典度、4-gram 袭用率、
集合多样性），并与「同等评测预算下多采样取最优」基线比较。
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .distributional import clean_line, cosine, is_reserved, reserved_fold
from .phonetic import tone_class
from .verifiers import hard_pass, originality_index, run_stack

DEFAULT_WEIGHTS = {"poeticity": 0.30, "soft_logic": 0.20, "theme": 0.20,
                   "typicality": 0.15, "novelty": 0.15}
FIDELITY_WEIGHT = 0.20          # 润色模式：忠实于原稿
FORMULAIC_MIN_COUNT = 20        # 训练语料中出现 ≥20 次的三字串视为套语
GUARD_PENALTY = 2.0             # 护栏：System1 诗性低于下限时，每差 0.01 扣 0.02 适应度
COMPONENT_CN = {"poeticity": "诗性（System1）", "soft_logic": "规则满足（System2）",
                "theme": "主题贴合", "typicality": "典型度", "novelty": "新颖度",
                "fidelity": "忠实原稿"}
OPERATORS = ("regen_line", "char_polish", "rhyme_swap", "parallel_polish",
             "cliche_break", "crossover", "revert_line")
OPERATOR_CN = {"regen_line": "重写整句", "char_polish": "换字", "rhyme_swap": "换韵脚",
               "parallel_polish": "对仗打磨", "cliche_break": "破套语", "crossover": "联级交叉",
               "revert_line": "回退原句", "repair": "符号修复", "llm_revise": "大模型修订",
               "init": "初始"}


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


# ══════════════════════════════════════════════════════════════════
# 0. 典型度标定（预留集真诗，KN 语言模型逐字 log2 概率）
# ══════════════════════════════════════════════════════════════════

def typicality_calibration(models, poems: Sequence, n: int = 300) -> Dict[str, float]:
    """在预留 fold1 的近体真诗上标定「每句字均 log2 概率」的均值/标准差与最差句分布。
    结果缓存在 models.meta 上（随模型指纹失效）。"""
    cache = models.meta.get("_typicality")
    if cache:
        return cache
    from .coupling import JINTI
    lm = models.lm
    sel = []
    for p in poems:
        if p.genre in JINTI and len(p.lines) in (4, 8) and is_reserved(p.poem_id) \
                and reserved_fold(p.poem_id) == 1:
            ls = [clean_line(x) for x in p.lines]
            if len({len(s) for s in ls}) == 1 and len(ls[0]) in (5, 7):
                sel.append(ls)
        if len(sel) >= n:
            break
    means, mins = [], []
    for ls in sel:
        per = [-sum(lm.logprob_line(s)[1]) / len(s) for s in ls]
        means.append(sum(per) / len(per))
        mins.append(min(per))

    def ms(xs):
        if not xs:
            return -8.5, 1.5
        mu = sum(xs) / len(xs)
        return mu, (math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0)

    mu, sd = ms(means)
    mu_min, sd_min = ms(mins)
    cal = {"mean": round(mu, 4), "sd": round(sd, 4), "min_mean": round(mu_min, 4),
           "min_sd": round(sd_min, 4), "n": len(sel)}
    models.meta["_typicality"] = cal
    return cal


# ══════════════════════════════════════════════════════════════════
# 1. 评审 Objective
# ══════════════════════════════════════════════════════════════════

@dataclass
class Evaluation:
    lines: List[str]
    feasible: bool
    violations: int
    fitness: float
    scores: Dict[str, float]
    verdicts: List[Any] = field(default_factory=list)       # Verdict 对象（修复要用）
    detail: Dict[str, Any] = field(default_factory=dict)     # 诊断所需中间量
    judges: Dict[str, Any] = field(default_factory=dict)     # 不参与优化的旁证

    def key(self) -> Tuple:
        """约束支配排序键：可行优先 → 违例少 → 适应度高 → 文本（确定性破平）。"""
        return (0 if self.feasible else 1, self.violations, -self.fitness, "".join(self.lines))

    def to_dict(self) -> Dict:
        return {"lines": self.lines, "feasible": self.feasible, "violations": self.violations,
                "fitness": round(self.fitness, 4),
                "scores": {k: round(v, 4) for k, v in self.scores.items()},
                "verdicts": [v.summary for v in self.verdicts],
                "judges": self.judges}


class _NullBoard:
    def add(self, *a, **k):
        return None


class Objective:
    """符号-统计混合评审。硬约束决定可行性；软目标加权为适应度（0–1）。"""

    def __init__(self, harness, program: Dict, theme: str = "", keywords: Sequence[str] = (),
                 weights: Optional[Dict[str, float]] = None,
                 reference: Optional[Sequence[str]] = None, max_edit_ratio: float = 0.35):
        from .coupling import SoftLogic
        self.h = harness
        self.m = harness.models
        self.program = program
        self.theme = theme
        self.keywords = [k for k in keywords if k]
        self.kw_chars = {c for k in self.keywords for c in clean_line(k)}
        q = (theme or "") + "".join(self.keywords)
        self.theme_vec = self.m.sem.text_vector(q) if q else {}
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.reference = [clean_line(x) for x in reference] if reference else None
        self.max_edit_ratio = max_edit_ratio
        if self.reference:
            self.weights.setdefault("fidelity", FIDELITY_WEIGHT)
        self.calib = typicality_calibration(self.m, harness.engine.poems)
        self.guard_floor: Optional[float] = None
        self.sl = SoftLogic(self.m)
        self._cache: Dict[str, Evaluation] = {}
        self.n_evals = 0

    # ── 组件打分 ──
    def edit_ratio(self, lines: Sequence[str]) -> float:
        if not self.reference:
            return 0.0
        tot = sum(len(s) for s in self.reference) or 1
        diff = 0
        for a, b in zip(self.reference, lines):
            diff += sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
        diff += sum(len(s) for s in self.reference[len(lines):])
        return diff / tot

    def typicality(self, per_line: Sequence[float]) -> Tuple[float, float, float]:
        """两侧典型度：惩罚比真诗均值高出 2σ 的过度可预测，与最差句低于真诗 1σ 的过度陌生。"""
        c = self.calib
        mean_lp = sum(per_line) / len(per_line)
        min_lp = min(per_line)
        t_pred = _sigmoid((c["mean"] + 2.0 * c["sd"] - mean_lp) / 1.0)
        t_surp = _sigmoid((min_lp - (c["min_mean"] - c["min_sd"])) / 1.0)
        return t_pred * t_surp, mean_lp, min_lp

    def formulaic(self, lines: Sequence[str]) -> List[Dict]:
        c3 = self.m.lm.c3
        out = []
        for li, s in enumerate(lines):
            for i in range(len(s) - 2):
                g = s[i:i + 3]
                n = c3.get(g, 0)
                if n >= FORMULAIC_MIN_COUNT:
                    out.append({"line": li, "pos": i, "gram": g, "count": n})
        return out

    def evaluate(self, lines: Sequence[str]) -> Evaluation:
        lines = [clean_line(x) for x in lines]
        key = "/".join(lines)
        if key in self._cache:
            return self._cache[key]
        self.n_evals += 1
        prog = self.program
        verdicts = run_stack(lines, prog, self.h.engine.poems, None)
        violations = 0
        for v in verdicts:
            if v.severity == "hard" and not v.passed:
                violations += max(1, len([i for i in v.issues if "note" not in i]))
        er = self.edit_ratio(lines)
        over_budget = bool(self.reference) and er > self.max_edit_ratio + 1e-9
        if over_budget:   # 超预算越多违例越多：搜索被拉回预算边界附近，而不是放任大改
            violations += 1 + int((er - self.max_edit_ratio) / 0.05)
        form_ok = verdicts[0].passed
        scores: Dict[str, float] = {}
        detail: Dict[str, Any] = {"edit_ratio": round(er, 4), "over_budget": over_budget}
        if form_ok:
            perc = self.h._perceive_light(lines)
            feats = perc["features"]
            en = self.m.energy.score(feats) if self.m.energy else {"poeticity": 0.0, "top_factors": []}
            facts = self.h._ground(_NullBoard(), "cand", lines, perc, None)
            slr = self.sl.evaluate(facts)
            text_vec = self.m.sem.text_vector("".join(lines))
            cos_all = cosine(text_vec, self.theme_vec) if self.theme_vec else 0.5
            theme = min(1.0, cos_all / 0.45)
            if self.kw_chars:
                cov = len(self.kw_chars & set("".join(lines))) / len(self.kw_chars)
                theme = 0.7 * theme + 0.3 * cov
            per_line = perc["line_log2p"]
            typ, mean_lp, min_lp = self.typicality(per_line)
            form = self.formulaic(lines)
            n_tri = sum(max(0, len(s) - 2) for s in lines) or 1
            novelty = max(0.0, 1.0 - (len(form) / n_tri) / 0.08)
            scores = {"poeticity": en.get("poeticity") or 0.0, "soft_logic": slr["satisfaction"],
                      "theme": theme, "typicality": typ, "novelty": novelty}
            if self.reference:
                scores["fidelity"] = max(0.0, 1.0 - er / max(1e-9, self.max_edit_ratio))
            detail.update({
                "line_log2p": per_line, "mean_lp": mean_lp, "min_lp": min_lp,
                "formulaic": form, "couplets": perc["linguistic_profile"]["couplets"],
                "soft_violations": slr["violations"][:5],
                "energy_factors": en.get("top_factors", []),
                "line_theme": ([cosine(self.m.sem.text_vector(s), self.theme_vec) for s in lines]
                               if self.theme_vec else []),
                "theme_cos": cos_all,
            })
        else:
            scores = {k: 0.0 for k in self.weights}
        wsum = sum(self.weights.values()) or 1.0
        fitness = sum(self.weights[k] * scores.get(k, 0.0) for k in self.weights) / wsum
        if self.guard_floor is not None and form_ok and scores.get("poeticity", 1.0) < self.guard_floor:
            short = self.guard_floor - scores["poeticity"]
            detail["guard_shortfall"] = round(short, 4)
            fitness = max(0.0, fitness - GUARD_PENALTY * short)
        ev = Evaluation(lines=list(lines), feasible=hard_pass(verdicts) and not over_budget,
                        violations=violations, fitness=fitness, scores=scores,
                        verdicts=verdicts, detail=detail)
        self._cache[key] = ev
        return ev

    def set_guard(self, floor: Optional[float]) -> None:
        """护栏指标（guardrail）：把留出验证最强的 System1 诗性设为「不得明显变差」的下限。"""
        self.guard_floor = floor
        self._cache.clear()

    def judges(self, lines: Sequence[str]) -> Dict[str, Any]:
        """旁证裁判（不参与优化）：文体古典度（时代×文体 NB）、4-gram 袭用率、
        句间语义连贯度（各句 PPMI 向量两两余弦均值；评审只看「句 vs 主题」，不看句与句）。"""
        post = self.m.style.predict("\n".join(lines)).get("posterior", {})
        idx4 = originality_index(self.h.engine.poems, n=4)
        grams = [s[i:i + 4] for s in lines for i in range(len(s) - 3)]
        copy4 = sum(1 for g in grams if g in idx4) / len(grams) if grams else 0.0
        return {"classicality": round(post.get("唐诗", 0.0) + post.get("宋诗", 0.0), 4),
                "copy4_rate": round(copy4, 4), "coherence": round(coherence(self.m, lines), 4)}

    # ── 诊断：文本梯度 ──
    def diagnose(self, ev: Evaluation, limit: int = 10) -> List[Dict]:
        """把评审拆成带坐标、带严重度、带建议算子的发现（finding）。"""
        lines = ev.lines
        prog = self.program
        found: List[Dict] = []
        for v in ev.verdicts:
            if v.passed or v.severity != "hard":
                continue
            if v.name == "prosody":
                for it in v.issues:
                    if "note" in it:
                        continue
                    found.append({"kind": "prosody", "line": it["line"] - 1, "pos": it["pos"] - 1,
                                  "severity": 1.0, "ops": ["repair", "char_polish"],
                                  "text": f"第{it['line']}句第{it['pos']}字「{it['char']}」须{it['need']}声（严格位）"})
            elif v.name == "rhyme":
                for it in v.issues:
                    found.append({"kind": "rhyme", "line": it["line"] - 1, "pos": None, "severity": 1.0,
                                  "ops": ["rhyme_swap"],
                                  "text": f"第{it['line']}句韵脚「{it['char']}」{it['problem']}"})
            elif v.name == "originality":
                for it in v.issues:
                    found.append({"kind": "originality", "line": it["line"] - 1, "pos": None,
                                  "severity": 1.0, "ops": ["regen_line"],
                                  "text": f"第{it['line']}句含古人成句「{it['span']}」，须改写"})
            elif v.name == "form":
                found.append({"kind": "form", "line": None, "pos": None, "severity": 1.0, "ops": [],
                              "text": "句数/字数不合格式：" + "；".join(i.get("problem", "") for i in v.issues)})
        d = ev.detail
        if d.get("over_budget") and self.reference:
            worst = max(range(len(lines)), key=lambda i: (sum(1 for x, y in zip(self.reference[i], lines[i])
                                                              if x != y), -i))
            found.append({"kind": "edit_budget", "line": worst, "pos": None, "severity": 1.0,
                          "ops": ["revert_line"],
                          "text": f"改动比例 {d['edit_ratio']:.0%} 超过预算 {self.max_edit_ratio:.0%}"})
        if not ev.scores or "line_log2p" not in d:
            return found[:limit]
        c = self.calib
        # 典型度：逐句（同类发现只保留最严重的 3 条，免得淹没其他反馈）
        typ_found: List[Dict] = []
        for li, lp in enumerate(d["line_log2p"]):
            if lp > c["mean"] + 2.0 * c["sd"]:
                sev = min(1.0, (lp - (c["mean"] + 2.0 * c["sd"])) / 2.0) * 0.7
                typ_found.append({"kind": "too_predictable", "line": li, "pos": "min", "severity": sev,
                                  "ops": ["char_polish", "regen_line"],
                                  "text": f"第{li + 1}句过于熟套（字均 {lp:.1f} bit，真诗约 {c['mean']:.1f}），宜换更有新意的字"})
            elif lp < c["min_mean"] - c["min_sd"]:
                sev = min(1.0, ((c["min_mean"] - c["min_sd"]) - lp) / 2.0) * 0.8
                typ_found.append({"kind": "too_surprising", "line": li, "pos": "max", "severity": sev,
                                  "ops": ["char_polish", "regen_line"],
                                  "text": f"第{li + 1}句语言生硬（字均 {lp:.1f} bit），宜理顺搭配"})
        found += sorted(typ_found, key=lambda x: (-x["severity"], x["line"]))[:3]
        # 套语
        seen_lines: Set[int] = set()
        for f in d["formulaic"]:
            if f["line"] in seen_lines:
                continue
            seen_lines.add(f["line"])
            found.append({"kind": "cliche", "line": f["line"], "pos": f["pos"], "gram": f["gram"],
                          "severity": 0.6, "ops": ["cliche_break", "char_polish"],
                          "text": f"第{f['line'] + 1}句含套语「{f['gram']}」（语料中出现 {f['count']} 次）"})
        # 主题
        lt = d.get("line_theme") or []
        if lt and ev.scores.get("theme", 1.0) < 0.85:
            li = min(range(len(lt)), key=lambda i: (lt[i], i))
            hint = self.theme_hint(lines)
            found.append({"kind": "theme_gap", "line": li, "pos": None,
                          "severity": 0.5 * (1.0 - ev.scores["theme"]) + 0.2,
                          "ops": ["regen_line"],
                          "text": f"第{li + 1}句离题最远（主题相似 {lt[li]:.2f}）"
                                  + (f"，可考虑引入：{'、'.join(hint)}" if hint else "")})
        # 对仗（律诗中二联）
        if prog["n_lines"] == 8:
            for cp in d["couplets"]:
                if cp["couplet"] in (2, 3) and cp["score"] < 0.6:
                    found.append({"kind": "weak_parallel", "line": 2 * cp["couplet"] - 1, "pos": None,
                                  "couplet": cp["couplet"], "severity": 0.9 - cp["score"],
                                  "ops": ["parallel_polish", "regen_line"],
                                  "text": f"第{cp['couplet']}联对仗偏弱（{cp['score']}，{cp['verdict']}），律诗中二联宜对仗"})
                if cp.get("hezhang_risk"):
                    found.append({"kind": "hezhang", "line": 2 * cp["couplet"] - 1, "pos": None,
                                  "severity": 0.7, "ops": ["regen_line"],
                                  "text": f"第{cp['couplet']}联有合掌风险（上下句意思重复）"})
        if d.get("guard_shortfall"):
            found.append({"kind": "guard", "line": None, "pos": None, "severity": 0.9, "ops": [],
                          "text": f"System1 诗性 {ev.scores['poeticity']:.2f} 低于护栏下限 {self.guard_floor:.2f}，"
                                  "改动不可牺牲整体诗性"})
        # System2 违例 / System1 负贡献（只作大模型文本反馈）
        for g in d.get("soft_violations", [])[:2]:
            found.append({"kind": "soft_rule", "line": None, "pos": None,
                          "severity": min(0.5, g["weight"] * g["distance"]), "ops": [],
                          "text": f"规则「{g['text']}」未满足（{g['grounding']}）"})
        neg = [f for f in d.get("energy_factors", []) if f["contribution"] < -0.15][:2]
        for f in neg:
            found.append({"kind": "energy_factor", "line": None, "pos": None,
                          "severity": min(0.4, -f["contribution"] / 3), "ops": [],
                          "text": f"诗性判别的负面因素：{f['desc']}"})
        found.sort(key=lambda x: (-x["severity"], x["line"] if isinstance(x["line"], int) else 99, x["kind"]))
        return found[:limit]

    def theme_hint(self, lines: Sequence[str], k: int = 5) -> List[str]:
        if not self.theme_vec:
            return []
        used = set("".join(lines))
        cands = self.m.sem.neighbors_of_vector(self.theme_vec, k=60)
        return [c for c, _ in cands if c not in used and self.m.lm.vocab.get(c, 0) >= 30][:k]


def coherence(models, lines: Sequence[str]) -> float:
    vecs = [models.sem.text_vector(s) for s in lines if s]
    pairs = [(i, j) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    return sum(cosine(vecs[i], vecs[j]) for i, j in pairs) / len(pairs) if pairs else 0.0


def feedback_text(obj: Objective, ev: Evaluation, findings: List[Dict]) -> str:
    sc = "；".join(f"{COMPONENT_CN.get(k, k)} {v:.2f}" for k, v in ev.scores.items())
    head = f"综合 {ev.fitness:.3f}（{sc}）" + ("" if ev.feasible else f"；⚠ 硬约束违例 {ev.violations} 处")
    return head + "\n" + "\n".join(f"- {f['text']}" for f in findings)


# ══════════════════════════════════════════════════════════════════
# 2. 本地修订器（离线神经槽）：一组受符号约束的修改算子
# ══════════════════════════════════════════════════════════════════

class LocalReviser:
    name = "local:reviser"

    def __init__(self, harness, program: Dict, rhyme_bu: str, theme: str, keywords: Sequence[str]):
        self.h = harness
        self.dec = harness.decoder
        self.m = harness.models
        self.program = program
        self.bu = rhyme_bu
        self.kw_chars = {c for k in keywords for c in clean_line(k)}
        self.tscores = self.dec.theme_scores(theme, list(keywords)) if (theme or keywords) else {}
        self.orig = originality_index(harness.engine.poems)
        self.dec._orig = self.orig

    def _ok5(self, line: str) -> bool:
        return not any(line[k:k + 5] in self.orig for k in range(len(line) - 4))

    def _used_feet(self, lines: Sequence[str], skip: int) -> Set[str]:
        return {lines[k][-1] for k, sp in enumerate(self.program["lines"])
                if sp["rhyme"] and k != skip and k < len(lines) and lines[k]}

    def _ctx(self, lines: Sequence[str], skip: int) -> Dict[str, float]:
        ctx = dict(self.tscores)
        others = "".join(s for k, s in enumerate(lines) if k != skip)
        if others:
            for c, s in self.m.sem.neighbors_of_vector(self.m.sem.text_vector(others), k=600):
                ctx[c] = 0.65 * ctx.get(c, 0.0) + 0.35 * s
        return ctx

    def _licensed(self, t: str, j: int) -> bool:
        """搭配许可：换字后与左右邻字组成的二字串须在训练语料中出现过。
        只约束本地单字编辑（保守），不进评审——预留集真诗约 30% 的二字串在训练语料中未见，
        把它当惩罚项会系统性压制新创搭配。"""
        c2 = self.m.lm.c2
        if j > 0 and c2.get(t[j - 1:j + 1], 0) < 1:
            return False
        if j < len(t) - 1 and c2.get(t[j:j + 2], 0) < 1:
            return False
        return True

    def _tone_ok(self, c: str, li: int, j: int) -> bool:
        spec = self.program["lines"][li]
        if j in spec["strict"]:
            return tone_class(c) in (spec["template"][j], "两读")
        return True

    # ── 算子 ──
    def regen_line(self, lines: List[str], li: int, banned: Optional[Set[str]] = None,
                   n: int = 2) -> List[Tuple[List[str], str]]:
        spec = self.program["lines"][li]
        char_n = self.program["char_n"]
        rhyme_set = self.dec.rhyme_chars(self.bu) if spec["rhyme"] else None
        others = set("".join(s for k, s in enumerate(lines) if k != li))
        cands = self.dec.decode_line(spec, char_n, rhyme_set, self._ctx(lines, li), others,
                                     self._used_feet(lines, li), self.kw_chars - others, set(),
                                     beam=8, top=n + 2, banned=banned)
        out = []
        for _, ln in cands:
            if ln != lines[li]:
                new = list(lines)
                new[li] = ln
                out.append((new, f"第{li + 1}句 {lines[li]}→{ln}"))
            if len(out) >= n:
                break
        return out

    def char_polish(self, lines: List[str], li: int, j: Optional[int] = None, mode: str = "max",
                    n: int = 2) -> List[Tuple[List[str], str]]:
        s = lines[li]
        lm, sem = self.m.lm, self.m.sem
        spec = self.program["lines"][li]
        _, su = lm.logprob_line(s)
        last = len(s) - 1
        positions = [i for i in range(len(s)) if not (i == last and spec["rhyme"])]
        if not positions:
            return []
        if j is None or j not in positions:
            j = (max if mode == "max" else min)(positions, key=lambda i: (su[i], -i))
        prev = s[j - 1] if j >= 1 else lm.BOS
        pool = list(dict.fromkeys(lm.succ.get(prev, [])[:160] + [c for c, _ in sem.neighbors(s[j], 30)]))
        cal = typicality_calibration(self.m, self.h.engine.poems)
        floor = cal["min_mean"] - cal["min_sd"]
        scored = []
        for c in pool:
            if c == s[j] or c in s or not self._tone_ok(c, li, j):
                continue
            t = s[:j] + c + s[j + 1:]
            if not self._ok5(t) or not self._licensed(t, j):
                continue
            lp = -sum(lm.logprob_line(t)[1]) / len(t)
            if lp < floor:
                continue
            th = self.tscores.get(c, 0.0)
            if mode == "max":       # 理顺：取上下文最顺且切题者
                sc = lp + 2.0 * th
            else:                   # 去熟套：取与原字语义相近、切题、但不更熟套者
                if lp > -sum(su) / len(su):
                    continue
                sc = 3.0 * sem.similarity(c, s[j]) + 2.0 * th + 0.2 * lp
            scored.append((sc, c, t))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for _, c, t in scored[:n]:
            new = list(lines)
            new[li] = t
            out.append((new, f"第{li + 1}句第{j + 1}字 {s[j]}→{c}"))
        return out

    def rhyme_swap(self, lines: List[str], li: int, n: int = 2) -> List[Tuple[List[str], str]]:
        if not self.program["lines"][li]["rhyme"]:
            return []
        s = lines[li]
        used = self._used_feet(lines, li)
        lm = self.m.lm
        scored = []
        for c in self.dec.rhyme_chars(self.bu):
            if c in used or c == s[-1] or c in s[:-1]:
                continue
            t = s[:-1] + c
            if not self._ok5(t) or not self._licensed(t, len(t) - 1):
                continue
            sc = lm.logprob_line(t)[0] + 2.0 * self.tscores.get(c, 0.0) \
                - 2.0 * self.dec._rhyme_risk.get(c, 0.0)
            scored.append((sc, c, t))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for _, c, t in scored[:n]:
            new = list(lines)
            new[li] = t
            out.append((new, f"第{li + 1}句韵脚 {s[-1]}→{c}"))
        return out

    def parallel_polish(self, lines: List[str], couplet: int, n: int = 2) -> List[Tuple[List[str], str]]:
        from .linguistic import COARSE
        ia, ib = 2 * couplet - 2, 2 * couplet - 1
        if ib >= len(lines):
            return []
        a, b = lines[ia], lines[ib]
        ling = self.h.fx.ling
        lm, sem = self.m.lm, self.m.sem
        spec = self.program["lines"][ib]
        last = len(b) - 1
        options = []
        for j in range(len(b)):
            if j == last and spec["rhyme"]:
                continue
            ca = ling.category(a[j])[0]
            cb = ling.category(b[j])[0]
            if not ca or ca == cb:
                continue
            prev = b[j - 1] if j >= 1 else lm.BOS
            pool = list(dict.fromkeys([c for c, _ in sem.neighbors(a[j], 40)] + lm.succ.get(prev, [])[:120]))
            best = None
            for c in pool:
                if c == b[j] or c in b or c in a or not self._tone_ok(c, ib, j):
                    continue
                cc = ling.category(c)[0]
                if not cc or (cc != ca and COARSE.get(cc) != COARSE.get(ca)):
                    continue
                t = b[:j] + c + b[j + 1:]
                if not self._ok5(t) or not self._licensed(t, j):
                    continue
                sc = lm.logprob_line(t)[0] + (1.0 if cc == ca else 0.4) + self.tscores.get(c, 0.0)
                if best is None or (sc, c) > (best[0], best[1]):
                    best = (sc, c, t, j)
            if best:
                options.append(best)
        options.sort(key=lambda x: (-x[0], x[3]))
        out = []
        for sc, c, t, j in options[:n]:
            new = list(lines)
            new[ib] = t
            out.append((new, f"第{couplet}联对句第{j + 1}字 {b[j]}→{c}（对位{ling.category(a[j])[0]}）"))
        return out

    def cliche_break(self, lines: List[str], li: int, gram: str, n: int = 2) -> List[Tuple[List[str], str]]:
        return [(new, desc + f"（破套语「{gram}」）")
                for new, desc in self.regen_line(lines, li, banned={gram}, n=n)]

    def crossover(self, a: List[str], b: List[str]) -> List[Tuple[List[str], str]]:
        """联级交叉：同一约束程序下各联可互换（韵部、起式相同），由验证器把关重韵。"""
        n = len(a)
        if n != len(b) or a == b:
            return []
        out = []
        half = n // 2
        for child, desc in ((a[:half] + b[half:], "前半取 A、后半取 B"),
                            (b[:half] + a[half:], "前半取 B、后半取 A")):
            if child not in (a, b):
                out.append((list(child), desc))
        return out

    def revert_line(self, lines: List[str], li: int, reference: Sequence[str]) -> List[Tuple[List[str], str]]:
        if li >= len(reference) or lines[li] == reference[li]:
            return []
        new = list(lines)
        new[li] = reference[li]
        return [(new, f"第{li + 1}句回退为原句")]


# ══════════════════════════════════════════════════════════════════
# 3. 大模型修订器：OPRO 式元提示（历史轨迹）+ 文本梯度（结构化评审）
# ══════════════════════════════════════════════════════════════════

def optimization_prompt(program: Dict, theme: str, keywords: Sequence[str], rhyme_chars: Sequence[str],
                        trajectory: Sequence[Evaluation], feedback: str, n: int = 3,
                        reference: Optional[Sequence[str]] = None, max_edit_ratio: float = 0.35) -> str:
    spec = "\n".join(f"第{ln['index']}句：{ln['marks']}" for ln in program["lines"])
    hist = []
    for ev in trajectory:  # 已按分升序（OPRO：让模型看见「什么样的改动让分数上升」）
        sc = " ".join(f"{COMPONENT_CN.get(k, k)}{v:.2f}" for k, v in ev.scores.items())
        hist.append(f"评分 {ev.fitness:.3f}{'' if ev.feasible else '（不合律）'}｜{sc}\n  " + "／".join(ev.lines))
    ref = ""
    if reference:
        ref = (f"【原稿（润色任务：保留作者原意，改动不超过 {max_edit_ratio:.0%} 的字）】\n"
               + "／".join(reference) + "\n")
    return (
        f"你在迭代修改一首{program['genre']}（今人拟作，不得伪托古人）。主题：{theme or '不限'}。"
        f"{('意象：' + '、'.join(keywords) + '。') if keywords else ''}\n"
        f"【格律谱】（○平 ●仄 ◎可平可仄 ◉韵脚；{program['qishi']}）\n{spec}\n"
        f"【韵部】平水韵「{program['rhyme_bu']}」部平声，可选：{'、'.join(rhyme_chars[:30])}\n"
        + ref +
        "【评分说明】满分 1：诗性（真诗判别）、规则满足、主题贴合、典型度（既不熟套也不生硬）、新颖度"
        + ("、忠实原稿" if reference else "") + "；硬约束（严格位平仄、同部不重韵、任何连续五字不同古人诗句）"
        "不满足则判不合格。\n"
        "【历史方案（按评分升序）】\n" + "\n".join(hist) + "\n"
        "【当前最优方案的评审意见（文本梯度，请逐条针对性修改）】\n" + feedback + "\n"
        f"【要求】以最优方案为基础，给出 {n} 个互不相同的改进版本，每版至多改两句；"
        "保持硬约束；不要照抄历史方案。\n"
        '只输出 JSON：{"candidates": [{"lines": ["第1句", "第2句", ...], "rationale": "改了什么、为什么"}]}'
    )


def parse_llm_revisions(text: str, n_lines: int, char_n: int) -> List[Tuple[List[str], str]]:
    out: List[Tuple[List[str], str]] = []
    try:
        m = re.search(r"\{.*\}", text or "", re.S)
        data = json.loads(m.group(0)) if m else {}
        for cand in data.get("candidates", []):
            if isinstance(cand, dict):
                lines, why = cand.get("lines") or [], str(cand.get("rationale", ""))[:200]
            else:
                lines, why = cand, ""
            ls = [clean_line(x) for x in lines if isinstance(x, str) and clean_line(x)]
            if ls:
                out.append((ls[:n_lines], why))
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    if not out:
        from .decoder import parse_llm_candidates
        out = [(ls, "") for ls in parse_llm_candidates(text, n_lines, char_n)]
    return out


class LLMReviser:
    is_llm = True

    def __init__(self, client, max_calls: int):
        self.client = client
        self.name = f"llm:{getattr(client, 'backend', 'llm')}"
        self.max_calls = max_calls
        self.calls = 0
        self.proposed = 0
        self.feasible_after_repair = 0
        self.improved = 0
        self.errors = 0

    @property
    def budget_left(self) -> int:
        return max(0, self.max_calls - self.calls)

    def propose(self, prompt: str, n_lines: int, char_n: int) -> List[Tuple[List[str], str]]:
        if self.budget_left <= 0:
            return []
        self.calls += 1
        try:
            res = self.client.chat([{"role": "user", "content": prompt}], json_mode=True,
                                   task="nesy_optimize")
        except Exception:
            self.errors += 1
            return []
        props = parse_llm_revisions(getattr(res, "content", "") or "", n_lines, char_n)
        self.proposed += len(props)
        return props

    def propose_initial(self, program: Dict, theme: str, keywords: Sequence[str],
                        rhyme_chars: Sequence[str]) -> List[Tuple[List[str], str]]:
        """初始种群的大模型初稿（与单次创作同一提示），同样计入调用预算与信任统计。"""
        from .decoder import parse_llm_candidates, program_prompt
        if self.budget_left <= 0:
            return []
        self.calls += 1
        try:
            res = self.client.chat([{"role": "user", "content": program_prompt(program, theme, keywords,
                                                                               rhyme_chars)}],
                                   json_mode=True, task="nesy_compose")
        except Exception:
            self.errors += 1
            return []
        props = [(ls, "大模型初稿") for ls in parse_llm_candidates(getattr(res, "content", "") or "",
                                                                 program["n_lines"], program["char_n"])]
        self.proposed += len(props)
        return props

    @property
    def trust(self) -> Optional[float]:
        return (self.feasible_after_repair / self.proposed) if self.proposed else None

    def stats(self) -> Dict:
        return {"name": self.name, "calls": self.calls, "max_calls": self.max_calls,
                "proposed": self.proposed, "feasible_after_repair": self.feasible_after_repair,
                "improved_best": self.improved, "errors": self.errors,
                "trust": None if self.trust is None else round(self.trust, 3)}


# ══════════════════════════════════════════════════════════════════
# 4. 自适应算子选择（UCB 多臂老虎机，确定性）
# ══════════════════════════════════════════════════════════════════

class OperatorBandit:
    def __init__(self, ops: Sequence[str], c: float = 0.3, prior: float = 0.02):
        self.ops = list(ops)
        self.c, self.prior = c, prior
        self.n = {o: 0 for o in ops}
        self.gain = {o: 0.0 for o in ops}
        self.wins = {o: 0 for o in ops}

    def mean(self, op: str) -> float:
        return (self.gain[op] + self.prior) / (self.n[op] + 1)

    def ucb(self, op: str) -> float:
        total = sum(self.n.values()) + 1
        return self.mean(op) + self.c * math.sqrt(math.log(total + 1) / (self.n[op] + 1)) / 10

    def update(self, op: str, gain: float) -> None:
        if op not in self.n:
            return
        self.n[op] += 1
        self.gain[op] += max(0.0, gain)
        self.wins[op] += 1 if gain > 1e-6 else 0

    def stats(self) -> Dict:
        return {o: {"tried": self.n[o], "improved": self.wins[o],
                    "mean_gain": round(self.gain[o] / self.n[o], 5) if self.n[o] else 0.0,
                    "ucb": round(self.ucb(o), 5)} for o in self.ops}


# ══════════════════════════════════════════════════════════════════
# 5. 迭代优化器
# ══════════════════════════════════════════════════════════════════

@dataclass
class OptimizerConfig:
    max_rounds: int = 6
    population: int = 6
    parents: int = 3
    offspring_per_parent: int = 3
    patience: int = 2
    target_fitness: Optional[float] = None
    time_budget_s: float = 90.0
    max_llm_calls: Optional[int] = None      # None → harness.config.max_llm_calls
    llm_candidates: int = 3
    llm_policy: str = "every_round"          # every_round | on_stagnation
    min_llm_trust: float = 0.25              # 修复后可行率低于此值（≥2 次调用后）→ 降级本地
    adaptive: bool = True                    # False：算子等权（消融）
    feedback_guided: bool = True             # False：随机目标（消融）
    max_edit_ratio: float = 0.35             # 润色模式改动预算
    diversity_threshold: float = 0.8
    guard_poeticity: Optional[float] = 0.05  # 护栏：诗性不得低于初始最优 − 此值（None 关闭）
    weights: Optional[Dict[str, float]] = None
    seed: int = 2026
    use_llm: Optional[bool] = None


def make_config(rounds: Optional[int] = None, use_llm: Optional[bool] = None, guided: bool = True,
                adaptive: bool = True, max_edit_ratio: Optional[float] = None,
                llm_policy: str = "", max_llm_calls: Optional[int] = None) -> OptimizerConfig:
    """工具/HTTP/CLI 入口的参数收口：越界值夹到安全范围（防止外部调用拖垮服务）。"""
    cfg = OptimizerConfig(adaptive=bool(adaptive), feedback_guided=bool(guided), use_llm=use_llm)
    if rounds is not None:
        cfg.max_rounds = max(1, min(12, int(rounds)))
    if max_edit_ratio is not None:
        cfg.max_edit_ratio = max(0.05, min(0.6, float(max_edit_ratio)))
    if llm_policy in ("every_round", "on_stagnation"):
        cfg.llm_policy = llm_policy
    if max_llm_calls is not None:
        cfg.max_llm_calls = max(0, min(12, int(max_llm_calls)))
    return cfg


@dataclass
class Individual:
    uid: int
    lines: List[str]
    origin: str
    op: str
    change: str
    parents: Tuple[int, ...]
    born: int
    ev: Optional[Evaluation] = None


class IterativeOptimizer:
    def __init__(self, harness, objective: Objective, reviser: LocalReviser, config: OptimizerConfig,
                 llm: Optional[LLMReviser] = None, theme: str = "", keywords: Sequence[str] = (),
                 on_round: Optional[Callable[[Dict], None]] = None):
        self.h = harness
        self.obj = objective
        self.rev = reviser
        self.cfg = config
        self.llm = llm
        self.theme, self.keywords = theme, list(keywords)
        self.on_round = on_round
        self.rng = random.Random(config.seed)
        self.bandit = OperatorBandit(OPERATORS)
        self._uid = 0
        self.archive: Dict[int, Individual] = {}
        self.seen: Set[str] = set()
        self.trajectory: List[Dict] = []
        self.escalated = False
        self.llm_disabled_reason = ""

    # ── 个体管理 ──
    def _new(self, lines, origin, op, change, parents, born) -> Optional[Individual]:
        lines = [clean_line(x) for x in lines]
        key = "/".join(lines)
        if key in self.seen:
            return None
        self.seen.add(key)
        self._uid += 1
        ind = Individual(self._uid, lines, origin, op, change, tuple(parents), born)
        self.archive[ind.uid] = ind
        return ind

    def _evaluate(self, ind: Individual, rnd: int) -> List[Individual]:
        """守门：评审；不可行（但合式）者交符号诊断 + 统计最小编辑修复，
        修复版作为独立子代（op=repair）入档——谱系里看得见「谁提议、谁修复」。"""
        ind.ev = self.obj.evaluate(ind.lines)
        out = [ind]
        ev = ind.ev
        if not ev.feasible and ev.verdicts and ev.verdicts[0].passed:
            lines, reps = list(ind.lines), []
            for _ in range(self.h.config.max_repair_rounds):
                cur = self.obj.evaluate(lines)
                if cur.feasible:
                    break
                lines, rep = self.h._repair(lines, self.obj.program, cur.verdicts, self.obj.program["rhyme_bu"])
                if not rep:
                    break
                reps += rep
            if reps:
                fixed = self._new(lines, "symbolic:repair", "repair", "符号修复：" + "、".join(
                    f"第{r['line']}句 {r['before']}→{r['after']}" for r in reps[:3]), (ind.uid,), rnd)
                if fixed is not None:
                    fixed.ev = self.obj.evaluate(fixed.lines)
                    out.append(fixed)
        return out

    @staticmethod
    def _best_of(group: List[Individual]) -> Evaluation:
        return min((i.ev for i in group), key=lambda e: e.key())

    # ── 选择 ──
    @staticmethod
    def _similarity(a: Sequence[str], b: Sequence[str]) -> float:
        tot = sum(len(s) for s in a) or 1
        return sum(1 for x, y in zip("".join(a), "".join(b)) if x == y) / tot

    def _select(self, pool: List[Individual]) -> List[Individual]:
        pool = sorted(pool, key=lambda i: i.ev.key())
        chosen: List[Individual] = []
        held: List[Individual] = []
        for ind in pool:
            if any(self._similarity(ind.lines, c.lines) >= self.cfg.diversity_threshold for c in chosen):
                held.append(ind)
                continue
            chosen.append(ind)
            if len(chosen) >= self.cfg.population:
                break
        for ind in held:
            if len(chosen) >= self.cfg.population:
                break
            chosen.append(ind)
        return sorted(chosen, key=lambda i: i.ev.key())

    # ── 提议（本地）──
    def _applications(self, parent: Individual) -> List[Tuple[str, Dict]]:
        findings = self.obj.diagnose(parent.ev)
        apps: List[Tuple[float, str, Dict]] = []
        n_lines = len(parent.lines)
        if self.cfg.feedback_guided:
            for f in findings:
                for op in f["ops"]:
                    if op not in OPERATORS:
                        continue
                    w = self.bandit.ucb(op) if self.cfg.adaptive else 0.05
                    apps.append((f["severity"] * (0.5 + 10 * w), op, f))
            # 无诊断时的探索：重写当前最弱句
            if not apps and parent.ev.detail.get("line_log2p"):
                lp = parent.ev.detail["line_log2p"]
                li = min(range(len(lp)), key=lambda i: (lp[i], i))
                apps.append((0.1, "char_polish", {"kind": "explore", "line": li, "pos": "max"}))
                apps.append((0.05, "regen_line", {"kind": "explore", "line": li, "pos": None}))
        else:  # 消融：同一算子集合，随机目标
            ops = ["regen_line", "char_polish", "rhyme_swap"] + (["parallel_polish"] if n_lines == 8 else [])
            for _ in range(self.cfg.offspring_per_parent * 2):
                op = self.rng.choice(ops)
                li = self.rng.randrange(n_lines)
                f = {"kind": "random", "line": li, "pos": self.rng.choice(["max", "min"]),
                     "couplet": self.rng.choice([2, 3])}
                apps.append((self.rng.random(), op, f))
        apps.sort(key=lambda x: (-x[0], x[1], str(x[2].get("line"))))
        out, used = [], set()
        for _, op, f in apps:
            sig = (op, f.get("line"), f.get("couplet"))
            if sig in used:
                continue
            used.add(sig)
            out.append((op, f))
            if len(out) >= self.cfg.offspring_per_parent:
                break
        return out

    def _apply(self, op: str, f: Dict, parent: Individual) -> List[Tuple[List[str], str]]:
        r, ls = self.rev, list(parent.lines)
        li = f.get("line")
        try:
            if op == "regen_line" and isinstance(li, int):
                return r.regen_line(ls, li)
            if op == "char_polish" and isinstance(li, int):
                pos = f.get("pos")
                if isinstance(pos, int):
                    return r.char_polish(ls, li, j=pos, mode="max")
                return r.char_polish(ls, li, mode="min" if pos == "min" else "max")
            if op == "rhyme_swap" and isinstance(li, int):
                return r.rhyme_swap(ls, li)
            if op == "parallel_polish":
                cp = f.get("couplet") or (li // 2 + 1 if isinstance(li, int) else 2)
                return r.parallel_polish(ls, cp)
            if op == "cliche_break" and isinstance(li, int):
                return r.cliche_break(ls, li, f.get("gram", ""))
            if op == "revert_line" and isinstance(li, int) and self.obj.reference:
                return r.revert_line(ls, li, self.obj.reference)
        except (IndexError, KeyError, ValueError):
            return []
        return []

    # ── 提议（大模型）──
    def _llm_round(self, population: List[Individual], rnd: int) -> List[Individual]:
        if not self.llm or self.llm.budget_left <= 0 or self.llm_disabled_reason:
            return []
        if self.cfg.llm_policy == "on_stagnation" and not self.escalated:
            return []
        best = population[0]
        traj = sorted({i.ev.key(): i for i in population}.values(), key=lambda i: i.ev.key(), reverse=True)
        findings = self.obj.diagnose(best.ev)
        prompt = optimization_prompt(self.obj.program, self.theme, self.keywords,
                                     self.rev.dec.rhyme_chars(self.rev.bu), [i.ev for i in traj[-6:]],
                                     feedback_text(self.obj, best.ev, findings), n=self.cfg.llm_candidates,
                                     reference=self.obj.reference, max_edit_ratio=self.cfg.max_edit_ratio)
        out = []
        for lines, why in self.llm.propose(prompt, self.obj.program["n_lines"], self.obj.program["char_n"]):
            ind = self._new(lines, self.llm.name, "llm_revise", why or "大模型修订", (best.uid,), rnd)
            if ind:
                out.append(ind)
        return out

    # ── 主循环 ──
    def run(self, init: Sequence[Tuple[List[str], str]]) -> Dict:
        t0 = time.time()
        pop: List[Individual] = []
        for lines, origin in init:
            ind = self._new(lines, origin, "init", "", (), 0)
            if ind:
                group = self._evaluate(ind, 0)
                pop += group
                if self.llm and origin == self.llm.name and self._best_of(group).feasible:
                    self.llm.feasible_after_repair += 1
        if not pop:
            return {"error": "no_initial_candidates"}
        pop = self._select(pop)
        if self.cfg.guard_poeticity is not None and pop[0].ev.scores.get("poeticity") is not None:
            self.obj.set_guard(pop[0].ev.scores["poeticity"] - self.cfg.guard_poeticity)
            for ind in self.archive.values():
                ind.ev = self.obj.evaluate(ind.lines)
            pop = self._select(pop)
        initial_best = pop[0]
        self._log_round(0, pop, [], t0)
        best = initial_best
        stale = 0
        stop = "max_rounds"
        for rnd in range(1, self.cfg.max_rounds + 1):
            if time.time() - t0 > self.cfg.time_budget_s:
                stop = "time_budget"
                break
            parents = pop[:self.cfg.parents]
            children: List[Individual] = []
            for p in parents:
                for op, f in self._applications(p):
                    for lines, desc in self._apply(op, f, p):
                        ind = self._new(lines, self.rev.name, op, desc, (p.uid,), rnd)
                        if ind:
                            children.append(ind)
            feas = [p for p in parents if p.ev.feasible]
            if len(feas) >= 2:
                for lines, desc in self.rev.crossover(feas[0].lines, feas[1].lines):
                    ind = self._new(lines, self.rev.name, "crossover", desc, (feas[0].uid, feas[1].uid), rnd)
                    if ind:
                        children.append(ind)
            llm_children = self._llm_round(pop, rnd)
            children += llm_children
            evaluated: List[Individual] = []
            llm_best: List[Evaluation] = []
            for ch in children:
                group = self._evaluate(ch, rnd)
                evaluated += group
                eff = self._best_of(group)            # 修复后的有效结果
                par = self.archive[ch.parents[0]] if ch.parents else None
                if ch.op in OPERATORS and par is not None and par.ev is not None:
                    self.bandit.update(ch.op, (eff.fitness - par.ev.fitness) if eff.feasible else -1.0)
                if ch.op == "llm_revise":
                    llm_best.append(eff)
            children = evaluated
            if self.llm and llm_best:
                self.llm.feasible_after_repair += sum(1 for e in llm_best if e.feasible)
                if any(e.key() < best.ev.key() for e in llm_best):
                    self.llm.improved += 1
                if self.llm.calls >= 2 and (self.llm.trust or 0.0) < self.cfg.min_llm_trust:
                    self.llm_disabled_reason = (f"信任降级：大模型候选修复后可行率 {self.llm.trust:.0%}"
                                                f" < {self.cfg.min_llm_trust:.0%}，后续轮次只用本地修订器")
            pop = self._select(pop + children)
            new_best = pop[0]
            improved = new_best.ev.key() < best.ev.key() and \
                (new_best.ev.feasible != best.ev.feasible or new_best.ev.fitness > best.ev.fitness + 1e-4
                 or new_best.ev.violations < best.ev.violations)
            if improved:
                best, stale = new_best, 0
            else:
                stale += 1
            self._log_round(rnd, pop, children, t0)
            if self.cfg.target_fitness is not None and best.ev.feasible and best.ev.fitness >= self.cfg.target_fitness:
                stop = "target_reached"
                break
            if stale >= self.cfg.patience:
                if (self.llm and self.cfg.llm_policy == "on_stagnation" and not self.escalated
                        and self.llm.budget_left > 0 and not self.llm_disabled_reason):
                    self.escalated = True       # 元认知升级：本地停滞 → 请大模型
                    stale = 0
                    self.trajectory[-1]["event"] = "停滞，升级大模型修订"
                    continue
                stop = "patience"
                break
        return self._report(initial_best, best, pop, stop, t0)

    def _log_round(self, rnd: int, pop: List[Individual], children: List[Individual], t0: float) -> None:
        fe = [i for i in pop if i.ev.feasible]
        row = {"round": rnd, "best_fitness": round(pop[0].ev.fitness, 4),
               "best_feasible": pop[0].ev.feasible,
               "mean_fitness": round(sum(i.ev.fitness for i in pop) / len(pop), 4),
               "feasible_rate": round(len(fe) / len(pop), 3),
               "n_children": len(children),
               "children_feasible": sum(1 for c in children if c.ev and c.ev.feasible),
               "ops": sorted({c.op for c in children}),
               "llm_calls": self.llm.calls if self.llm else 0,
               "n_evals": self.obj.n_evals, "t_ms": int((time.time() - t0) * 1000),
               "best": "／".join(pop[0].lines)}
        self.trajectory.append(row)
        if self.on_round:
            try:
                self.on_round(row)
            except Exception:
                pass

    def lineage(self, ind: Individual) -> List[Dict]:
        chain = []
        cur: Optional[Individual] = ind
        while cur is not None:
            chain.append({"uid": cur.uid, "round": cur.born, "op": cur.op,
                          "op_cn": OPERATOR_CN.get(cur.op, cur.op), "origin": cur.origin,
                          "change": cur.change, "fitness": round(cur.ev.fitness, 4) if cur.ev else None,
                          "feasible": cur.ev.feasible if cur.ev else None, "lines": cur.lines})
            cur = self.archive.get(cur.parents[0]) if cur.parents else None
        return list(reversed(chain))

    def _report(self, initial: Individual, best: Individual, pop: List[Individual], stop: str,
                t0: float) -> Dict:
        # 基线：创作模式 = 初始种群最优（即「单次生成 + 重排」）；润色模式 = 原稿本身
        ib = self.obj.evaluate(self.obj.reference) if self.obj.reference else initial.ev
        bb = best.ev
        for ev in (ib, bb):
            if not ev.judges:
                ev.judges = self.obj.judges(ev.lines)
        diff = []
        for i, (a, b) in enumerate(zip(ib.lines, bb.lines)):
            if a != b:
                diff.append({"line": i + 1, "before": a, "after": b,
                             "positions": [j + 1 for j, (x, y) in enumerate(zip(a, b)) if x != y]})
        return {
            "initial": ib.to_dict(), "best": bb.to_dict(),
            "improvement": {"fitness": round(bb.fitness - ib.fitness, 4),
                            "feasible": [ib.feasible, bb.feasible],
                            "components": {k: round(bb.scores.get(k, 0.0) - ib.scores.get(k, 0.0), 4)
                                           for k in bb.scores}},
            "diff": diff, "lineage": self.lineage(best),
            "final_population": [i.ev.to_dict() for i in pop[:4]],
            "remaining_findings": [f["text"] for f in self.obj.diagnose(bb)][:6],
            "trajectory": self.trajectory, "stop_reason": stop,
            "operator_stats": self.bandit.stats(),
            "llm": self.llm.stats() if self.llm else None,
            "llm_downgrade": self.llm_disabled_reason or None,
            "escalated": self.escalated,
            "n_evaluations": self.obj.n_evals, "elapsed_sec": round(time.time() - t0, 2),
            "config": {k: v for k, v in self.cfg.__dict__.items() if k != "weights"},
            "weights": self.obj.weights, "typicality_calibration": self.obj.calib,
            "guard_floor": None if self.obj.guard_floor is None else round(self.obj.guard_floor, 4),
        }
