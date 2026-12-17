"""验证器栈（Verifier stack）：harness 的「后置钩子」，统一 Verdict 接口。

神经侧（大模型或统计解码器）提出的任何候选都必须过这一层才能进入输出——
这是「神经提议、符号裁决」（propose-verify）耦合的执行点。每个验证器返回：
  passed / severity（hard 硬约束、soft 软约束）/ 逐位诊断 / 可执行修复位点，
修复位点直接喂给 decoder.repair（符号诊断 → 统计修复）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from ..textutil import contains_verbatim
from .distributional import clean_line
from .phonetic import tone_class

GENRES = {"五绝": (5, 4), "七绝": (7, 4), "五律": (5, 8), "七律": (7, 8)}


@dataclass
class Verdict:
    name: str
    passed: bool
    severity: str = "hard"
    summary: str = ""
    issues: List[Dict] = field(default_factory=list)
    repair_sites: List[Dict] = field(default_factory=list)   # [{line, pos, need}]

    def to_dict(self) -> Dict:
        return {"name": self.name, "passed": self.passed, "severity": self.severity,
                "summary": self.summary, "issues": self.issues[:12],
                "repair_sites": self.repair_sites[:12]}


# ── 约束程序（符号侧编译产物，同时服务解码器/大模型提示/验证器）────────

def strict_positions(char_n: int) -> List[int]:
    return [1, 3] + ([5] if char_n == 7 else []) + [char_n - 1]


def compile_program(genre: str, qishi: str, rhyme_bu: str) -> Dict:
    """体裁+起式+韵部 → 逐句逐位约束（○平 ●仄 ◎宽 ◉韵脚）。

    在标准谱严格位（二四六+句脚）之外，额外编译两条古典禁忌为硬约束：
      * 三平尾/三仄尾：句末两字同调时，倒数第三字须取反调；
      * 孤平：平收「仄仄平平仄仄平/平平仄仄平」型句，其「平平」首字须平。
    """
    from ..extract.phonology import Phonology
    char_n, n_lines = GENRES[genre]
    tmpl = Phonology._template_lines(qishi, char_n, n_lines)
    rhyme_lines = [i for i in range(n_lines) if i % 2 == 1]
    if qishi.endswith("入韵") and "不入韵" not in qishi:
        rhyme_lines = [0] + rhyme_lines
    lines = []
    for i, t in enumerate(tmpl):
        strict = set(strict_positions(char_n))
        if t[-2] == t[-1]:
            strict.add(char_n - 3)                     # 防三平尾/三仄尾
        b_type = t[-1] == "平" and t[-2] == "仄"
        if b_type:                                     # 防孤平
            strict.add(char_n - 5)
        marks = []
        for j, tone in enumerate(t):
            if i in rhyme_lines and j == char_n - 1:
                marks.append("◉")
            elif j in strict:
                marks.append("○" if tone == "平" else "●")
            else:
                marks.append("◎")
        lines.append({"index": i + 1, "template": t, "strict": sorted(strict),
                      "rhyme": i in rhyme_lines, "marks": "".join(marks)})
    return {"genre": genre, "qishi": qishi, "char_n": char_n, "n_lines": n_lines,
            "rhyme_bu": rhyme_bu, "lines": lines,
            "hard_rules": ["严格位平仄（二四六+句脚）", "三平尾/三仄尾禁忌", "孤平禁忌",
                           f"韵脚同属平水韵「{rhyme_bu}」部平声", "韵脚不重字",
                           "任意连续 5 字不与语料古诗相同（原创性）"],
            "source": "王力《诗词格律》四起式标准谱；平水韵由《广韵》合并推导"}


# ── 原创性索引（语料 5 字窗口）────────────────────────────────────────

_ORIG_INDEX: Dict[int, Set[str]] = {}


def originality_index(poems: Sequence, n: int = 5) -> Set[str]:
    if n not in _ORIG_INDEX:
        idx: Set[str] = set()
        for p in poems:
            for ln in p.lines:
                s = clean_line(ln)
                for i in range(len(s) - n + 1):
                    idx.add(s[i:i + n])
        _ORIG_INDEX[n] = idx
    return _ORIG_INDEX[n]


# ── 验证器 ───────────────────────────────────────────────────────────

def verify_form(lines: Sequence[str], program: Dict) -> Verdict:
    cl = [clean_line(x) for x in lines]
    issues = []
    if len(cl) != program["n_lines"]:
        issues.append({"problem": f"句数 {len(cl)}≠{program['n_lines']}"})
    for i, s in enumerate(cl):
        if len(s) != program["char_n"]:
            issues.append({"line": i + 1, "problem": f"字数 {len(s)}≠{program['char_n']}"})
    return Verdict("form", not issues, "hard", "句数字数合式" if not issues else "句数/字数不合", issues)


def verify_prosody(lines: Sequence[str], program: Dict) -> Verdict:
    cl = [clean_line(x) for x in lines]
    issues, sites = [], []
    for spec, s in zip(program["lines"], cl):
        if len(s) != program["char_n"]:
            continue
        for j in spec["strict"]:
            if spec["rhyme"] and j == program["char_n"] - 1:
                continue  # 韵脚由押韵验证器负责
            need = spec["template"][j]
            got = tone_class(s[j])
            if got in ("平", "仄") and got != need:
                issues.append({"line": spec["index"], "pos": j + 1, "char": s[j],
                               "need": need, "got": got})
                sites.append({"line": spec["index"] - 1, "pos": j, "need": need})
    n_poly = sum(1 for s in cl for c in s if tone_class(c) in ("两读", "无考"))
    return Verdict("prosody", not issues, "hard",
                   ("严格位平仄全合（含三平尾/孤平禁忌）" if not issues
                    else f"{len(issues)} 处严格位平仄不合"),
                   issues + ([{"note": f"{n_poly} 字两读/无考按通配处理"}] if n_poly else []),
                   sites)


def verify_rhyme(lines: Sequence[str], program: Dict) -> Verdict:
    from ..extract.phonology import get_phonology, pingshui_of
    ph = get_phonology()
    cl = [clean_line(x) for x in lines]
    bu = program["rhyme_bu"]
    issues, sites, seen = [], [], set()
    for spec, s in zip(program["lines"], cl):
        if not spec["rhyme"] or not s:
            continue
        foot = s[-1]
        ok = any(r["tone"] == "平" and pingshui_of(r["yun"]) == bu for r in ph.char_readings(foot))
        if not ok:
            issues.append({"line": spec["index"], "char": foot, "problem": f"不属平水韵「{bu}」部平声"})
            sites.append({"line": spec["index"] - 1, "pos": len(s) - 1, "need": "rhyme"})
        if foot in seen:
            issues.append({"line": spec["index"], "char": foot, "problem": "韵脚重字"})
            sites.append({"line": spec["index"] - 1, "pos": len(s) - 1, "need": "rhyme"})
        seen.add(foot)
    return Verdict("rhyme", not issues, "hard",
                   f"韵脚全押平水韵「{bu}」部" if not issues else f"{len(issues)} 处出韵/重韵",
                   issues, sites)


def verify_originality(lines: Sequence[str], poems: Sequence, engine=None, n: int = 5) -> Verdict:
    idx = originality_index(poems, n)
    issues = []
    for li, s in enumerate(clean_line(x) for x in lines):
        for i in range(len(s) - n + 1):
            w = s[i:i + n]
            if w in idx:
                src = ""
                if engine is not None:
                    for h in engine.rag.search(w, top_k=3):
                        p = engine.by_id.get(h["poem_id"])
                        if p is not None and contains_verbatim(p.text, w):
                            src = p.poem_id
                            break
                issues.append({"line": li + 1, "span": w, "source_poem_id": src})
                break
    return Verdict("originality", not issues, "hard",
                   f"无连续 {n} 字与语料古诗相同" if not issues else f"{len(issues)} 句含古人成句",
                   issues)


def verify_poeticity(score: Dict, threshold: float = 0.5) -> Verdict:
    p = score.get("poeticity", 0.0)
    return Verdict("poeticity", p >= threshold, "soft",
                   f"诗性能量判别 {p:.2f}（阈值 {threshold}）", [])


def run_stack(lines: Sequence[str], program: Dict, poems: Sequence, engine=None,
              energy_score: Optional[Dict] = None) -> List[Verdict]:
    out = [verify_form(lines, program), verify_prosody(lines, program),
           verify_rhyme(lines, program), verify_originality(lines, poems, engine)]
    if energy_score is not None:
        out.append(verify_poeticity(energy_score))
    return out


def hard_pass(verdicts: Sequence[Verdict]) -> bool:
    return all(v.passed for v in verdicts if v.severity == "hard")
