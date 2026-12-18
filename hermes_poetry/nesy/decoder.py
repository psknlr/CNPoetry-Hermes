"""约束解码器（Constrained decoder）：符号约束掩码下的统计/神经生成与修复。

两条生成路径共用同一份「约束程序」（verifiers.compile_program）：

  * 本地路径（离线、确定性）：KN 字三元语言模型 × PPMI 语义引导 × 位置先验
    的对数线性打分，**在每一步用符号约束做硬掩码**（严格位平仄、三平尾/孤平、
    韵部、韵脚不重、5 字原创性），句级集束 + 篇级集束，再由能量模型重排。
    这是「符号约束解码」（constrained decoding）：生成空间先被诗律剪枝，
    统计模型只在合律子空间里选字——合律是构造保证，而非事后碰运气；
  * 大模型路径：约束程序编译为结构化提示（○●◎◉ 谱式 + 韵部候选），候选必须过
    验证器栈；不合处由 repair_line 做**最小编辑修复**（只改违例位，替换字取
    语言模型在上下文中最可能且满足约束者）——「神经提议、符号诊断、统计修复」。

生成物一律为今人拟作（AI 代拟），不伪托古人；原创性硬约束禁止照搬古人成句。
"""
from __future__ import annotations

import json
import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..textutil import cjk_chars, t2s
from .distributional import NesyModels, clean_line
from .phonetic import tone_class
from .verifiers import GENRES, compile_program, originality_index

PING_BU = ("东", "冬", "江", "支", "微", "鱼", "虞", "齐", "佳", "灰", "真", "文", "元",
           "寒", "删", "先", "萧", "肴", "豪", "歌", "麻", "阳", "庚", "青", "蒸", "尤",
           "侵", "覃", "盐", "咸")

DECLARATION = ("【创作声明】以下为今人拟作（AI 代拟，神经-符号约束解码），非古人作品；"
               "已过格律/押韵/原创性验证，不得伪托古人署名。")


class ConstrainedDecoder:
    def __init__(self, models: NesyModels, poems: Sequence,
                 alpha_sem: float = 4.0, beta_pos: float = 0.4,
                 repeat_penalty: float = 3.0, keyword_bonus: float = 2.5,
                 novelty: float = 0.5):
        self.m = models
        self.poems = poems
        self.alpha, self.beta = alpha_sem, beta_pos
        self.repeat_penalty, self.keyword_bonus = repeat_penalty, keyword_bonus
        self.novelty = novelty
        self._rhyme_sets: Dict[str, List[str]] = {}
        self._rhyme_risk: Dict[str, float] = {}
        self._orig = None

    # ── 韵部字表 ──────────────────────────────────────────────────
    def rhyme_chars(self, bu: str, min_freq: int = 15) -> List[str]:
        if bu not in self._rhyme_sets:
            from ..extract.phonology import get_phonology, pingshui_of
            ph = get_phonology()
            out = []
            for ch, n in sorted(self.m.lm.vocab.items(), key=lambda kv: -kv[1]):
                if n < min_freq:
                    break
                rs = ph.char_readings(ch)
                if rs and any(r["tone"] == "平" and pingshui_of(r["yun"]) == bu for r in rs):
                    out.append(ch)
                    # 多音韵脚风险：兼有仄读或跨部平读（如「行」兼庚/阳、「罢」兼支/蟹）
                    other = {(r["tone"], pingshui_of(r["yun"])) for r in rs} - {("平", bu)}
                    self._rhyme_risk[ch] = 1.0 if other else 0.0
            self._rhyme_sets[bu] = out
        return self._rhyme_sets[bu]

    def bu_of(self, ch: str) -> str:
        from ..extract.phonology import get_phonology, pingshui_of
        for r in get_phonology().char_readings(t2s(ch)):
            if r["tone"] == "平" and pingshui_of(r["yun"]) in PING_BU:
                return pingshui_of(r["yun"])
        return ""

    def choose_bu(self, theme_scores: Dict[str, float]) -> Tuple[str, List[Dict]]:
        """无指定韵字时：按「韵部字与主题的语义贴合 × 韵宽」选部（确定性）。"""
        ranked = []
        for bu in PING_BU:
            chars = self.rhyme_chars(bu)
            if len(chars) < 12:
                continue
            top = sorted((theme_scores.get(c, 0.0) for c in chars), reverse=True)[:10]
            score = sum(top) / len(top) * math.log(len(chars))
            ranked.append((score, bu, len(chars)))
        ranked.sort(key=lambda t: (-t[0], t[1]))
        return ranked[0][1], [{"bu": b, "score": round(s, 4), "n_chars": n} for s, b, n in ranked[:5]]

    # ── 主题向量 → 全字表语义分 ───────────────────────────────────
    def theme_scores(self, theme_text: str, keywords: Sequence[str]) -> Dict[str, float]:
        q = self.m.sem.text_vector(theme_text + "".join(keywords))
        return dict(self.m.sem.neighbors_of_vector(q, k=1500))

    # ── 句级集束 ─────────────────────────────────────────────────
    def decode_line(self, spec: Dict, char_n: int, rhyme_set: Optional[List[str]],
                    theme: Dict[str, float], used: Set[str], used_feet: Set[str],
                    keywords: Set[str], kw_bigrams: Set[str], beam: int = 10,
                    top: int = 3, banned: Optional[Set[str]] = None) -> List[Tuple[float, str]]:
        """banned：禁用子串（迭代优化的「破套语」算子用；任一禁用串出现即剪枝）。"""
        lm, pos = self.m.lm, self.m.pos
        banned = {b for b in (banned or ()) if b}
        tmpl, strict = spec["template"], set(spec["strict"])
        orig = self._orig
        theme_top = [c for c, _ in sorted(theme.items(), key=lambda kv: -kv[1])[:80]]
        beams: List[Tuple[float, str]] = [(0.0, "")]
        for i in range(char_n):
            cand_pool: List[str]
            new: Dict[str, float] = {}
            for sc, pre in beams:
                u = pre[-2] if len(pre) >= 2 else lm.BOS
                v = pre[-1] if pre else lm.BOS
                if i == char_n - 1 and rhyme_set is not None:
                    cand_pool = [c for c in rhyme_set if c not in used_feet]
                else:
                    cand_pool = list(dict.fromkeys(lm.succ.get(v, [])[:120] + theme_top
                                                   + sorted(keywords)))
                for c in cand_pool:
                    if c in pre:
                        continue
                    if i in strict and not (i == char_n - 1 and rhyme_set is not None):
                        tc = tone_class(c)
                        if tc not in (tmpl[i], "两读"):
                            continue
                    line = pre + c
                    if orig is not None and len(line) >= 5 and line[-5:] in orig:
                        continue
                    if banned and any(line.endswith(b) for b in banned):
                        continue
                    s = sc + math.log(lm.prob(c, u, v))
                    s += self.alpha * theme.get(c, 0.0)
                    if len(tmpl) in (5, 7):
                        s += self.beta * pos.log_ratio(c, len(tmpl), i)
                    if c in used:
                        s -= self.repeat_penalty
                    if c in keywords and c not in used:
                        s += self.keyword_bonus
                    if pre and (pre[-1] + c) in kw_bigrams:
                        s += self.keyword_bonus
                    if tone_class(c) == "两读" and i in strict:
                        s -= 0.3
                    if i == char_n - 1 and rhyme_set is not None:
                        s -= 2.0 * self._rhyme_risk.get(c, 0.0)
                    # 陈词惩罚：语料中极高频的三字串（「不知何处」类套语）适度降权
                    if self.novelty and len(pre) >= 2:
                        n3 = lm.c3.get(pre[-2:] + c, 0)
                        if n3 > 30:
                            s -= self.novelty * math.log(n3 / 30.0)
                    if new.get(line, -1e18) < s:
                        new[line] = s
            beams = sorted(((s, ln) for ln, s in new.items()), key=lambda t: (-t[0], t[1]))[:beam]
            if not beams:
                return []
        finished = []
        for sc, ln in beams:
            eos = math.log(lm.prob(lm.EOS, ln[-2], ln[-1]))
            finished.append((sc + eos, ln))
        finished.sort(key=lambda t: (-t[0], t[1]))
        return finished[:top]

    # ── 篇级集束 ─────────────────────────────────────────────────
    def generate(self, genre: str = "七绝", theme: str = "", keywords: Sequence[str] = (),
                 rhyme_char: str = "", qishi: str = "", avoid: Sequence[str] = (),
                 poem_beam: int = 4, line_beam: int = 10, constrained: bool = True) -> Dict:
        """constrained=False 为消融基线：同一统计模型与语义引导，但去掉全部符号硬掩码
        （严格位平仄、韵脚集合、原创性 5-gram），用于度量「符号约束」本身的贡献。"""
        genre = genre if genre in GENRES else "七绝"
        char_n, n_lines = GENRES[genre]
        kws = [t2s(k) for k in keywords if k]
        kw_chars = {c for k in kws for c in cjk_chars(k)}
        kw_bigrams = {k[i:i + 2] for k in kws for i in range(len(k) - 1)}
        avoid_chars = {c for a in avoid for c in cjk_chars(t2s(a))}
        tscores = self.theme_scores(theme, kws)
        for c in avoid_chars:
            tscores.pop(c, None)
        bu = self.bu_of(rhyme_char) if rhyme_char else ""
        bu_ranking: List[Dict] = []
        if not bu:
            bu, bu_ranking = self.choose_bu(tscores)
        if not qishi:
            qishi = "仄起入韵" if char_n == 7 else "仄起不入韵"
        program = compile_program(genre, qishi, bu)
        rhyme_set = [c for c in self.rhyme_chars(bu) if c not in avoid_chars]
        self._orig = originality_index(self.poems) if constrained else None
        beams: List[Tuple[float, List[str]]] = [(0.0, [])]
        for spec in program["lines"]:
            if not constrained:
                spec = {**spec, "strict": [], "rhyme": False}
            new: List[Tuple[float, List[str]]] = []
            for sc, lines in beams:
                used = set("".join(lines))
                used_feet = {ln[-1] for k, ln in enumerate(lines)
                             if constrained and program["lines"][k]["rhyme"]}
                ctx = dict(tscores)
                if lines:  # 篇章连贯：主题向量与上文向量混合
                    prev = self.m.sem.neighbors_of_vector(
                        self.m.sem.text_vector("".join(lines[-2:])), k=600)
                    for c, s in prev:
                        ctx[c] = 0.65 * ctx.get(c, 0.0) + 0.35 * s
                for c in avoid_chars:
                    ctx.pop(c, None)
                cands = self.decode_line(spec, char_n, rhyme_set if spec["rhyme"] else None,
                                         ctx, used | avoid_chars, used_feet, kw_chars - used,
                                         kw_bigrams, beam=line_beam, top=3)
                for ls, ln in cands:
                    if avoid_chars & set(ln):
                        continue
                    if lines and ln[0] == lines[-1][0]:
                        ls -= 1.0
                    new.append((sc + ls, lines + [ln]))
            new.sort(key=lambda t: (-t[0], "".join(t[1])))
            beams = new[:poem_beam]
            if not beams:
                break
        candidates = []
        for sc, lines in beams:
            if len(lines) == n_lines:
                candidates.append({"lines": lines, "decoder_score": round(sc, 3)})
        return {"program": program, "rhyme_bu": bu, "bu_ranking": bu_ranking,
                "candidates": candidates, "theme_chars": [c for c, _ in
                                                           sorted(tscores.items(), key=lambda kv: -kv[1])[:12]]}

    # ── 最小编辑修复（符号诊断 → 统计修复）────────────────────────
    def repair_line(self, line: str, spec: Dict, sites: Sequence[Dict], rhyme_bu: str = "",
                    used_feet: Set[str] = frozenset(), theme: Optional[Dict[str, float]] = None) -> Dict:
        s = list(clean_line(line))
        lm = self.m.lm
        changes = []
        orig = self._orig or originality_index(self.poems)
        for site in sorted(sites, key=lambda d: d["pos"]):
            j = site["pos"]
            if j >= len(s):
                continue
            need = site["need"]
            if need == "rhyme":
                pool = [c for c in self.rhyme_chars(rhyme_bu) if c not in used_feet and c not in s]
            else:
                prev = s[j - 1] if j >= 1 else lm.BOS
                pool = list(dict.fromkeys(lm.succ.get(prev, [])[:200] + list(lm.succ.get(s[j], [])[:20])))
                pool = [c for c in pool if tone_class(c) == need and c not in s]
            if not pool:
                continue

            def ctx_score(c):
                t = s[:j] + [c] + s[j + 1:]
                txt = "".join(t)
                if any(txt[k:k + 5] in orig for k in range(len(txt) - 4)):
                    return -1e9
                lp, _ = lm.logprob_line(txt)
                sem = self.m.sem.similarity(c, s[j]) if s[j] else 0.0
                th = (theme or {}).get(c, 0.0)
                return lp + 3.0 * sem + 2.0 * th

            best = max(pool[:150], key=lambda c: (ctx_score(c), c))
            if ctx_score(best) <= -1e8:
                continue
            changes.append({"pos": j + 1, "from": s[j], "to": best,
                            "reason": "韵脚" if need == "rhyme" else f"严格位须{need}"})
            s[j] = best
        return {"line": "".join(s), "changes": changes}


# ── 大模型路径：约束程序 → 结构化提示 ────────────────────────────────

def program_prompt(program: Dict, theme: str, keywords: Sequence[str], rhyme_chars: Sequence[str],
                   n_candidates: int = 3) -> str:
    spec = "\n".join(f"第{ln['index']}句：{ln['marks']}" for ln in program["lines"])
    return (f"请创作一首{program['genre']}（今人拟作，不得伪托古人）。主题：{theme or '不限'}。"
            f"{('意象：' + '、'.join(keywords) + '。') if keywords else ''}\n"
            f"格律谱（○平 ●仄 ◎可平可仄 ◉韵脚；{program['qishi']}）：\n{spec}\n"
            f"韵脚：平水韵「{program['rhyme_bu']}」部平声，可选：{'、'.join(rhyme_chars[:30])}。\n"
            "硬性要求：严格位平仄必须合谱；韵脚不得重字；任何连续五字不得与古人诗句相同。\n"
            f'只输出 JSON：{{"candidates": [[第1句, 第2句, ...], ...]}}，共 {n_candidates} 首，'
            "每句一个字符串，不加标点。")


def parse_llm_candidates(text: str, n_lines: int, char_n: int) -> List[List[str]]:
    out: List[List[str]] = []
    try:
        m = re.search(r"\{.*\}", text or "", re.S)
        data = json.loads(m.group(0)) if m else {}
        for cand in data.get("candidates", []):
            lines = [clean_line(x) for x in cand if clean_line(x)]
            if lines:
                out.append(lines[:n_lines])
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    if not out:  # 宽松回退：逐行抽取等长诗句
        lines = [s for s in (clean_line(x) for x in (text or "").splitlines()) if len(s) == char_n]
        if len(lines) >= n_lines:
            out.append(lines[:n_lines])
    return out
