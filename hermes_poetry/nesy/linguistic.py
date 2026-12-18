"""语言学通道（Linguistic channel）：句读节奏、虚词、叠字、词类与对仗。

神经-符号耦合在本层的三处落点：
  1. **节奏—语义对齐**：近体诗的韵律节奏是符号先验（五言「二二一/二一二」，
     七言「二二二一/二二一二」），而词的边界来自统计（相邻字黏合度 PMI）。
     二者是否一致（「意义节奏」与「声律节奏」同步/错位）是可计量的语言学特征；
  2. **符号种子 + 分布传播的词类**：对仗范畴表是精选种子（天文/地理/时令…），
     词表外字由 PPMI 语义空间投影到范畴原型向量，得到带置信度的传播类别
     （source=seed/propagated），弥补「种子非全集」的诚实边界；
  3. **多通道对仗**：平仄相对（音韵符号层）× 范畴对位（种子+传播）×
     对位字分布相似度（亚符号）× 节奏结构同构（统计切分）；并检测
     「合掌」（出句对句语义几近重复——古典诗学明确的病例）。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from ..textutil import cjk_chars, strip_brackets, t2s
from .distributional import NesyModels, clean_line, cosine

FUNCTION_WORDS = set("之乎者也矣焉哉而以于於其亦且乃则兮夫盖岂何安胡耶欤与所为若如犹尚即既虽纵哉耳尔")
NEGATORS = set("不无未莫非弗勿休")
COLLOQUIAL = set("了着得这那么呢哩咱俺恁甚怎般个儿么俺们他她哥姐")

# 对仗范畴种子（沿用 couplet.py 十类，补动作/性状/虚词三类，供词类传播）
CATEGORY_SEEDS: Dict[str, str] = {
    "数字": "一二三四五六七八九十百千万双孤半几",
    "颜色": "红黄蓝绿紫白黑青碧朱丹素金银翠彩",
    "方位": "东西南北上下前后左右中边内外里",
    "天文": "天日月星风云雨雪霜露雷电虹霞烟雾",
    "地理": "山水江河湖海溪泉石田野岸洲峰谷路桥城郭村",
    "时令": "春夏秋冬晓暮朝夕昼夜岁年晨昏今古",
    "动物": "鸟雁燕莺鹤马牛羊犬鸡鱼龙虎猿蝉蛩鸥鹭鸿",
    "植物": "花草木柳松竹梅兰菊荷叶枝林苔萍桑麻禾",
    "人体": "头目眉眼耳口手足心身发鬓颜面泪",
    "人事": "君臣客主人翁友僧童妾郎将兵农渔樵",
    "动作": "飞流落开归来去看望闻听行坐卧入出送迎吹照映啼鸣歌舞醉眠梦",
    "性状": "高深长远近大小清寒暖冷新旧空满轻重香老少明暗",
    "器物": "舟船帆杯琴剑灯帘镜衣书笔楼台亭阁门窗弓刀钟鼓",
    "情感": "愁悲喜怨恨思忆念哀欢",
    "虚词": "之乎者也矣焉哉而以于其亦且乃则兮岂何犹若如",
}
# 细类 → 粗词类（宽对允许同粗类：名对名、动对动）
COARSE = {"天文": "名", "地理": "名", "时令": "名", "动物": "名", "植物": "名",
          "人体": "名", "人事": "名", "器物": "名", "方位": "名", "数字": "数",
          "颜色": "形", "性状": "形", "动作": "动", "情感": "情", "虚词": "虚"}
SEED_OF: Dict[str, str] = {}
for _cat, _chars in CATEGORY_SEEDS.items():
    for _c in _chars:
        SEED_OF.setdefault(_c, _cat)

# 近体节奏模板（声律节奏，王力口径）
RHYTHM_TEMPLATES = {5: {"二二一": (2, 4), "二一二": (2, 3)},
                    7: {"二二二一": (2, 4, 6), "二二一二": (2, 4, 5)}}
# 符号先验：常式（二二一/二二二一）多于变式，统计证据不足以翻转时取常式
RHYTHM_PRIOR = {"二二一": 0.25, "二二二一": 0.25}


class LinguisticAnalyzer:
    def __init__(self, models: NesyModels):
        self.m = models
        self._seeds: Optional[Dict[str, List[Tuple[str, float]]]] = None
        self._cat_cache: Dict[str, Tuple[str, float, str]] = {}

    # ── 黏合度切分 ────────────────────────────────────────────────
    def cohesion_profile(self, line: str) -> List[float]:
        s = clean_line(line)
        return [round(self.m.lm.cohesion(a, b), 3) for a, b in zip(s, s[1:])]

    def segment(self, line: str, threshold: float = 1.5) -> List[str]:
        """通用切分（词/曲长短句也适用）：DP 最大化 Σ(双字词黏合度−阈值)。"""
        s = clean_line(line)
        n = len(s)
        best = [0.0] * (n + 1)
        back = [0] * (n + 1)
        for i in range(1, n + 1):
            best[i], back[i] = best[i - 1], 1
            if i >= 2:
                sc = best[i - 2] + (self.m.lm.cohesion(s[i - 2], s[i - 1]) - threshold)
                if sc > best[i]:
                    best[i], back[i] = sc, 2
        words: List[str] = []
        i = n
        while i > 0:
            words.append(s[i - back[i]:i])
            i -= back[i]
        return list(reversed(words))

    def rhythm(self, line: str) -> Dict:
        """五/七言：在声律模板中选与统计黏合度最一致者，并给出对齐度。"""
        s = clean_line(line)
        n = len(s)
        if n not in RHYTHM_TEMPLATES:
            return {"line": s, "segments": self.segment(line), "template": None}
        coh = [self.m.lm.cohesion(a, b) for a, b in zip(s, s[1:])]
        best = None
        for name, cuts in RHYTHM_TEMPLATES[n].items():
            gaps_in = [i for i in range(n - 1) if (i + 1) not in cuts]
            gaps_cut = [c - 1 for c in cuts]
            inside = sum(coh[i] for i in gaps_in) / len(gaps_in) if gaps_in else 0.0
            across = sum(coh[i] for i in gaps_cut) / len(gaps_cut)
            fit = inside - across
            post = fit + RHYTHM_PRIOR.get(name, 0.0)
            if best is None or post > best[3]:
                best = (name, fit, cuts, post)
        name, fit, cuts, _ = best
        segs, prev = [], 0
        for c in list(cuts) + [n]:
            segs.append(s[prev:c])
            prev = c
        major = 2 if n == 5 else 4
        caesura = -coh[major - 1] + (coh[major - 2] + coh[major]) / 2.0
        return {"line": s, "template": name, "segments": segs,
                "fit": round(fit, 3), "caesura_strength": round(caesura, 3),
                "cohesion": [round(x, 2) for x in coh]}

    # ── 词类：种子 + 分布传播 ─────────────────────────────────────
    def category(self, ch: str) -> Tuple[str, float, str]:
        """(类别, 置信度, 来源 seed/propagated/none)。

        传播 = 分布空间 k 近邻种子加权投票（k=7）：票重=余弦相似度；
        胜出类须得票占比≥0.4 且票重≥0.2，否则如实返回 none（不强行归类）。"""
        ch = t2s(ch)
        if ch in SEED_OF:
            return SEED_OF[ch], 1.0, "seed"
        hit = self._cat_cache.get(ch)
        if hit is not None:
            return hit
        v = self.m.sem.vec(ch)
        out: Tuple[str, float, str] = ("", 0.0, "none")
        if v:
            inv = self._seed_index()
            dots: Dict[str, float] = {}
            for k, x in v.items():
                for s, y in inv.get(k, ()):
                    dots[s] = dots.get(s, 0.0) + x * y
            sims = sorted(((d, s) for s, d in dots.items()), key=lambda t: (-t[0], t[1]))[:7]
            votes: Dict[str, float] = {}
            for sim, s in sims:
                if sim > 0:
                    votes[SEED_OF[s]] = votes.get(SEED_OF[s], 0.0) + sim
            total = sum(votes.values())
            if total > 0:
                cat, w = max(votes.items(), key=lambda kv: (kv[1], kv[0]))
                share = w / total
                if share >= 0.4 and w >= 0.2:
                    out = (cat, round(min(0.9, share * min(1.0, w / 0.4)), 3), "propagated")
        self._cat_cache[ch] = out
        return out

    def _seed_index(self) -> Dict[str, List[Tuple[str, float]]]:
        """种子向量倒排（上下文 → [(种子字, 权重)]）：k 近邻一次扫描完成（向量已单位化）。"""
        if self._seeds is None:
            inv: Dict[str, List[Tuple[str, float]]] = {}
            for s in SEED_OF:
                for k, y in self.m.sem.vec(s).items():
                    inv.setdefault(k, []).append((s, y))
            self._seeds = inv
        return self._seeds

    # ── 对仗（多通道）────────────────────────────────────────────
    def parallelism(self, line_a: str, line_b: str) -> Dict:
        from .phonetic import tone_class
        a, b = clean_line(line_a), clean_line(line_b)
        if len(a) != len(b) or not a:
            return {"applicable": False, "reason": "字数不等"}
        n = len(a)
        tone_pairs = tone_opp = cat_pairs = 0
        cat_match = 0.0
        sims: List[float] = []
        positions = []
        same_char = 0
        redup_a = {i for i in range(n - 1) if a[i] == a[i + 1]}
        redup_b = {i for i in range(n - 1) if b[i] == b[i + 1]}
        redup_aligned = redup_a & redup_b
        for i, (x, y) in enumerate(zip(a, b)):
            tx, ty = tone_class(x), tone_class(y)
            if tx in ("平", "仄") and ty in ("平", "仄"):
                tone_pairs += 1
                tone_opp += tx != ty
            cx, cfx, sx = self.category(x)
            cy, cfy, sy = self.category(y)
            in_redup = i in redup_aligned or (i - 1) in redup_aligned
            if in_redup:
                grade = 1.0                       # 叠字对叠字（萧萧/滚滚）
            elif cx and cy and x != y:
                grade = 1.0 if cx == cy else (0.6 if COARSE.get(cx) == COARSE.get(cy) else 0.0)
            else:
                grade = 0.0
            matched = grade >= 1.0
            if (cx and cy) or in_redup:
                cat_pairs += 1
                cat_match += grade
            if x == y:
                same_char += 1
            else:
                sims.append(self.m.sem.similarity(x, y))
            positions.append({"pos": i + 1, "chars": f"{x}/{y}", "tones": f"{tx}/{ty}",
                              "category": f"{cx or '—'}/{cy or '—'}",
                              "category_source": f"{sx}/{sy}", "match_grade": grade})
        ra, rb = self.rhythm(a), self.rhythm(b)
        same_rhythm = ra.get("template") is not None and ra.get("template") == rb.get("template")
        tone_rate = tone_opp / tone_pairs if tone_pairs else 0.0
        cat_rate = cat_match / cat_pairs if cat_pairs else 0.0
        pair_sim = sum(sims) / len(sims) if sims else 0.0
        line_sim = cosine(self.m.sem.text_vector(a), self.m.sem.text_vector(b))
        # 合掌：两句语义几近重复（整句相似度过高且对位范畴高度同类）
        hezhang = line_sim >= 0.55 and cat_rate >= 0.6
        score = (0.35 * tone_rate + 0.35 * cat_rate + 0.15 * min(1.0, pair_sim / 0.15)
                 + 0.15 * (1.0 if same_rhythm else 0.0)) - (0.2 if same_char >= 2 else 0.0)
        score = round(max(0.0, min(1.0, score)), 3)
        verdict = ("工对" if score >= 0.70 and cat_rate >= 0.6 else
                   "宽对" if score >= 0.5 else "非对仗或流水对")
        return {"applicable": True, "score": score, "verdict": verdict,
                "tone_opposition_rate": round(tone_rate, 3),
                "category_match_rate": round(cat_rate, 3),
                "aligned_reduplication": sorted(i + 1 for i in redup_aligned),
                "aligned_semantic_similarity": round(pair_sim, 3),
                "line_semantic_similarity": round(line_sim, 3),
                "same_rhythm": same_rhythm, "rhythm": [ra.get("template"), rb.get("template")],
                "hezhang_risk": hezhang, "repeated_chars": same_char,
                "positions": positions,
                "channels": {"phonetic": "平仄相对率（依《广韵》）",
                             "symbolic": "范畴对位（种子表；同细类=1，同粗词类=0.6，叠字对叠字=1）",
                             "subsymbolic": "范畴传播 + 对位字分布相似度（PPMI）",
                             "statistical": "节奏模板（黏合度切分）"},
                "note": "多通道启发式：不做完整句法分析；流水对/借对可能被判为非对仗（诚实边界）。"}

    # ── 全篇语言学画像 ────────────────────────────────────────────
    def poem_profile(self, lines: Sequence[str]) -> Dict:
        cl = [clean_line(ln) for ln in lines]
        cl = [s for s in cl if s]
        chars = "".join(cl)
        n = len(chars) or 1
        rhythms = [self.rhythm(s) for s in cl]
        fits = [r["fit"] for r in rhythms if r.get("template")]
        caes = [r["caesura_strength"] for r in rhythms if r.get("template")]
        redup = []
        for li, s in enumerate(cl):
            for i in range(len(s) - 1):
                if s[i] == s[i + 1]:
                    redup.append({"line": li + 1, "pos": i + 1, "form": s[i:i + 2]})
        couplets = []
        for i in range(0, len(cl) - 1, 2):
            if len(cl[i]) == len(cl[i + 1]):
                pr = self.parallelism(cl[i], cl[i + 1])
                pr["couplet"] = i // 2 + 1
                couplets.append(pr)
        mid = [c for c in couplets if c.get("couplet") in (2, 3)] if len(cl) == 8 else couplets
        cats: Dict[str, int] = {}
        for ch in chars:
            c, _, _ = self.category(ch)
            if c:
                cats[c] = cats.get(c, 0) + 1
        return {
            "rhythm": [{"line": r["line"], "template": r.get("template"),
                        "segments": r.get("segments"), "fit": r.get("fit")} for r in rhythms],
            "rhythm_fit_mean": round(sum(fits) / len(fits), 3) if fits else None,
            "caesura_mean": round(sum(caes) / len(caes), 3) if caes else None,
            "function_word_ratio": round(sum(ch in FUNCTION_WORDS for ch in chars) / n, 4),
            "negator_ratio": round(sum(ch in NEGATORS for ch in chars) / n, 4),
            "colloquial_ratio": round(sum(ch in COLLOQUIAL for ch in chars) / n, 4),
            "reduplication": redup[:20],
            "type_token_ratio": round(len(set(chars)) / n, 4),
            "category_profile": dict(sorted(cats.items(), key=lambda kv: -kv[1])),
            "couplets": [{k: c[k] for k in ("couplet", "score", "verdict", "tone_opposition_rate",
                                            "category_match_rate", "hezhang_risk", "rhythm")}
                         for c in couplets if c.get("applicable")],
            "middle_parallel_mean": (round(sum(c["score"] for c in mid if c.get("applicable"))
                                           / max(1, len([c for c in mid if c.get("applicable")])), 3)
                                     if mid else None),
        }
