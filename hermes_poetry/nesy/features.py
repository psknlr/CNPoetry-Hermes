"""四通道特征束：音韵 × 语义 × 语言学 × 统计分布，每个特征带「通道」与「范式」标签。

范式（paradigm）是神经-符号耦合消融实验的坐标轴：
  * symbolic     —— 由显式规则/词表计算（律则偏差、押韵一致、虚词率…）；
  * subsymbolic  —— 由语料学到的分布模型计算（语言模型、PPMI 语义、位置先验…）；
  * hybrid       —— 本身就是耦合产物（多通道对仗：平仄符号 × 范畴传播 × 分布相似度）。

同一特征表既喂给能量模型（coupling.EnergyModel）做学习，也供解释层逐项呈现，
保证「打分依据」与「展示依据」是同一组可复算数值。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from ..textutil import cjk_chars
from .distributional import NesyModels, clean_line, cosine

# (名称, 通道, 范式, 说明)
FEATURES: List[Tuple[str, str, str, str]] = [
    ("ph_template_dev", "phonetic", "symbolic", "近体标准谱严格位偏差率（四起式最优拟合）"),
    ("ph_rule_issues", "phonetic", "symbolic", "三平尾/三仄尾/失对/失粘 每句违例数"),
    ("ph_rhyme_consistency", "phonetic", "symbolic", "偶句韵脚同属主韵部（平水韵）的比例"),
    ("ph_rhyme_level", "phonetic", "symbolic", "韵脚为平声的比例"),
    ("ph_tone_entropy", "phonetic", "subsymbolic", "四声分布熵（bit）"),
    ("ph_ru_ratio", "phonetic", "subsymbolic", "入声字比例"),
    ("ph_sound_pairs", "phonetic", "subsymbolic", "双声+叠韵相邻字对比率"),
    ("se_line_cohesion", "semantic", "subsymbolic", "句内字两两分布相似度均值"),
    ("se_coherence", "semantic", "subsymbolic", "相邻句向量余弦均值（篇章连贯）"),
    ("se_centroid_fit", "semantic", "subsymbolic", "各句与全篇语义质心的余弦均值"),
    ("se_imagery_density", "semantic", "symbolic", "每句意象词库命中数"),
    ("li_rhythm_fit", "linguistic", "subsymbolic", "统计切分与声律节奏模板的一致度"),
    ("li_parallel", "linguistic", "hybrid", "联内对仗分（律诗取中二联，绝句取全部联）"),
    ("li_function_ratio", "linguistic", "symbolic", "虚词比例"),
    ("li_colloquial", "linguistic", "symbolic", "口语标记字比例（曲/白话倾向）"),
    ("li_ttr", "linguistic", "subsymbolic", "字型/字次比（用字丰富度）"),
    ("st_lm_mean", "statistical", "subsymbolic", "语言模型每字平均对数概率（log2）"),
    ("st_lm_min_line", "statistical", "subsymbolic", "最差一句的每字平均对数概率"),
    ("st_surprisal_std", "statistical", "subsymbolic", "逐字意外度标准差"),
    ("st_rarity", "statistical", "subsymbolic", "用字稀有度（−log 频率均值）"),
    ("st_position_fit", "statistical", "subsymbolic", "字—句中位置偏好对数比均值"),
]
FEATURE_NAMES = [f[0] for f in FEATURES]
CHANNEL_OF = {f[0]: f[1] for f in FEATURES}
PARADIGM_OF = {f[0]: f[2] for f in FEATURES}
DESC_OF = {f[0]: f[3] for f in FEATURES}
CHANNELS = ("phonetic", "semantic", "linguistic", "statistical")
CHANNEL_CN = {"phonetic": "音韵", "semantic": "语义", "linguistic": "语言学", "statistical": "统计分布"}


class FeatureExtractor:
    def __init__(self, models: NesyModels):
        from .linguistic import LinguisticAnalyzer
        from .phonetic import get_phonetic
        self.m = models
        self.ling = LinguisticAnalyzer(models)
        self.phon = get_phonetic()

    def extract(self, lines: Sequence[str], detail: bool = False) -> Dict:
        from ..extract.phonology import get_phonology, pingshui_of
        from ..extract.annotate import annotate_line
        cl = [clean_line(ln) for ln in lines]
        cl = [s for s in cl if s]
        f: Dict[str, Optional[float]] = {}
        n_lines = len(cl) or 1

        # ── 音韵（符号律则 + 统计音色）──
        ph = get_phonology()
        feet = [s[-1] for s in cl[1::2]]
        tonal = ph.analyze_poem(cl, feet) if cl else {}
        tm = tonal.get("template_match") or {}
        if tm:
            n_strict = (3 if len(cl[0]) == 5 else 4) * len(cl)
            f["ph_template_dev"] = tm.get("deviations", 0) / n_strict
        else:
            f["ph_template_dev"] = None
        f["ph_rule_issues"] = len(tonal.get("issues", [])) / n_lines if tm else None
        bu_sets = []
        for ch in feet:
            bu_sets.append({pingshui_of(r["yun"]) for r in ph.char_readings(ch)} - {""})
        votes = Counter(b for bs in bu_sets for b in bs)
        if votes and len(feet) >= 2:
            major = votes.most_common(1)[0][0]
            f["ph_rhyme_consistency"] = sum(major in bs for bs in bu_sets) / len(feet)
        else:
            f["ph_rhyme_consistency"] = None
        if feet:
            lv = []
            for ch in feet:
                tones = [r["tone"] for r in ph.char_readings(ch)]
                lv.append(sum(t == "平" for t in tones) / len(tones) if tones else 0.5)
            f["ph_rhyme_level"] = sum(lv) / len(lv)
        else:
            f["ph_rhyme_level"] = None
        pp = self.phon.poem_profile(cl)
        f["ph_tone_entropy"] = pp["tone_entropy"]
        f["ph_ru_ratio"] = pp["tone4_distribution"].get("入", 0.0)
        f["ph_sound_pairs"] = pp["alliteration_rate"] + pp["assonance_rate"]

        # ── 语义（分布式向量 + 意象词库）──
        sem = self.m.sem
        line_vecs = [sem.text_vector(s) for s in cl]
        coh = []
        for s in cl:
            vs = [sem.vec(c) for c in s if sem.vec(c)]
            pairs = [(i, j) for i in range(len(vs)) for j in range(i + 1, len(vs))]
            if pairs:
                coh.append(sum(cosine(vs[i], vs[j]) for i, j in pairs) / len(pairs))
        f["se_line_cohesion"] = sum(coh) / len(coh) if coh else 0.0
        adj = [cosine(a, b) for a, b in zip(line_vecs, line_vecs[1:]) if a and b]
        f["se_coherence"] = sum(adj) / len(adj) if adj else 0.0
        poem_vec = sem.text_vector("".join(cl))
        cf = [cosine(v, poem_vec) for v in line_vecs if v]
        f["se_centroid_fit"] = sum(cf) / len(cf) if cf else 0.0
        hits = [annotate_line(s, i) for i, s in enumerate(cl)]
        f["se_imagery_density"] = sum(len(h.imagery) for h in hits) / n_lines

        # ── 语言学（统计切分 × 声律模板；多通道对仗）──
        lp = self.ling.poem_profile(cl)
        f["li_rhythm_fit"] = lp["rhythm_fit_mean"] if lp["rhythm_fit_mean"] is not None else None
        f["li_parallel"] = lp["middle_parallel_mean"]
        f["li_function_ratio"] = lp["function_word_ratio"]
        f["li_colloquial"] = lp["colloquial_ratio"]
        f["li_ttr"] = lp["type_token_ratio"]

        # ── 统计分布（语言模型 / 稀有度 / 位置先验）──
        lm = self.m.lm
        per_line, all_s = [], []
        for s in cl:
            _, su = lm.logprob_line(s)
            if su:
                per_line.append(-sum(su) / len(su))
                all_s.extend(su)
        f["st_lm_mean"] = -sum(all_s) / len(all_s) if all_s else None
        f["st_lm_min_line"] = min(per_line) if per_line else None
        if len(all_s) > 1:
            mu = sum(all_s) / len(all_s)
            f["st_surprisal_std"] = math.sqrt(sum((x - mu) ** 2 for x in all_s) / len(all_s))
        else:
            f["st_surprisal_std"] = None
        tot = lm.n_tokens or 1
        chars = "".join(cl)
        f["st_rarity"] = (sum(-math.log((lm.vocab.get(c, 0) + 0.5) / tot) for c in chars) / len(chars)
                          if chars else None)
        pos = [self.m.pos.log_ratio(c, len(s), i) for s in cl if len(s) in (5, 7)
               for i, c in enumerate(s)]
        f["st_position_fit"] = sum(pos) / len(pos) if pos else None

        out = {"features": {k: (round(v, 5) if isinstance(v, float) else v)
                            for k, v in f.items()}}
        if detail:
            out["phonetic_profile"] = pp
            out["linguistic_profile"] = lp
            out["tonal"] = tonal
            out["line_log2p"] = [round(x, 3) for x in per_line]  # 每句字均 log2 概率（越负越意外）
            out["line_hits"] = [{"imagery": [c for c, _ in h.imagery],
                                 "emotions": [c for c, _ in h.emotions],
                                 "negated": [c for c, _ in h.negated_emotions]} for h in hits]
        return out
