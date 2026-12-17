"""NeSy 评测：用可复现的数字说明「耦合」本身的贡献。

四组实验，全部在训练前切出的预留集（md5(poem_id)%10==0）上报告：

  E1 能量模型通道/范式消融  —— 训练时已完成，汇报 AUC 表（真诗 vs 五类扰动）
  E2 双系统耦合              —— 在 reserved_fold==1 上重新构造扰动（不同随机种子），
                                比较 System1（能量）/ System2（软逻辑）/ 乘积 t-范数耦合 的 AUC
  E3 多通道情感融合          —— 单通道 vs 融合的留出准确率与对数似然
  E4 约束生成消融            —— 同一统计模型与语义引导下：
                                  neural            无符号掩码（纯统计解码）
                                  neural+filter     无掩码生成 → 验证器事后筛选
                                  coupled-decode    符号掩码内嵌解码
                                  coupled-harness   掩码解码 + 验证器 + 修复 + 能量重排（完整 harness）
                                比较硬约束通过率、诗性能量、流畅度（字均 log2 概率）、主题相关、多样性
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Sequence

from .coupling import JINTI, PERTURBATIONS, Perturber, SoftLogic, auc
from .distributional import clean_line, cosine, get_models, is_reserved, reserved_fold
from .features import FeatureExtractor

EVAL_PROMPTS = [
    ("七绝", "秋夜思乡"), ("五律", "春日山居"), ("七绝", "送别友人"), ("五绝", "江南雨景"),
    ("七律", "登高怀古"), ("五绝", "边塞征戍"), ("七绝", "梅花咏物"), ("五律", "月夜怀人"),
    ("七绝", "渔舟晚归"), ("五绝", "寒江独钓"), ("七律", "春日游园"), ("五律", "秋日田家"),
    ("七绝", "雪夜访友"), ("五绝", "竹林清风"), ("七绝", "长亭折柳"), ("五律", "山寺夜宿"),
]


def _round(x, n=4):
    return None if x is None else round(x, n)


def _logit(p: float) -> float:
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


# ══════════════════════════════════════════════════════════════════
# E2：双系统耦合
# ══════════════════════════════════════════════════════════════════

def dual_system_eval(harness, n: int = 300, seed: int = 4049) -> Dict:
    m = harness.models
    poems = harness.engine.poems
    fx = FeatureExtractor(m)
    sl = SoftLogic(m)
    jt = [p for p in poems if p.genre in JINTI and len(p.lines) in (4, 8)]
    jt = [p for p in jt if len({len(clean_line(x)) for x in p.lines}) == 1
          and len(clean_line(p.lines[0])) in (5, 7)]
    test = [p for p in jt if is_reserved(p.poem_id) and reserved_fold(p.poem_id) == 1]
    rng = random.Random(seed)
    rng.shuffle(test)
    test = test[:n]
    pool: Dict[int, List[str]] = {}
    for p in jt:
        if not is_reserved(p.poem_id):
            for ln in p.lines:
                s = clean_line(ln)
                pool.setdefault(len(s), []).append(s)
    pert = Perturber(m, pool, seed=seed)
    rows = []
    for i, p in enumerate(test):
        lines = [clean_line(x) for x in p.lines]
        samples = [(lines, 1, "real")]
        for j in range(2):
            kind = PERTURBATIONS[(i + 2 * j + 1) % len(PERTURBATIONS)]
            samples.append((pert.apply(lines, kind), 0, kind))
        for ls, y, kind in samples:
            perc = harness._perceive_light(ls)
            facts = harness._ground(_NullBoard(), "eval", ls, perc, None)
            s1 = m.energy.score(perc["features"])["poeticity"]
            s2 = sl.evaluate(facts)["satisfaction"]
            rows.append((s1, s2, y, kind))
    labels = [r[2] for r in rows]
    kinds = [r[3] for r in rows]

    def by_kind(scores):
        out = {}
        for kd in PERTURBATIONS:
            idx = [i for i, k in enumerate(kinds) if k in (kd, "real")]
            out[kd] = _round(auc([scores[i] for i in idx], [labels[i] for i in idx]))
        return out

    s1 = [r[0] for r in rows]
    s2 = [r[1] for r in rows]
    prod = [a * b for a, b in zip(s1, s2)]                      # 乘积 t-范数（模糊合取）
    luk = [max(0.0, a + b - 1.0) + 1e-6 * a for a, b in zip(s1, s2)]  # Łukasiewicz 合取（同分以 S1 破平）
    return {
        "n_poems": len(test), "n_samples": len(rows), "seed": seed,
        "auc": {"system1_energy": _round(auc(s1, labels)),
                "system2_soft_logic": _round(auc(s2, labels)),
                "coupled_product_tnorm": _round(auc(prod, labels)),
                "coupled_lukasiewicz_tnorm": _round(auc(luk, labels))},
        "auc_by_perturbation": {"system1_energy": by_kind(s1), "system2_soft_logic": by_kind(s2),
                                "coupled_product_tnorm": by_kind(prod)},
        "protocol": "预留集 fold1（能量模型训练只用 fold0）上以新种子重造扰动；"
                    "System2 为手写+统计诱导软规则的满足度，未经任何拟合；"
                    "耦合为无参数的模糊合取，不在测试集上调权。",
    }


class _NullBoard:
    def add(self, *a, **k):
        return None


# ══════════════════════════════════════════════════════════════════
# E4：约束生成消融
# ══════════════════════════════════════════════════════════════════

def _poem_metrics(harness, lines: Sequence[str], program: Dict, theme_vec) -> Dict:
    from .verifiers import run_stack
    m = harness.models
    vs = run_stack(lines, program, harness.engine.poems, harness.engine)
    vd = {v.name: v.passed for v in vs}
    feats = harness.fx.extract(lines)["features"]
    poet = m.energy.score(feats)["poeticity"] if m.energy else None
    tot, n = 0.0, 0
    for s in lines:
        lp, su = m.lm.logprob_line(clean_line(s))
        tot += lp / math.log(2)
        n += len(su)
    rel = cosine(m.sem.text_vector("".join(lines)), theme_vec) if theme_vec else None
    return {"hard_pass": all(vd.values()), "prosody": vd.get("prosody"), "rhyme": vd.get("rhyme"),
            "originality": vd.get("originality"), "form": vd.get("form"),
            "poeticity": poet, "log2p_per_char": tot / max(1, n), "theme_relevance": rel}


def _distinct2(poems: List[List[str]]) -> float:
    grams, total = set(), 0
    for ls in poems:
        for s in ls:
            for i in range(len(s) - 1):
                grams.add(s[i:i + 2])
                total += 1
    return len(grams) / total if total else 0.0


def generation_ablation(harness, n_gen: int = 12, filter_pool: int = 16) -> Dict:
    from .verifiers import compile_program
    dec = harness.decoder
    m = harness.models
    prompts = EVAL_PROMPTS[:max(1, n_gen)]
    systems = ("neural", "neural+filter", "coupled-decode", "coupled-harness")
    rows: Dict[str, List[Dict]] = {k: [] for k in systems}
    poems_out: Dict[str, List[List[str]]] = {k: [] for k in systems}
    timing = {k: 0.0 for k in systems}
    cand_stats = {"hard_pass": 0, "prosody": 0, "rhyme": 0, "originality": 0}
    cand_stats_n = [0]
    examples = []
    for genre, theme in prompts:
        theme_vec = m.sem.text_vector(theme)
        # 约束解码
        t = time.time()
        g = dec.generate(genre, theme, poem_beam=harness.config.poem_beam,
                         line_beam=harness.config.line_beam)
        timing["coupled-decode"] += time.time() - t
        program = g["program"]
        # 无约束解码（同韵部/起式程序只用于事后验证）
        t = time.time()
        u = dec.generate(genre, theme, rhyme_char="", qishi=program["qishi"],
                         poem_beam=filter_pool, line_beam=harness.config.line_beam,
                         constrained=False)
        timing["neural"] += time.time() - t
        prog_u = compile_program(genre, program["qishi"], g["rhyme_bu"])
        # 完整 harness
        t = time.time()
        h = harness.compose(genre, theme)
        timing["coupled-harness"] += time.time() - t
        cand_u = [c["lines"] for c in u["candidates"]]
        cand_g = [c["lines"] for c in g["candidates"]]
        if cand_u:
            r = _poem_metrics(harness, cand_u[0], prog_u, theme_vec)
            rows["neural"].append(r)
            poems_out["neural"].append(cand_u[0])
            # 生成-再筛选：无约束候选里取首个过硬约束者（均不过则取首个）
            pick = None
            for ls in cand_u:
                mu = _poem_metrics(harness, ls, prog_u, theme_vec)
                for key in cand_stats:
                    cand_stats[key] += 1 if mu.get(key) else 0
                cand_stats_n[0] += 1
                if mu["hard_pass"] and pick is None:
                    pick = ls
            pick = pick or cand_u[0]
            rows["neural+filter"].append(_poem_metrics(harness, pick, prog_u, theme_vec))
            poems_out["neural+filter"].append(pick)
        if cand_g:
            rows["coupled-decode"].append(_poem_metrics(harness, cand_g[0], program, theme_vec))
            poems_out["coupled-decode"].append(cand_g[0])
        if h.get("poem"):
            rows["coupled-harness"].append(_poem_metrics(harness, h["poem"], h["program"], theme_vec))
            poems_out["coupled-harness"].append(h["poem"])
        if len(examples) < 4:
            examples.append({"genre": genre, "theme": theme,
                             "neural": cand_u[0] if cand_u else None,
                             "coupled_harness": h.get("poem")})
    timing["neural+filter"] = timing["neural"]  # 一次集束同时产出 top-1 与筛选池

    def agg(rs: List[Dict], key: str):
        vals = [r[key] for r in rs if r.get(key) is not None]
        if not vals:
            return None
        if isinstance(vals[0], bool):
            return _round(sum(vals) / len(vals))
        return _round(sum(vals) / len(vals))

    table = {}
    for k in systems:
        rs = rows[k]
        table[k] = {"n": len(rs),
                    "hard_pass_rate": agg(rs, "hard_pass"),
                    "prosody_pass": agg(rs, "prosody"), "rhyme_pass": agg(rs, "rhyme"),
                    "originality_pass": agg(rs, "originality"),
                    "mean_poeticity": agg(rs, "poeticity"),
                    "log2p_per_char": agg(rs, "log2p_per_char"),
                    "theme_relevance": agg(rs, "theme_relevance"),
                    "distinct_2": _round(_distinct2(poems_out[k])),
                    "sec_per_poem": _round(timing[k] / max(1, len(prompts)), 3)}
    n_c = max(1, cand_stats_n[0])
    unconstrained_candidates = {"n": cand_stats_n[0],
                                **{f"{k}_rate": _round(v / n_c) for k, v in cand_stats.items()}}
    return {"n_prompts": len(prompts), "filter_pool": filter_pool, "systems": table,
            "unconstrained_candidate_pass_rates": unconstrained_candidates, "examples": examples,
            "protocol": "同一 KN 语言模型 + PPMI 语义引导 + 位置先验；neural 去掉全部符号硬掩码；"
                        "neural+filter 在 filter_pool 个无约束候选中取首个过硬约束者；"
                        "硬约束 = 字数句数 + 严格位平仄（含三平尾/孤平） + 平水韵同部平声不重韵 + 无连续 5 字同古人成句。"
                        "注意：诗性能量含符号特征，对约束解码并非独立证据，应与通过率、流畅度、多样性合读。"}


# ══════════════════════════════════════════════════════════════════
# 总入口
# ══════════════════════════════════════════════════════════════════

def run_nesy_eval(engine=None, n_gen: int = 12, n_dual: int = 300) -> Dict:
    from .harness import HarnessConfig, NeSyHarness
    t0 = time.time()
    if engine is None:
        from ..apps.engine import get_engine
        engine = get_engine()
    models = get_models(engine.poems)
    harness = NeSyHarness(engine, models, config=HarnessConfig(use_llm=False))
    summ = models.summary()
    energy = summ.get("energy") or {}
    abl = energy.get("ablation") or {}
    rep = {
        "model_version": models.meta.get("version"),
        "split": models.meta.get("split"),
        "E1_energy_ablation": {
            "auc_heldout": {k: v.get("auc") for k, v in abl.items()},
            "auc_by_perturbation_coupled": (abl.get("coupled_all") or {}).get("auc_by_perturbation"),
            "n_train": energy.get("n_train"), "n_test": energy.get("n_test"),
            "top_weights": dict(list((energy.get("weights") or {}).items())[:8]),
            "protocol": energy.get("protocol"),
        },
        "E2_dual_system": dual_system_eval(harness, n=n_dual),
        "E3_emotion_fusion": summ.get("emotion_fusion"),
        "E4_generation_ablation": generation_ablation(harness, n_gen=n_gen),
        "style_attribution_heldout": (summ.get("style") or {}).get("heldout"),
        "sound_emotion_significant": (summ.get("sound_emotion") or {}).get("significant"),
    }
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    return rep
