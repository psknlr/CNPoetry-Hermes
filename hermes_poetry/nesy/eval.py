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
  E5 迭代优化                —— 创作：单次 harness / 同评测预算多采样取优（best-of-N）/ 迭代优化
                                及其消融（无文本梯度、无自适应、无护栏），统一用「中立评审」（无护栏）
                                与不参与优化的旁证裁判打分；润色：无约束草稿 → 单次符号修复 vs 迭代润色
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

# ══════════════════════════════════════════════════════════════════
# E5 迭代优化：是否真比「单次生成」与「同预算多采样取优」好？
# ══════════════════════════════════════════════════════════════════

def _mean(xs) -> float:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def optimization_eval(harness, n_prompts: int = 8, n_polish: int = 8, match_cap: int = 96) -> Dict:
    from .optimizer import Objective, OptimizerConfig
    dec = harness.decoder
    variants = {
        "opt_full": OptimizerConfig(use_llm=False),
        "opt_unguided": OptimizerConfig(use_llm=False, feedback_guided=False),
        "opt_static": OptimizerConfig(use_llm=False, adaptive=False),
        "opt_no_guard": OptimizerConfig(use_llm=False, guard_poeticity=None),
    }
    systems = ["single_shot", "rerank_init", "best_of_n", *variants]
    rows: Dict[str, List[Dict]] = {k: [] for k in systems}
    examples = []
    for genre, theme in EVAL_PROMPTS[:n_prompts]:
        t = time.time()
        comp = harness.compose(genre, theme)
        t_single = time.time() - t
        if not comp.get("poem"):
            continue
        program, kws = comp["program"], comp["keywords"]
        neutral = Objective(harness, program, theme, kws)   # 中立评审：同权重、无护栏

        def score(lines, n_evals, sec):
            ev = neutral.evaluate(lines)
            out = {"lines": list(ev.lines), "fitness": ev.fitness, "feasible": ev.feasible,
                   "n_evals": n_evals, "sec": round(sec, 2)}
            out.update({f"s_{k}": v for k, v in ev.scores.items()})
            out.update(neutral.judges(ev.lines))
            return out

        rows["single_shot"].append(score(comp["poem"], comp["n_candidates"], t_single))
        res = {}
        for name, cfg in variants.items():
            t = time.time()
            r = harness.optimize(genre, theme, kws, config=cfg)
            res[name] = r
            rows[name].append(score(r["best"]["lines"], r["n_evaluations"], time.time() - t))
        full = res["opt_full"]
        rows["rerank_init"].append(score(full["initial"]["lines"], len(full["trajectory"][:1]) and
                                         full["trajectory"][0]["n_evals"], 0.0))
        n_match = min(match_cap, full["n_evaluations"])
        t = time.time()
        gen = dec.generate(genre, theme, kws, poem_beam=n_match, line_beam=harness.config.line_beam)
        cands = [c["lines"] for c in gen["candidates"]] or [comp["poem"]]
        pick = min(cands, key=lambda ls: neutral.evaluate(ls).key())
        rows["best_of_n"].append(score(pick, len(cands), time.time() - t))
        examples.append({"prompt": f"{genre}·{theme}", "single_shot": comp["poem"],
                         "best_of_n": pick, "opt_full": full["best"]["lines"],
                         "lineage": [f"R{x['round']}·{x['op_cn']}：{x['change']}" for x in full["lineage"]
                                     if x["change"]][:6]})
    keys = ["fitness", "s_poeticity", "s_soft_logic", "s_theme", "s_typicality", "s_novelty",
            "classicality", "copy4_rate", "coherence", "n_evals", "sec"]
    table = {}
    for k in systems:
        rs = rows[k]
        if not rs:
            continue
        table[k] = {"n": len(rs), "hard_pass": _mean([1.0 if r["feasible"] else 0.0 for r in rs]),
                    **{m: _mean([r.get(m) for r in rs]) for m in keys},
                    "distinct2": round(_distinct2([r["lines"] for r in rs]), 4)}

    def wtl(a: str, b: str) -> Dict:
        w = t_ = l_ = 0
        for x, y in zip(rows[a], rows[b]):
            if abs(x["fitness"] - y["fitness"]) < 1e-4:
                t_ += 1
            elif x["fitness"] > y["fitness"]:
                w += 1
            else:
                l_ += 1
        return {"win": w, "tie": t_, "loss": l_}

    paired = {f"opt_full_vs_{b}": wtl("opt_full", b)
              for b in ("single_shot", "rerank_init", "best_of_n", "opt_unguided", "opt_static", "opt_no_guard")}
    return {"creation": {"n_prompts": len(rows["single_shot"]), "systems": table, "paired_fitness": paired,
                         "examples": examples[:4],
                         "protocol": ("所有系统用同一「中立评审」打分（与优化器同权重，但不含护栏惩罚）；"
                                      "best_of_n 的候选数 = opt_full 的评测次数（上限 "
                                      f"{match_cap}），即同评测预算；rerank_init = 初始种群按评审重排（第 0 轮）；"
                                      "旁证裁判 classicality / copy4_rate / coherence 不参与任何系统的选择。"
                                      "大模型修订器在本环境无真实后端，未纳入数值评测。")},
            "polish": polish_eval(harness, n_polish)}


def polish_eval(harness, n: int = 8) -> Dict:
    """润色：无符号掩码的纯统计草稿（98% 不合律）→ 单次符号修复 vs 迭代润色（同一改动预算）。"""
    from .optimizer import Objective, OptimizerConfig
    from .verifiers import run_stack
    dec = harness.decoder
    rows, skipped = [], 0
    for genre, theme in EVAL_PROMPTS[n_prompts_offset(n):][:n]:
        gen = dec.generate(genre, theme, poem_beam=1, constrained=False)
        if not gen["candidates"]:
            skipped += 1
            continue
        draft = gen["candidates"][0]["lines"]
        cfg = OptimizerConfig(use_llm=False)
        r = harness.optimize(draft=draft, config=cfg)
        if r.get("error"):
            skipped += 1
            continue
        program = r["program"]
        obj = Objective(harness, program, "".join(draft), [], reference=draft,
                        max_edit_ratio=cfg.max_edit_ratio)
        d_ev = obj.evaluate(draft)
        fixed = list(draft)
        for _ in range(harness.config.max_repair_rounds):
            vs = run_stack(fixed, program, harness.engine.poems, None)
            fixed, reps = harness._repair(fixed, program, vs, program["rhyme_bu"])
            if not reps:
                break
        f_ev = obj.evaluate(fixed)
        o_ev = obj.evaluate(r["best"]["lines"])
        rows.append({"prompt": f"{genre}·{theme}", "draft": draft,
                     "draft_feasible": d_ev.feasible, "repair_feasible": f_ev.feasible,
                     "opt_feasible": o_ev.feasible, "draft_fitness": d_ev.fitness,
                     "repair_fitness": f_ev.fitness, "opt_fitness": o_ev.fitness,
                     "repair_edit": obj.edit_ratio(fixed), "opt_edit": obj.edit_ratio(o_ev.lines),
                     "opt": o_ev.lines, "repair": fixed, "_repair_verdicts": f_ev.verdicts})
    agg = {}
    for k in ("draft_feasible", "repair_feasible", "opt_feasible"):
        agg[k] = _mean([1.0 if x[k] else 0.0 for x in rows])
    for k in ("draft_fitness", "repair_fitness", "opt_fitness", "repair_edit", "opt_edit"):
        agg[k] = _mean([x[k] for x in rows])
    agg["opt_edit_when_feasible"] = _mean([x["opt_edit"] for x in rows if x["opt_feasible"]])
    agg["repair_left_originality"] = _mean([1.0 if any(
        v.name == "originality" and not v.passed for v in x.pop("_repair_verdicts")) else 0.0 for x in rows])
    return {"n": len(rows), "skipped": skipped, "aggregate": agg, "examples": rows[:3],
            "protocol": ("草稿 = 无符号掩码的统计解码输出；单次修复 = 诊稿同款「符号诊断→统计最小编辑」"
                         "（不受改动预算约束）；迭代润色 = 改动比例 ≤35% 为硬约束、忠实度为软目标。"
                         "合律 = 格律/押韵/原创性硬约束全过（迭代润色还须满足改动预算）。")}


def n_prompts_offset(n: int) -> int:
    """润色评测取与创作评测不重叠的提示（后半段）。"""
    return max(0, len(EVAL_PROMPTS) - n)


def run_nesy_eval(engine=None, n_gen: int = 12, n_dual: int = 300, n_opt: int = 8) -> Dict:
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
        "E5_iterative_optimization": (optimization_eval(harness, n_prompts=n_opt, n_polish=n_opt)
                                      if n_opt > 0 else None),
        "style_attribution_heldout": (summ.get("style") or {}).get("heldout"),
        "sound_emotion_significant": (summ.get("sound_emotion") or {}).get("significant"),
    }
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    return rep
