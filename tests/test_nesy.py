"""神经-符号耦合：集成层（需已生成资产与 NeSy 模型；缺失时跳过，测试绝不代跑训练）。"""
import os as _os
import unittest as _ut
if _os.environ.get("HERMES_TEST_FAST") == "1":
    raise _ut.SkipTest("fast mode：跳过需装载语料/规则库的测试（HERMES_TEST_FAST=1）")

import unittest


def _harness():
    from tests._common import require_assets
    require_assets()
    from hermes_poetry.nesy.distributional import NesyModels, corpus_fingerprint, set_models
    m = NesyModels.load(corpus_fingerprint())
    if m is None:
        raise unittest.SkipTest("NeSy 模型未训练或与语料指纹不符：请运行 "
                                "`python3 -m hermes_poetry nesy-train`（或完整 pipeline）")
    set_models(m)
    from hermes_poetry.apps.engine import get_engine
    from hermes_poetry.nesy.harness import HarnessConfig, NeSyHarness
    return NeSyHarness(get_engine(), m, config=HarnessConfig(use_llm=False))


class TestNeSyModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = _harness()
        cls.m = cls.h.models

    def test_reserved_split_recorded(self):
        meta = self.m.meta
        self.assertGreater(meta["n_reserved_poems"], 0)
        self.assertEqual(meta["n_train_poems"] + meta["n_reserved_poems"], meta["n_poems"])

    def test_energy_coupling_beats_single_paradigm(self):
        ab = self.m.energy.report["ablation"]
        coupled = ab["coupled_all"]["auc"]
        self.assertGreaterEqual(coupled, 0.75)
        self.assertGreater(coupled, ab["subsymbolic_only"]["auc"])
        self.assertGreaterEqual(coupled + 1e-9, ab["symbolic_only"]["auc"])

    def test_emotion_fusion_beats_single_channels(self):
        acc = self.m.emotion_fusion.report["heldout_accuracy"]
        fused = acc["fused"]["accuracy"]
        for ch in ("imagery_only", "sound_only", "semantic_only"):
            self.assertGreater(fused, acc[ch]["accuracy"])
        self.assertGreater(fused, self.m.emotion_fusion.report["majority_baseline"])

    def test_style_heldout(self):
        self.assertGreater(self.m.style.heldout["accuracy"], 0.6)

    def test_semantic_neighbors_sensible(self):
        nb = [c for c, _ in self.m.sem.neighbors("舟", 8)]
        self.assertTrue({"船", "棹", "帆", "楫", "扁"} & set(nb), nb)


class TestNeSyHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = _harness()

    def test_analyze_verified_and_deterministic(self):
        r1 = self.h.analyze("《登鹳雀楼》@王之涣")
        self.assertTrue(r1["verification"]["passed"], r1["verification"])
        self.assertIn("CNP_", r1["narrative"])
        for tag in ("【音韵", "【语言", "【文体", "【耦合裁决】"):
            self.assertIn(tag, r1["narrative"])
        stages = [e["stage"] for e in r1["harness"]["events"]]
        self.assertEqual(stages[0], "perceive")
        self.assertIn("verify", stages)
        r2 = self.h.analyze("《登鹳雀楼》@王之涣")
        self.assertEqual(r1["harness"]["trace_digest"], r2["harness"]["trace_digest"])
        self.assertTrue(r1["coupling"]["dual_process"]["in_domain"])

    def test_ambiguous_ref_passes_through(self):
        r = self.h.analyze("《静夜思》@李白")
        self.assertEqual(r.get("error", {}).get("code"), "POEM_AMBIGUOUS")

    def test_ci_marked_out_of_domain(self):
        r = self.h.analyze("《声声慢》@李清照")
        if r.get("error"):
            self.skipTest("语料中未唯一解析《声声慢》")
        self.assertFalse(r["coupling"]["dual_process"]["in_domain"])
        self.assertIn("非近体形制：能量模型越域", r["metacognition"]["uncertainty_flags"])

    def test_compose_passes_hard_verifiers(self):
        r = self.h.compose("七绝", "秋夜思乡", ["月", "雁"])
        self.assertIn("今人拟作", r["declaration"])
        self.assertTrue(r["best"]["hard_pass"])
        self.assertEqual(len(r["poem"]), 4)
        self.assertTrue(all(len(s) == 7 for s in r["poem"]))
        names = {v["name"]: v["passed"] for v in r["best"]["verdicts"]}
        self.assertTrue(names["originality"] and names["rhyme"] and names["prosody"])

    def test_compose_wulv(self):
        r = self.h.compose("五律", "山居", ["山"])
        self.assertTrue(r["best"]["hard_pass"])
        self.assertEqual(len(r["poem"]), 8)

    def test_critique_never_rewrites_draft(self):
        draft = ["春风吹绿江南岸", "明月何时照我还", "故人一别三千里", "独上高楼望远山"]
        r = self.h.critique(list(draft))
        self.assertEqual(r["lines"], draft)
        self.assertIn("不改动原稿", r["declaration"])
        self.assertIn("失粘", [i["rule"] for i in r["rule_screening"]["issues"]])
        orig = {v["name"]: v["passed"] for v in r["verdicts"]}["originality"]
        self.assertFalse(orig)  # 首句为王安石成句，原创性验证必须抓到

    def test_char_profile(self):
        r = self.h.char_profile("月")
        self.assertEqual(r["phonetic"]["readings"][0]["tone4"], "入")
        self.assertTrue(r["semantic"]["neighbors"])

    def test_unconstrained_baseline_fails_constraints(self):
        from hermes_poetry.nesy.verifiers import hard_pass, run_stack
        g = self.h.decoder.generate("五绝", "江南雨景", constrained=False, poem_beam=2)
        prog = g["program"]
        passes = [hard_pass(run_stack(c["lines"], prog, self.h.engine.poems)) for c in g["candidates"]]
        self.assertFalse(all(passes))


class _FakeLLM:
    """确定性的「大模型」替身：读 OPRO 元提示里的历史轨迹，交叉高分与低分方案的半篇作为修订候选。"""
    available = True
    backend = "fake"

    def __init__(self, bad: bool = False):
        self.bad = bad
        self.tasks = []

    def chat(self, messages, json_mode=False, task=None, **kw):
        import json as _json
        import re as _re

        class Res:
            pass
        self.tasks.append(task)
        res = Res()
        prompt = messages[-1]["content"]
        if self.bad:   # 句字数错误：无法修复，用于触发信任降级
            res.content = _json.dumps({"candidates": [{"lines": ["太短"] * 4, "rationale": "坏"}]})
            return res
        if task != "nesy_optimize":
            res.content = "（无初稿）"
            return res
        hist = [ln.strip().split("／") for ln in prompt.split("\n") if "／" in ln and ln.startswith("  ")]
        cands = []
        if len(hist) >= 2:
            hi, lo = hist[-1], hist[0]
            h = len(hi) // 2
            cands = [{"lines": hi[:h] + lo[h:], "rationale": "保留高分前半"},
                     {"lines": lo[:h] + hi[h:], "rationale": "保留高分后半"}]
        res.content = _json.dumps({"candidates": cands}, ensure_ascii=False)
        return res

    def synthesize(self, *a, **k):
        return ""


class TestIterativeOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = _harness()

    def _cfg(self, **kw):
        from hermes_poetry.nesy.optimizer import OptimizerConfig
        base = dict(max_rounds=3, use_llm=False)
        base.update(kw)
        return OptimizerConfig(**base)

    def test_compose_mode_improves_monotonically_and_stays_feasible(self):
        from hermes_poetry.nesy.verifiers import hard_pass, run_stack
        r = self.h.optimize("七绝", "秋夜思乡", config=self._cfg())
        self.assertIn("今人拟作", r["declaration"])
        self.assertEqual(r["mode"], "compose")
        self.assertTrue(r["best"]["feasible"])
        self.assertTrue(hard_pass(run_stack(r["best"]["lines"], r["program"], self.h.engine.poems,
                                            self.h.engine)))
        self.assertGreaterEqual(r["best"]["fitness"] + 1e-9, r["initial"]["fitness"])
        bests = [row["best_fitness"] for row in r["trajectory"]]
        self.assertEqual(bests, sorted(bests))          # 精英保留：最优分不倒退
        self.assertEqual(r["lineage"][0]["op"], "init")
        self.assertIn("optimize", [e["stage"] for e in r["harness"]["events"]])
        self.assertIn("goodhart", r)
        self.assertIsNotNone(r["guard_floor"])
        self.assertGreaterEqual(r["best"]["scores"]["poeticity"] + 1e-9, r["guard_floor"] - 0.05)

    def test_deterministic_offline(self):
        a = self.h.optimize("五绝", "江南雨景", config=self._cfg(max_rounds=2))
        b = self.h.optimize("五绝", "江南雨景", config=self._cfg(max_rounds=2))
        self.assertEqual(a["best"]["lines"], b["best"]["lines"])
        self.assertEqual(a["harness"]["trace_digest"], b["harness"]["trace_digest"])

    def test_polish_respects_budget_and_never_mutates_draft(self):
        draft = ["秋风萧瑟夜难眠", "独坐寒窗对月圆", "万里乡关何处是", "一灯孤影到天边"]
        keep = list(draft)
        r = self.h.optimize(draft=draft, config=self._cfg(max_edit_ratio=0.2))
        self.assertEqual(draft, keep)
        self.assertEqual(r["draft"], keep)
        self.assertEqual(r["mode"], "polish")
        self.assertIn("原稿不被改动", r["declaration"])
        self.assertFalse(r["initial"]["feasible"])     # 第三句含崔颢成句「乡关何处是」
        self.assertTrue(r["best"]["feasible"])
        changed = sum(1 for a, b in zip("".join(keep), "".join(r["best"]["lines"])) if a != b)
        self.assertLessEqual(changed / 28, 0.2 + 1e-9)
        self.assertTrue(r["diff"])

    def test_polish_rejects_unsupported_forms(self):
        e = self.h.optimize("七律", draft=["秋风萧瑟夜难眠", "独坐寒窗对月圆", "万里乡关何处是", "一灯孤影到天边"])
        self.assertEqual(e["error"]["code"], "FORM_MISMATCH")
        e = self.h.optimize(draft=["寻寻觅觅", "冷冷清清", "凄凄惨惨戚戚"])
        self.assertEqual(e["error"]["code"], "NOT_JINTI")

    def _llm_harness(self, client):
        from hermes_poetry.nesy.harness import HarnessConfig, NeSyHarness
        return NeSyHarness(self.h.engine, self.h.models, client=client, config=HarnessConfig())

    def test_llm_reviser_in_the_loop(self):
        fake = _FakeLLM()
        r = self._llm_harness(fake).optimize("七绝", "送别友人", config=self._cfg(max_llm_calls=3, use_llm=None))
        self.assertEqual(r["llm"]["name"], "llm:fake")
        self.assertLessEqual(r["llm"]["calls"], 3)
        self.assertIn("nesy_compose", fake.tasks)        # 初始种群的大模型初稿
        self.assertIn("nesy_optimize", fake.tasks)       # OPRO 式修订
        self.assertGreater(r["llm"]["proposed"], 0)
        self.assertTrue(r["best"]["feasible"])          # 大模型候选同样须过验证器守门

    def test_llm_trust_downgrade(self):
        r = self._llm_harness(_FakeLLM(bad=True)).optimize(
            "七绝", "送别友人", config=self._cfg(max_rounds=4, patience=10, max_llm_calls=6, use_llm=None))
        self.assertEqual(r["llm"]["feasible_after_repair"], 0)
        self.assertEqual(r["llm"]["calls"], 2)          # 初稿 1 次 + 第 1 轮 1 次后降级
        self.assertIn("信任降级", r["llm_downgrade"])
        self.assertTrue(r["best"]["feasible"])          # 降级后本地修订器照常工作

    def test_on_stagnation_policy_only_escalates_when_stuck(self):
        r = self._llm_harness(_FakeLLM()).optimize(
            "五绝", "边塞征戍", config=self._cfg(max_rounds=6, patience=1, llm_policy="on_stagnation",
                                             max_llm_calls=4, use_llm=None))
        init_calls = r["trajectory"][0]["llm_calls"]
        if not r["escalated"]:
            self.assertTrue(all(row["llm_calls"] == init_calls for row in r["trajectory"]))
        else:
            self.assertTrue(any(row.get("event") for row in r["trajectory"]))


class TestNeSyIntegrations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _harness()
        from hermes_poetry.agent.tools import ToolRegistry
        cls.reg = ToolRegistry()

    def test_tools_registered(self):
        names = self.reg.names()
        for t in ("poetry_nesy_analyze", "poetry_nesy_compose", "poetry_nesy_critique", "poetry_nesy_char",
                  "poetry_nesy_optimize"):
            self.assertIn(t, names)

    def test_tool_compact_payload(self):
        r = self.reg.call("poetry_nesy_analyze", {"poem_ref": "《春望》@杜甫"})
        self.assertEqual(r.get("nesy"), "analyze")
        self.assertTrue(r["verification_passed"])
        self.assertIn("trace_digest", r["harness_trace"])

    def test_agent_routes_compose(self):
        from hermes_poetry.agent.agent import PoetryAgent
        res = PoetryAgent(registry=self.reg).ask("请写一首关于秋夜思乡的七绝")
        self.assertIn("poetry_nesy_compose", [t["tool"] for t in res["tool_trace"]])
        self.assertIn("今人拟作", res["answer"])

    def test_optimize_tool_and_agent_route(self):
        r = self.reg.call("poetry_nesy_optimize", {"genre": "五绝", "theme": "江南雨景", "rounds": 2})
        self.assertEqual(r.get("nesy"), "optimize")
        self.assertTrue(r["feasible"])
        self.assertIn("trace_digest", r["harness_trace"])
        from hermes_poetry.agent.agent import PoetryAgent
        res = PoetryAgent(registry=self.reg).ask(
            "帮我润色这首：秋风萧瑟夜难眠，独坐寒窗对月圆。万里乡关何处是，一灯孤影到天边。")
        self.assertIn("poetry_nesy_optimize", [t["tool"] for t in res["tool_trace"]])
        self.assertIn("润色声明", res["answer"])

    def test_council_dispatches_nesy_specialist(self):
        from hermes_poetry.agent.council import Council
        res = Council(registry=self.reg).deliberate("《春望》@杜甫的音韵与诗性")
        agents = [m["agent"] for m in res["timeline"]]
        self.assertIn("NeSyAnalyst", agents)

    def test_service_routes(self):
        from hermes_poetry.server.service import ServiceContext
        svc = ServiceContext()
        self.assertTrue(svc.nesy_analyze({"poem_ref": "《春望》@杜甫"})["verification"]["passed"])
        self.assertEqual(svc.nesy_critique({"lines": []})["error"]["code"], "EMPTY_DRAFT")
        self.assertIn("energy", svc.nesy_models())
        r = svc.nesy_optimize({"lines": ["秋风萧瑟夜难眠", "独坐寒窗对月圆", "万里乡关何处是", "一灯孤影到天边"],
                               "rounds": 1})
        self.assertEqual(r["mode"], "polish")
        self.assertEqual(r["config"]["max_rounds"], 1)


if __name__ == "__main__":
    unittest.main()
