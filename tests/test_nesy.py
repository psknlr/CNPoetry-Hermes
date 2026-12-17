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


class TestNeSyIntegrations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _harness()
        from hermes_poetry.agent.tools import ToolRegistry
        cls.reg = ToolRegistry()

    def test_tools_registered(self):
        names = self.reg.names()
        for t in ("poetry_nesy_analyze", "poetry_nesy_compose", "poetry_nesy_critique", "poetry_nesy_char"):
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


if __name__ == "__main__":
    unittest.main()
