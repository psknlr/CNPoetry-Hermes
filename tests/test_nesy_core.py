"""神经-符号耦合：单元层（不加载语料/规则资产，只用随仓库分发的《广韵》音系表与微语料）。"""
import math
import unittest

from hermes_poetry.nesy.coupling import (_solve, auc, fit_logistic, js_divergence, l_and,
                                         l_implies)
from hermes_poetry.nesy.distributional import CharLM, is_reserved, reserved_fold
from hermes_poetry.nesy.features import CHANNELS, FEATURE_NAMES, FEATURES
from hermes_poetry.nesy.harness import Blackboard, EventLog
from hermes_poetry.nesy.phonetic import get_phonetic
from hermes_poetry.nesy.verifiers import (compile_program, hard_pass, strict_positions,
                                          verify_form, verify_prosody, verify_rhyme)


class TestPhoneticChannel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ph = get_phonetic()

    def test_guangyun_coverage(self):
        self.assertTrue(self.ph.ready)
        self.assertTrue(self.ph.readings("东"))

    def test_entering_tone_coda(self):
        # 「月」：疑母 山摄 入声 -t
        r = self.ph.readings("月")[0]
        self.assertEqual(r["tone4"], "入")
        self.assertEqual(r["coda_class"], "入声")
        self.assertEqual(r["she"], "山")

    def test_nasal_vs_open_coda(self):
        self.assertEqual(self.ph.readings("山")[0]["coda_class"], "阳声")
        self.assertEqual(self.ph.readings("愁")[0]["coda_class"], "阴声")

    def test_pair_relations(self):
        # 双声：同声纽；叠韵：同韵；叠字
        self.assertIn("叠字", self.ph.pair_relations("萧", "萧"))
        self.assertIn("双声", self.ph.pair_relations("凄", "惨"))
        self.assertIn("叠韵", self.ph.pair_relations("徘", "徊"))

    def test_poem_profile_shapes(self):
        p = self.ph.poem_profile(["白日依山尽", "黄河入海流", "欲穷千里目", "更上一层楼"])
        self.assertAlmostEqual(sum(p["tone4_distribution"].values()), 1.0, places=2)
        self.assertEqual(p["rhyme_feet"]["feet"], ["流", "楼"])


class TestCharLM(unittest.TestCase):
    LINES = ["白日依山尽", "黄河入海流", "欲穷千里目", "更上一层楼",
             "床前明月光", "疑是地上霜", "举头望明月", "低头思故乡",
             "春眠不觉晓", "处处闻啼鸟", "夜来风雨声", "花落知多少"] * 3

    @classmethod
    def setUpClass(cls):
        cls.lm = CharLM().fit(cls.LINES)

    def test_distribution_normalizes(self):
        # Kneser-Ney 插值后 P(·|u,v) 在字表 + 句尾上应归一
        total = sum(self.lm.prob(w, "明", "月") for w in list(self.lm.vocab) + [self.lm.EOS])
        self.assertAlmostEqual(total, 1.0, places=3)

    def test_seen_line_beats_shuffle(self):
        a, _ = self.lm.logprob_line("床前明月光")
        b, _ = self.lm.logprob_line("光月明前床")
        self.assertGreater(a, b)

    def test_surprisal_length(self):
        _, su = self.lm.logprob_line("白日依山尽")
        self.assertEqual(len(su), 5)


class TestLearningPrimitives(unittest.TestCase):
    def test_solve(self):
        x = _solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])
        self.assertAlmostEqual(x[0], 0.8, places=6)
        self.assertAlmostEqual(x[1], 1.4, places=6)

    def test_auc_known(self):
        self.assertEqual(auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
        self.assertEqual(auc([0.5, 0.5], [1, 0]), 0.5)

    def test_logistic_separates(self):
        X = [[1.0, x] for x in (-3, -2, -1, 1, 2, 3)]
        y = [0, 0, 0, 1, 1, 1]
        w = fit_logistic(X, y, l2=0.1)
        self.assertGreater(w[1], 0)
        s = [w[0] + w[1] * r[1] for r in X]
        self.assertEqual(auc(s, y), 1.0)


class TestSoftLogic(unittest.TestCase):
    def test_lukasiewicz(self):
        self.assertEqual(l_and(1.0, 1.0), 1.0)
        self.assertEqual(l_and(0.6, 0.5), max(0.0, 0.6 + 0.5 - 1.0))
        self.assertEqual(l_implies(0.2, 0.9), 1.0)
        self.assertAlmostEqual(l_implies(0.9, 0.2), 0.3)

    def test_js_divergence(self):
        p = {"a": 0.5, "b": 0.5}
        self.assertAlmostEqual(js_divergence(p, p), 0.0, places=6)
        q = {"a": 0.9, "b": 0.1}
        self.assertAlmostEqual(js_divergence(p, q), js_divergence(q, p), places=9)
        self.assertGreater(js_divergence(p, q), 0)


class TestConstraintProgram(unittest.TestCase):
    def test_qijue_zeqi_ruyun(self):
        prog = compile_program("七绝", "仄起入韵", "阳")
        self.assertEqual((prog["char_n"], prog["n_lines"]), (7, 4))
        self.assertEqual([s["rhyme"] for s in prog["lines"]], [True, True, False, True])
        self.assertEqual(strict_positions(7), [1, 3, 5, 6])
        for spec in prog["lines"]:
            self.assertEqual(len(spec["template"]), 7)
            self.assertEqual(len(spec["marks"]), 7)

    def test_anti_three_level_tail(self):
        # 平收句的倒数第三字必须进入严格位（防三平尾）
        prog = compile_program("五律", "平起入韵", "东")
        for spec in prog["lines"]:
            t = spec["template"]
            if t[-1] == "平" and t[-2] == "平":
                self.assertIn(len(t) - 3, spec["strict"])

    def test_verifiers_on_regulated_quatrain(self):
        # 王之涣《登鹳雀楼》：仄起不入韵五绝，尤部
        lines = ["白日依山尽", "黄河入海流", "欲穷千里目", "更上一层楼"]
        prog = compile_program("五绝", "仄起不入韵", "尤")
        self.assertTrue(verify_form(lines, prog).passed)
        self.assertTrue(verify_rhyme(lines, prog).passed)
        self.assertTrue(verify_prosody(lines, prog).passed)

    def test_verifiers_catch_violations(self):
        prog = compile_program("五绝", "仄起不入韵", "尤")
        bad_rhyme = ["白日依山尽", "黄河入海去", "欲穷千里目", "更上一层楼"]
        v = verify_rhyme(bad_rhyme, prog)
        self.assertFalse(v.passed)
        self.assertEqual(v.repair_sites[0]["need"], "rhyme")
        self.assertFalse(verify_form(["白日依山尽"], prog).passed)
        self.assertFalse(hard_pass([verify_form(["白日依山尽"], prog)]))


class TestHarnessPrimitives(unittest.TestCase):
    def test_event_chain_deterministic(self):
        a, b = EventLog(), EventLog()
        for log in (a, b):
            log.emit("perceive", "x", "s", {"k": 1})
            log.emit("infer", "y", "t", [1, 2])
        self.assertEqual(a.head, b.head)
        c = EventLog()
        c.emit("perceive", "x", "s", {"k": 2})
        c.emit("infer", "y", "t", [1, 2])
        self.assertNotEqual(a.head, c.head)

    def test_blackboard(self):
        bb = Blackboard()
        bb.add("p", "rhyme_bu", "阳", "phonetic", "symbolic", "B", "平水韵")
        bb.add("p", "style", "唐诗", "statistical", "subsymbolic", "B", "NB", 0.9)
        self.assertEqual(bb.get("rhyme_bu"), "阳")
        s = bb.summary()
        self.assertEqual(s["n_facts"], 2)
        self.assertEqual(s["by_paradigm"], {"symbolic": 1, "subsymbolic": 1})


class TestFeatureSchema(unittest.TestCase):
    def test_four_channels_two_paradigms(self):
        self.assertEqual(set(CHANNELS), {"phonetic", "semantic", "linguistic", "statistical"})
        chans = {f[1] for f in FEATURES}
        self.assertEqual(chans, set(CHANNELS))
        paradigms = {f[2] for f in FEATURES}
        self.assertTrue({"symbolic", "subsymbolic"} <= paradigms)
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))


class TestReservedSplit(unittest.TestCase):
    def test_split_is_deterministic_and_about_ten_percent(self):
        ids = [f"CNP_TEST_{i:05d}" for i in range(5000)]
        r = [i for i in ids if is_reserved(i)]
        self.assertTrue(0.07 < len(r) / len(ids) < 0.13)
        self.assertEqual(r, [i for i in ids if is_reserved(i)])
        folds = {reserved_fold(i) for i in r}
        self.assertEqual(folds, {0, 1})


class TestOptimizerPrimitives(unittest.TestCase):
    """迭代优化的纯逻辑部件：选择键、算子老虎机、大模型输出解析、元提示、参数收口。"""

    def test_constraint_domination_key(self):
        from hermes_poetry.nesy.optimizer import Evaluation
        feas_low = Evaluation(["甲"], True, 0, 0.3, {})
        feas_high = Evaluation(["乙"], True, 0, 0.9, {})
        infeas_hi = Evaluation(["丙"], False, 1, 0.99, {})
        infeas_more = Evaluation(["丁"], False, 3, 0.99, {})
        order = sorted([infeas_more, feas_low, infeas_hi, feas_high], key=lambda e: e.key())
        self.assertEqual([e.lines[0] for e in order], ["乙", "甲", "丙", "丁"])

    def test_bandit_explores_then_exploits(self):
        from hermes_poetry.nesy.optimizer import OperatorBandit
        b = OperatorBandit(["a", "b", "c"])
        b.update("a", 0.0)
        b.update("a", 0.0)
        # 未试过的臂 UCB 更高（探索）
        self.assertGreater(b.ucb("b"), b.ucb("a"))
        for _ in range(3):
            b.update("b", 0.2)
            b.update("c", -1.0)       # 负增益（不合律）按 0 记，不倒扣
        self.assertGreater(b.mean("b"), b.mean("c"))
        self.assertEqual(b.stats()["b"]["improved"], 3)
        self.assertEqual(b.stats()["c"]["improved"], 0)

    def test_parse_llm_revisions(self):
        from hermes_poetry.nesy.optimizer import parse_llm_revisions
        txt = ('好的：{"candidates": [{"lines": ["山光悦鸟性，", "潭影空人心。"], "rationale": "改第二句"},'
               ' ["万籁此俱寂", "但余钟磬音"]]}')
        out = parse_llm_revisions(txt, 2, 5)
        self.assertEqual(out[0], (["山光悦鸟性", "潭影空人心"], "改第二句"))
        self.assertEqual(out[1][0], ["万籁此俱寂", "但余钟磬音"])
        self.assertEqual(parse_llm_revisions("抱歉，无法完成。", 4, 7), [])

    def test_optimization_prompt_is_opro_style(self):
        from hermes_poetry.nesy.optimizer import Evaluation, optimization_prompt
        prog = compile_program("七绝", "仄起入韵", "阳")
        lo = Evaluation(["低分方案甲乙丙"], True, 0, 0.41, {"poeticity": 0.4})
        hi = Evaluation(["高分方案甲乙丙"], True, 0, 0.83, {"poeticity": 0.8})
        p = optimization_prompt(prog, "秋思", ["月"], ["霜", "乡"], [lo, hi], "- 第3句过于熟套", n=2,
                                reference=["原稿第一句七字"], max_edit_ratio=0.3)
        self.assertLess(p.index("低分方案"), p.index("高分方案"))   # 轨迹按分升序
        self.assertIn("第3句过于熟套", p)
        self.assertIn("今人拟作", p)
        self.assertIn("30%", p)
        self.assertIn('"candidates"', p)
        for ln in prog["lines"]:
            self.assertIn(ln["marks"], p)

    def test_llm_reviser_budget_and_errors(self):
        from hermes_poetry.nesy.optimizer import LLMReviser

        class Res:
            content = '{"candidates": [{"lines": ["一二三四五六七"]}]}'

        class Flaky:
            backend = "fake"
            n = 0

            def chat(self, messages, **kw):
                Flaky.n += 1
                if Flaky.n == 2:
                    raise RuntimeError("timeout")
                return Res()

        r = LLMReviser(Flaky(), max_calls=3)
        outs = [r.propose("p", 4, 7) for _ in range(5)]
        self.assertEqual(r.calls, 3)                 # 预算硬上限
        self.assertEqual(r.errors, 1)                # 异常不外抛
        self.assertEqual(sum(len(o) for o in outs), 2)
        self.assertEqual(r.stats()["name"], "llm:fake")

    def test_make_config_clamps(self):
        from hermes_poetry.nesy.optimizer import make_config
        c = make_config(rounds=999, max_edit_ratio=5, llm_policy="bogus", max_llm_calls=-3)
        self.assertEqual(c.max_rounds, 12)
        self.assertEqual(c.max_edit_ratio, 0.6)
        self.assertEqual(c.llm_policy, "every_round")
        self.assertEqual(c.max_llm_calls, 0)
        self.assertFalse(make_config(guided=False).feedback_guided)


class TestLocalRouting(unittest.TestCase):
    NAMES = ["poetry_nesy_critique", "poetry_nesy_char", "poetry_nesy_analyze", "poetry_nesy_optimize",
             "poetry_nesy_compose", "poetry_search", "poetry_author", "poetry_poem", "poetry_gloss"]

    def route(self, q):
        from hermes_poetry.llm.providers import LocalProvider
        tools = [{"function": {"name": n}} for n in self.NAMES]
        r = LocalProvider()._route_tool([{"role": "user", "content": q}], tools)
        return r.tool_calls[0].name, r.tool_calls[0].arguments

    def test_compose_route(self):
        name, args = self.route("请写一首关于秋夜思乡的七绝，用「月」「雁」")
        self.assertEqual(name, "poetry_nesy_compose")
        self.assertEqual(args["genre"], "七绝")
        self.assertEqual(args["keywords"], ["月", "雁"])
        self.assertNotIn("月", args["theme"])

    def test_author_question_not_hijacked(self):
        self.assertEqual(self.route("李白写过哪些诗")[0], "poetry_author")

    def test_critique_route_extracts_draft(self):
        name, args = self.route("帮我看看这首：春风吹绿江南岸，明月何时照我还。故人一别三千里，独上高楼望远山。")
        self.assertEqual(name, "poetry_nesy_critique")
        self.assertEqual(len(args["lines"]), 4)

    def test_optimize_routes(self):
        name, args = self.route("帮我润色这首：秋风萧瑟夜难眠，独坐寒窗对月圆。万里乡关何处是，一灯孤影到天边。")
        self.assertEqual(name, "poetry_nesy_optimize")
        self.assertEqual(len(args["lines"]), 4)
        name, args = self.route("写一首七律，主题春日山居，并迭代优化")
        self.assertEqual(name, "poetry_nesy_optimize")
        self.assertEqual(args["genre"], "七律")
        self.assertNotIn("优化", args["theme"])
        self.assertIn("春日山居", args["theme"])
        # 无草稿、无创作意图的「优化」不劫持
        self.assertNotEqual(self.route("李白的诗风如何优化理解")[0], "poetry_nesy_optimize")

    def test_analyze_and_char_routes(self):
        self.assertEqual(self.route("《春望》的声情与诗眼"), ("poetry_nesy_analyze", {"poem_ref": "《春望》"}))
        self.assertEqual(self.route("「愁」字的音韵档案"), ("poetry_nesy_char", {"char": "愁"}))


if __name__ == "__main__":
    unittest.main()
