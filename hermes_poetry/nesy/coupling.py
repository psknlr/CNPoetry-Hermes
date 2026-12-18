"""耦合核心（Coupling core）：三种神经-符号耦合机制。

1. EnergyModel —— **学习型耦合**（System 1）
   诗性能量 E(x) = −(w·z(x) + b)，z 为四通道标准化特征。权重由自监督对比学习得到：
   正例 = 语料真实近体诗；负例 = 五类受控扰动（换字/破韵/拼句/句内乱序/
   **同位异调替换**——后者是「流畅但失律」的困难负例，专门逼迫模型学会倚重
   符号音韵特征）。L2 正则逻辑回归（IRLS 牛顿法，纯标准库），
   在训练前预留的切分上报告 AUC，并做按通道/按范式的消融实验——
   「耦合优于任一单通道」是可复算的数字而不是口号。

2. SoftLogic —— **知识型耦合**（System 2）
   Łukasiewicz 连续逻辑上的加权规则（铰链损失 Markov 随机场 / PSL 口径）：
   谓词真值由符号层（押韵、律则）与亚符号层（对仗分、融合情感概率）共同接地；
   规则距满足距离 d = max(0, body − head)，规则能量 = Σ w·d。
   规则库分两类来源：经典诗律知识（标注出处）与**统计诱导规则**——声情计量中
   G² 显著（p<0.001）的关联才被准入为软规则，权重由提升度换算，并标 induced。

3. EmotionFusion —— **证据融合耦合**
   情感分布由四个异质通道给出：词表标记（符号，含否定管辖）、意象→情感
   条件分布（统计诱导）、韵脚声情（统计诱导）、分布语义原型投影（亚符号，
   计算时屏蔽情感标记字以防泄漏）。对数线性池化（product of experts），
   通道权重在训练切分上自监督标定（以显式标记为标签，只用非词表通道预测），
   在预留切分上报告单通道 vs 融合准确率；通道间 Jensen-Shannon 散度给出
   一致性/不确定性信号，供 harness 元认知决定是否升级到大模型或标注待复核。
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .distributional import NesyModels, clean_line, cosine, is_reserved, reserved_fold
from .features import CHANNELS, CHANNEL_OF, DESC_OF, FEATURE_NAMES, PARADIGM_OF, FeatureExtractor

JINTI = ("五绝", "七绝", "五律", "七律")
PERTURBATIONS = ("char_swap", "rhyme_break", "line_mix", "shuffle_in_line", "tone_flip")
PERTURB_CN = {"char_swap": "随机换字", "rhyme_break": "破韵（换韵脚）",
              "line_mix": "拼句（他诗句混入）", "shuffle_in_line": "句内乱序",
              "tone_flip": "同位异调替换（流畅但失律）"}


# ══════════════════════════════════════════════════════════════════
# 线性代数与逻辑回归（纯标准库）
# ══════════════════════════════════════════════════════════════════

def _solve(A: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def fit_logistic(X: List[List[float]], y: List[int], l2: float = 1.0, iters: int = 25) -> List[float]:
    """L2 正则逻辑回归（IRLS）；X 已含截距列（第 0 列，截距不罚）。"""
    d = len(X[0])
    w = [0.0] * d
    for _ in range(iters):
        H = [[0.0] * d for _ in range(d)]
        g = [0.0] * d
        for xi, yi in zip(X, y):
            p = _sigmoid(sum(a * b for a, b in zip(w, xi)))
            r = p * (1 - p)
            err = yi - p
            for j in range(d):
                xj = xi[j]
                if xj == 0.0:
                    continue
                g[j] += err * xj
                rxj = r * xj
                Hj = H[j]
                for k in range(j, d):
                    Hj[k] += rxj * xi[k]
        for j in range(d):
            for k in range(j):
                H[j][k] = H[k][j]
        for j in range(1, d):
            H[j][j] += l2
            g[j] -= l2 * w[j]
        step = _solve(H, g)
        w = [a + b for a, b in zip(w, step)]
        if max(abs(s) for s in step) < 1e-6:
            break
    return w


def auc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Mann-Whitney U 口径 AUC（并列取平均秩）。"""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return None
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1
        rank_sum += avg * sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        i = j + 1
    return round((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 4)


# ══════════════════════════════════════════════════════════════════
# 受控扰动（负例生成）
# ══════════════════════════════════════════════════════════════════

class Perturber:
    def __init__(self, models: NesyModels, pool_lines: Dict[int, List[str]], seed: int = 7):
        from ..extract.phonology import get_phonology
        self.m = models
        self.ph = get_phonology()
        self.rng = random.Random(seed)
        common = sorted(models.lm.vocab.items(), key=lambda kv: -kv[1])[:2500]
        self.common = [c for c, _ in common]
        self.weights = [n for _, n in common]
        self.pool_lines = pool_lines

    def _rand_char(self) -> str:
        return self.rng.choices(self.common, weights=self.weights, k=1)[0]

    def apply(self, lines: List[str], kind: str) -> List[str]:
        from ..extract.phonology import pingshui_of
        out = list(lines)
        rng = self.rng
        if kind == "char_swap":
            for _ in range(2):
                li = rng.randrange(len(out))
                s = out[li]
                pos = rng.randrange(max(1, len(s) - 1))
                out[li] = s[:pos] + self._rand_char() + s[pos + 1:]
        elif kind == "rhyme_break":
            feet = {pingshui_of(r["yun"]) for s in out[1::2] for r in self.ph.char_readings(s[-1])}
            for li in range(1, len(out), 2):
                if rng.random() < 0.6 or li == 1:
                    for _ in range(30):
                        c = self._rand_char()
                        bus = {pingshui_of(r["yun"]) for r in self.ph.char_readings(c)}
                        if bus and not (bus & feet):
                            out[li] = out[li][:-1] + c
                            break
        elif kind == "line_mix":
            L = len(out[0])
            pool = self.pool_lines.get(L) or []
            if pool:
                for li in rng.sample(range(len(out)), max(2, len(out) // 2)):
                    out[li] = rng.choice(pool)
        elif kind == "shuffle_in_line":
            for li in rng.sample(range(len(out)), max(1, len(out) // 4)):
                chars = list(out[li][:-1])
                rng.shuffle(chars)
                out[li] = "".join(chars) + out[li][-1]
        elif kind == "tone_flip":
            # 困难负例：在严格位（二四六字）换入语言模型下流畅、但平仄相反的字
            from .phonetic import tone_class
            n_done = 0
            for li in rng.sample(range(len(out)), len(out)):
                s = out[li]
                strict = [1, 3] + ([5] if len(s) == 7 else [])
                pos = rng.choice(strict)
                t0 = tone_class(s[pos])
                if t0 not in ("平", "仄"):
                    continue
                prev = s[pos - 1]
                u = s[pos - 2] if pos >= 2 else "^"
                cands = [c for c in self.m.lm.succ.get(prev, [])[:80]
                         if c != s[pos] and tone_class(c) in ("平", "仄") and tone_class(c) != t0]
                if not cands:
                    continue
                nxt = s[pos + 1]
                best = max(cands, key=lambda c: (self.m.lm.prob(c, u, prev)
                                                 * self.m.lm.prob(nxt, prev, c), c))
                out[li] = s[:pos] + best + s[pos + 1:]
                n_done += 1
                if n_done >= 3:
                    break
        return out


# ══════════════════════════════════════════════════════════════════
# 1. 诗性能量模型
# ══════════════════════════════════════════════════════════════════

class EnergyModel:
    def __init__(self):
        self.features: List[str] = []
        self.mean: Dict[str, float] = {}
        self.std: Dict[str, float] = {}
        self.weights: Dict[str, float] = {}
        self.bias = 0.0
        self.report: Dict = {}

    # 标准化（缺失特征按训练均值插补 → z=0，不贡献能量）
    def _z(self, feats: Dict[str, Optional[float]], names: Sequence[str]) -> List[float]:
        out = []
        for k in names:
            v = feats.get(k)
            out.append(0.0 if v is None else (v - self.mean[k]) / self.std[k])
        return out

    def logit(self, feats: Dict[str, Optional[float]]) -> float:
        z = self._z(feats, self.features)
        return self.bias + sum(self.weights[k] * x for k, x in zip(self.features, z))

    def score(self, feats: Dict[str, Optional[float]]) -> Dict:
        """诗性分 = σ(logit)；能量 = −logit；逐特征/逐通道贡献（w·z）可解释。"""
        z = self._z(feats, self.features)
        contrib = {k: self.weights[k] * x for k, x in zip(self.features, z)}
        lg = self.bias + sum(contrib.values())
        by_channel = {c: round(sum(v for k, v in contrib.items() if CHANNEL_OF[k] == c), 3)
                      for c in CHANNELS}
        by_paradigm: Dict[str, float] = {}
        for k, v in contrib.items():
            by_paradigm[PARADIGM_OF[k]] = round(by_paradigm.get(PARADIGM_OF[k], 0.0) + v, 3)
        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6]
        return {"poeticity": round(_sigmoid(lg), 4), "energy": round(-lg, 4),
                "channel_contributions": by_channel, "paradigm_contributions": by_paradigm,
                "top_factors": [{"feature": k, "desc": DESC_OF[k], "contribution": round(v, 3),
                                 "value": feats.get(k)} for k, v in top]}

    @classmethod
    def train(cls, poems: Sequence, models: NesyModels, n_pos: int = 600,
              neg_per_pos: int = 2, seed: int = 2026) -> "EnergyModel":
        fx = FeatureExtractor(models)
        rng = random.Random(seed)
        jt = [p for p in poems if p.genre in JINTI and len(p.lines) in (4, 8)]
        jt = [p for p in jt if len({len(clean_line(x)) for x in p.lines}) == 1
              and len(clean_line(p.lines[0])) in (5, 7)]
        # 训练与评测都取自预留集（亚符号模型从未见过），按 reserved_fold 二分
        reserved = [p for p in jt if is_reserved(p.poem_id)]
        train_p = [p for p in reserved if reserved_fold(p.poem_id) == 0]
        test_p = [p for p in reserved if reserved_fold(p.poem_id) == 1]
        rng.shuffle(train_p)
        rng.shuffle(test_p)
        train_p = train_p[:n_pos]
        test_p = test_p[:n_pos]
        # 拼句扰动的句池取自非预留近体诗（他诗句，真实而流畅）
        pool_lines: Dict[int, List[str]] = {}
        for p in jt:
            if not is_reserved(p.poem_id):
                for ln in p.lines:
                    s = clean_line(ln)
                    pool_lines.setdefault(len(s), []).append(s)
        pert = Perturber(models, pool_lines, seed=seed)

        def build(ps):
            rows = []
            for i, p in enumerate(ps):
                lines = [clean_line(x) for x in p.lines]
                rows.append((fx.extract(lines)["features"], 1, "real"))
                for j in range(neg_per_pos):
                    kind = PERTURBATIONS[(i + 2 * j) % len(PERTURBATIONS)]
                    rows.append((fx.extract(pert.apply(lines, kind))["features"], 0, kind))
            return rows

        tr, te = build(train_p), build(test_p)
        m = cls()
        m.features = list(FEATURE_NAMES)
        for k in m.features:
            vals = [r[0][k] for r in tr if r[0].get(k) is not None]
            mu = sum(vals) / len(vals) if vals else 0.0
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) if vals else 1.0
            m.mean[k], m.std[k] = mu, (sd if sd > 1e-9 else 1.0)

        def fit_subset(names):
            X = [[1.0] + m._z(r[0], names) for r in tr]
            w = fit_logistic(X, [r[1] for r in tr])
            Xt = [[1.0] + m._z(r[0], names) for r in te]
            s = [sum(a * b for a, b in zip(w, x)) for x in Xt]
            return w, s

        w_all, s_all = fit_subset(m.features)
        m.bias = w_all[0]
        m.weights = {k: w_all[i + 1] for i, k in enumerate(m.features)}
        labels = [r[1] for r in te]
        kinds = [r[2] for r in te]
        # 消融：按通道 / 按范式 / 全耦合
        ablation = {}
        subsets = {f"only_{c}": [k for k in m.features if CHANNEL_OF[k] == c] for c in CHANNELS}
        subsets["symbolic_only"] = [k for k in m.features if PARADIGM_OF[k] == "symbolic"]
        subsets["subsymbolic_only"] = [k for k in m.features if PARADIGM_OF[k] == "subsymbolic"]
        subsets["coupled_all"] = list(m.features)
        for name, names in subsets.items():
            if not names:
                continue
            _, s = (w_all, s_all) if name == "coupled_all" else fit_subset(names)
            per_kind = {}
            for kd in PERTURBATIONS:
                idx = [i for i, k in enumerate(kinds) if k in (kd, "real")]
                per_kind[kd] = auc([s[i] for i in idx], [labels[i] for i in idx])
            ablation[name] = {"n_features": len(names), "auc": auc(s, labels),
                              "auc_by_perturbation": per_kind}
        m.report = {
            "auc_heldout": ablation["coupled_all"]["auc"],
            "n_train": len(tr), "n_test": len(te),
            "ablation": ablation,
            "perturbations": PERTURB_CN,
            "weights": {k: round(v, 3) for k, v in sorted(m.weights.items(), key=lambda kv: -abs(kv[1]))},
            "protocol": "正例=近体真诗；负例=五类受控扰动（每首 2 例，类型轮转）；能量模型的训练集与评测集"
                        "均取自预留切分（模型训练前切分，从未进入语言模型/语义空间训练），再按 reserved_fold "
                        "二分，避免把对训练语料的记忆当成诗性信号。AUC 衡量真伪判别力，非审美判断。",
        }
        return m


# ══════════════════════════════════════════════════════════════════
# 2. 软逻辑规则（Łukasiewicz / 铰链损失）
# ══════════════════════════════════════════════════════════════════

def l_and(*xs: float) -> float:
    return max(0.0, sum(xs) - (len(xs) - 1))


def l_implies(a: float, b: float) -> float:
    return min(1.0, 1.0 - a + b)


class SoftLogic:
    """规则 = (id, 权重, 说明, 出处, grounding 函数 → [(body, head, 描述)])。"""

    def __init__(self, models: NesyModels):
        self.m = models
        self.rules = self._build_rules()

    def _build_rules(self) -> List[Dict]:
        rules = [
            {"id": "R1_regulated_parallel", "w": 1.0, "source": "classical",
             "text": "律诗 ⇒ 颔联、颈联对仗", "cite": "王力《诗词格律》对仗章"},
            {"id": "R2_even_rhyme", "w": 1.0, "source": "classical",
             "text": "近体 ∧ 偶数句 ⇒ 韵脚入主韵部", "cite": "近体押韵通例"},
            {"id": "R3_level_rhyme", "w": 0.6, "source": "classical",
             "text": "近体 ⇒ 押平声韵（仄韵绝句为变格，故为软规则）", "cite": "王力《诗词格律》"},
            {"id": "R4_template", "w": 0.8, "source": "classical",
             "text": "近体 ⇒ 合标准谱（严格位）", "cite": "四起式标准谱"},
            {"id": "R5_no_hezhang", "w": 0.5, "source": "classical",
             "text": "对仗联 ⇒ ¬合掌（出句对句不得语义重复）", "cite": "诗家「合掌」之忌"},
            {"id": "R6_imagery_emotion", "w": 0.4, "source": "induced",
             "text": "意象 i ∧ 关联(i,e) ⇒ 情感 e 有体现（溯因：显式或隐式）",
             "cite": "语料意象档案（跨诗归纳）"},
        ]
        for r in self.m.sound_emotion.significant(top=6):
            if r["lift"] and r["lift"] > 1.0:
                rules.append({
                    "id": f"R7_sound_emotion:{r['sound']}→{r['emotion']}",
                    "w": round(min(0.5, (r["lift"] - 1.0) * 1.5), 3), "source": "induced",
                    "text": f"韵脚{r['sound']} ⇒ 情感倾向「{r['emotion']}」",
                    "cite": f"声情计量 lift={r['lift']} G²={r['g2']}（p<0.001），统计诱导软规则",
                    "_sound": r["sound"], "_emotion": r["emotion"]})
        return rules

    def evaluate(self, facts: Dict) -> Dict:
        """facts：harness 黑板上的接地谓词（见 harness._ground_facts）。"""
        groundings = []
        energy = total_w = 0.0
        for r in self.rules:
            for body, head, desc in self._ground(r, facts):
                truth = l_implies(body, head)
                dist = max(0.0, body - head)
                if body <= 0:
                    continue
                energy += r["w"] * dist
                total_w += r["w"] * body
                groundings.append({"rule": r["id"], "text": r["text"], "source": r["source"],
                                   "cite": r["cite"], "weight": r["w"], "grounding": desc,
                                   "body": round(body, 3), "head": round(head, 3),
                                   "truth": round(truth, 3), "distance": round(dist, 3)})
        groundings.sort(key=lambda g: -g["weight"] * g["distance"])
        sat = 1.0 - energy / total_w if total_w else 1.0
        return {"rule_energy": round(energy, 4), "satisfaction": round(sat, 4),
                "violations": [g for g in groundings if g["distance"] > 0.05][:12],
                "groundings": groundings[:40],
                "logic": "Łukasiewicz：a⇒b 真值 min(1,1−a+b)，距满足 max(0,a−b)，能量 Σw·d（PSL 铰链口径）"}

    def _ground(self, r: Dict, f: Dict):
        rid = r["id"]
        jinti = f.get("jinti", 0.0)
        if rid == "R1_regulated_parallel" and f.get("regulated"):
            for c in (2, 3):
                if c in f.get("parallel", {}):
                    yield 1.0, f["parallel"][c], f"第{c}联对仗分 {f['parallel'][c]:.2f}"
        elif rid == "R2_even_rhyme" and jinti:
            for li, v in f.get("rhymed", {}).items():
                yield jinti, v, f"第{li}句韵脚入主韵部={v:.2f}"
        elif rid == "R3_level_rhyme" and jinti and f.get("rhyme_level") is not None:
            yield jinti, f["rhyme_level"], f"平声韵脚比例 {f['rhyme_level']:.2f}"
        elif rid == "R4_template" and jinti and f.get("template_conform") is not None:
            yield jinti, f["template_conform"], f"标准谱严格位合度 {f['template_conform']:.2f}"
        elif rid == "R5_no_hezhang":
            for c, risk in f.get("hezhang", {}).items():
                body = f.get("parallel", {}).get(c, 0.0)
                yield body, 1.0 - risk, f"第{c}联合掌风险 {risk:.2f}"
        elif rid == "R6_imagery_emotion":
            emo = f.get("emotion", {})
            for img, assoc in f.get("imagery_assoc", {}).items():
                if assoc:
                    e, strength = assoc
                    yield strength, emo.get(e, 0.0), f"意象「{img}」→{e}（关联强度 {strength:.2f}）"
        elif rid.startswith("R7_sound_emotion"):
            body = f.get("sound_keys", {}).get(r["_sound"], 0.0)
            if body > 0:
                yield body, f.get("emotion", {}).get(r["_emotion"], 0.0), \
                    f"韵脚含{r['_sound']}（{body:.2f}）→{r['_emotion']}"


# ══════════════════════════════════════════════════════════════════
# 3. 多通道情感融合
# ══════════════════════════════════════════════════════════════════

def _normalize(d: Dict[str, float], cats: Sequence[str], floor: float = 1e-3) -> Dict[str, float]:
    v = {c: max(floor, d.get(c, 0.0)) for c in cats}
    s = sum(v.values())
    return {c: x / s for c, x in v.items()}


def _dot(a: Dict[str, float], b: Dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(k, 0.0) for k, x in a.items())


def js_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0) + q.get(k, 0)) for k in keys}

    def kl(a, b):
        return sum(a[k] * math.log2(a[k] / b[k]) for k in keys if a.get(k, 0) > 0 and b.get(k, 0) > 0)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


class EmotionFusion:
    CHANNELS = ("lexicon", "imagery", "sound", "semantic")

    def __init__(self):
        from ..lexicon import EMOTIONS
        self.cats = list(EMOTIONS)
        self.weights: Dict[str, float] = {"lexicon": 1.5, "imagery": 1.0, "sound": 0.5, "semantic": 1.0}
        self.img_cond: Dict[str, Dict[str, float]] = {}
        self.prototypes: Dict[str, Dict[str, float]] = {}
        self.temperature = 0.05
        self.report: Dict = {}

    # ── 各通道 ──
    def channel_lexicon(self, lines: Sequence[str]) -> Optional[Dict[str, float]]:
        from ..extract.annotate import annotate_line
        cnt: Counter = Counter()
        for i, ln in enumerate(lines):
            for cat, _ in annotate_line(ln, i).emotions:
                cnt[cat] += 1
        return _normalize(cnt, self.cats) if cnt else None

    def channel_imagery(self, imagery: Sequence[str]) -> Optional[Dict[str, float]]:
        ds = [self.img_cond[i] for i in imagery if i in self.img_cond]
        if not ds:
            return None
        return _normalize({c: sum(d[c] for d in ds) / len(ds) for c in self.cats}, self.cats)

    def channel_sound(self, models: NesyModels, lines: Sequence[str]) -> Optional[Dict[str, float]]:
        from .phonetic import get_phonetic
        ph = get_phonetic()
        feet = [clean_line(s)[-1] for s in lines[1::2] if clean_line(s)]
        keys: Counter = Counter()
        for f in feet:
            keys.update(ph.foot_sound_keys(f))
        ds = [models.sound_emotion.cond[k] for k, v in keys.items()
              if v >= max(1, len(feet)) / 2.0 and k in models.sound_emotion.cond]
        if not ds:
            return None
        return _normalize({c: sum(d[c] for d in ds) / len(ds) for c in self.cats}, self.cats)

    def semantic_sims(self, models: NesyModels, lines: Sequence[str]) -> Optional[Dict[str, float]]:
        from ..lexicon import EMOTIONS
        markers = {ch for ms in EMOTIONS.values() for m in ms for ch in m}
        v = models.sem.text_vector("".join(lines), exclude=markers)
        if not v or not self.prototypes:
            return None
        # 两侧均已单位化：余弦 = 点积（遍历较短一侧）
        return {c: _dot(v, self.prototypes[c]) if c in self.prototypes else 0.0 for c in self.cats}

    def channel_semantic(self, models: NesyModels, lines: Sequence[str],
                         sims: Optional[Dict[str, float]] = None) -> Optional[Dict[str, float]]:
        sims = sims if sims is not None else self.semantic_sims(models, lines)
        if not sims:
            return None
        mx = max(sims.values())
        ex = {c: math.exp((s - mx) / self.temperature) for c, s in sims.items()}
        return _normalize(ex, self.cats)

    def fuse(self, channels: Dict[str, Optional[Dict[str, float]]],
             weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        w = weights or self.weights
        logp = {c: 0.0 for c in self.cats}
        used = 0
        for name, dist in channels.items():
            if dist and w.get(name, 0) > 0:
                used += 1
                for c in self.cats:
                    logp[c] += w[name] * math.log(dist[c])
        if not used:
            return {c: 1.0 / len(self.cats) for c in self.cats}
        mx = max(logp.values())
        ex = {c: math.exp(v - mx) for c, v in logp.items()}
        z = sum(ex.values())
        return {c: round(x / z, 4) for c, x in ex.items()}

    def analyze(self, models: NesyModels, lines: Sequence[str], imagery: Sequence[str]) -> Dict:
        ch = {"lexicon": self.channel_lexicon(lines),
              "imagery": self.channel_imagery(imagery),
              "sound": self.channel_sound(models, lines),
              "semantic": self.channel_semantic(models, lines)}
        fused = self.fuse(ch)
        present = {k: v for k, v in ch.items() if v}
        names = list(present)
        jsd = [js_divergence(present[a], present[b]) for i, a in enumerate(names) for b in names[i + 1:]]
        tops = {k: max(v, key=v.get) for k, v in present.items()}
        top_fused = max(fused, key=fused.get)
        agree = sum(1 for t in tops.values() if t == top_fused)
        return {"fused": fused, "top": top_fused,
                "channels": {k: ({c: round(x, 3) for c, x in v.items()} if v else None)
                             for k, v in ch.items()},
                "channel_top": tops,
                "agreement": f"{agree}/{len(tops)} 个通道首选与融合结论一致",
                "mean_js_divergence": round(sum(jsd) / len(jsd), 4) if jsd else None,
                "implicit": ch["lexicon"] is None and bool(present),
                "weights": self.weights,
                "note": "对数线性池化（专家乘积）；语义通道计算时屏蔽情感标记字；"
                        "无显式标记时的结论为隐式推断（implicit=true），属解释层。"}

    # ── 自监督标定 ──
    @classmethod
    def calibrate(cls, poems: Sequence, models: NesyModels, n: int = 6000,
                  seed: int = 11) -> "EmotionFusion":
        from ..lexicon import EMOTIONS
        ef = cls()
        rng = random.Random(seed)
        train = [p for p in poems if not is_reserved(p.poem_id) and p.lines]
        # 意象 → 情感条件分布（训练切分，加性平滑）
        joint: Dict[str, Counter] = {}
        for p in train:
            for i in p.imagery:
                joint.setdefault(i, Counter()).update(p.emotions)
        prior = Counter(e for p in train for e in p.emotions)
        tot = sum(prior.values()) or 1
        for i, cnt in joint.items():
            s = sum(cnt.values())
            if s >= 10:
                ef.img_cond[i] = {c: (cnt[c] + 3 * prior[c] / tot) / (s + 3) for c in ef.cats}
        def labelled(ps):
            out = []
            for p in ps:
                lex = ef.channel_lexicon(p.lines)
                if not lex:
                    continue
                top, val = max(lex.items(), key=lambda kv: kv[1])
                if val < 0.5:
                    continue
                out.append((p, top))
            return out

        tr = labelled(rng.sample(train, min(n, len(train))))
        res = [p for p in poems if is_reserved(p.poem_id) and p.lines]
        te = labelled(rng.sample(res, min(n // 2, len(res))))
        # 语义原型（学习型）：各情感类训练作品的语义向量质心减全局质心
        # （Rocchio；向量计算时屏蔽情感标记字，学到的是「语境」而非标记本身）
        markers = {ch for ms in EMOTIONS.values() for m in ms for ch in m}
        sums: Dict[str, Dict[str, float]] = {c: {} for c in ef.cats}
        glob: Dict[str, float] = {}
        n_c: Counter = Counter()
        for p, y in tr:
            v = models.sem.text_vector("".join(p.lines), exclude=markers)
            n_c[y] += 1
            for k, x in v.items():
                sums[y][k] = sums[y].get(k, 0.0) + x
                glob[k] = glob.get(k, 0.0) + x
        n_all = sum(n_c.values()) or 1
        for c in ef.cats:
            if not n_c[c]:
                continue
            d = {k: sums[c].get(k, 0.0) / n_c[c] - glob[k] / n_all for k in glob}
            d = {k: x for k, x in d.items() if x > 0}
            nrm = math.sqrt(sum(x * x for x in d.values())) or 1.0
            ef.prototypes[c] = {k: x / nrm for k, x in sorted(d.items(), key=lambda kv: -kv[1])[:400]}
        # 温度：在训练集上按对数似然选取（相似度只算一次）
        sims_tr = [(ef.semantic_sims(models, p.lines), y) for p, y in tr[:800]]
        best_t = None
        for t in (0.01, 0.02, 0.05, 0.1):
            ef.temperature = t
            ll = sum(math.log(max(1e-9, (ef.channel_semantic(models, [], sims=sm) or {}).get(y, 1e-9)))
                     for sm, y in sims_tr if sm)
            if best_t is None or ll > best_t[0]:
                best_t = (ll, t)
        ef.temperature = best_t[1]

        def chans(p):
            return {"imagery": ef.channel_imagery(p.imagery),
                    "sound": ef.channel_sound(models, p.lines),
                    "semantic": ef.channel_semantic(models, p.lines)}

        tr_c = [(chans(p), y) for p, y in tr]
        te_c = [(chans(p), y) for p, y in te]
        # 网格搜索预计算：每例每通道的对数概率向量（缺失通道为 0 向量 = 不贡献）
        names = ("imagery", "sound", "semantic")
        cats = ef.cats
        pre = []
        for c, y in tr_c:
            rows = [[math.log(c[nm][k]) for k in cats] if c.get(nm) else [0.0] * len(cats)
                    for nm in names]
            pre.append((rows, cats.index(y)))
        grid = (0.0, 0.5, 1.0, 1.5, 2.0)
        best = None
        for wi in grid:
            for ws in grid:
                for wm in grid:
                    if wi == ws == wm == 0:
                        continue
                    ll = 0.0
                    for (a, b, cc), yi in pre:
                        lp = [wi * x + ws * y2 + wm * z for x, y2, z in zip(a, b, cc)]
                        mx = max(lp)
                        ll += lp[yi] - mx - math.log(sum(math.exp(v - mx) for v in lp))
                    if best is None or ll > best[0]:
                        best = (ll, {"imagery": wi, "sound": ws, "semantic": wm})
        w = best[1]

        def acc(data, weights):
            ok = sum(1 for c, y in data if max(ef.fuse(c, weights).items(), key=lambda kv: kv[1])[0] == y)
            ll = sum(math.log(max(1e-9, ef.fuse(c, weights)[y])) for c, y in data)
            return {"accuracy": round(ok / len(data), 4) if data else None,
                    "mean_log_lik": round(ll / len(data), 4) if data else None}

        majority = Counter(y for _, y in tr).most_common(1)[0][0] if tr else ""
        ef.weights = {"lexicon": 1.5, **w}
        ef.report = {
            "n_train": len(tr_c), "n_test": len(te_c),
            "majority_baseline": round(sum(1 for _, y in te_c if y == majority) / len(te_c), 4) if te_c else None,
            "uniform_log_lik": round(math.log(1.0 / len(ef.cats)), 4),
            "heldout_accuracy": {
                "imagery_only": acc(te_c, {"imagery": 1.0}),
                "sound_only": acc(te_c, {"sound": 1.0}),
                "semantic_only": acc(te_c, {"semantic": 1.0}),
                "fused": acc(te_c, w)},
            "weights": ef.weights,
            "protocol": "标签=显式情感标记的主导类；预测只用非词表通道（意象/声情/语义，语义屏蔽标记字）；"
                        "权重在训练切分网格搜索（对数似然），准确率在预留切分报告。",
        }
        return ef
