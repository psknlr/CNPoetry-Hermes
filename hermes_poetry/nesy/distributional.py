"""统计分布通道（Statistical / distributional channel）：从语料学到的亚符号模型。

本模块是神经-符号耦合架构中「亚符号（sub-symbolic）」一侧的离线实现：
全部由语料自监督训练、纯标准库、确定性可复现；接入真实大模型时，大模型
是同一插槽中的另一个感知器（见 harness.NeuralSlot），而不是替代品。

  * CharLM          —— 插值 Kneser-Ney 字三元语言模型（流畅度/意外度/解码先验）；
  * SemanticSpace   —— PPMI 分布式语义空间（Levy 等 α=0.75 上下文平滑，
                       SIF 加权句向量），支持近邻、句间连贯、情感原型投影；
  * PositionalPrior —— 字在五/七言句中各位置的分布 P(字|句长,位置)；
  * StyleClassifier —— 字 uni+bigram 多项式朴素贝叶斯：时代×文体（唐诗/宋词/
                       元曲…）统计归属，附可解释的判别特征与留出准确率；
  * SoundEmotion    —— 「声情」计量：韵脚声音标签（韵尾/摄/洪细）× 篇章情感的
                       共现 PMI 与 G² 显著性（防泄漏：情感标记字本身在韵脚时不计）。

统计模型的产物是**分布与分数**，绝不直接成为论断：它们进入耦合层，
由符号规则与证据闸门约束后才可呈现（见 coupling.py / harness.py）。
"""
from __future__ import annotations

import hashlib
import math
import operator
import pickle
import time
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .. import config
from ..textutil import cjk_chars, strip_brackets, t2s

NESY_DIR = config.POETRY_DIR / "nesy"
MODEL_FILE = NESY_DIR / "models.pkl"
MODEL_VERSION = "nesy-1.0"

SHI_EXCLUDE_GENRES = ("曲", "词")


def clean_line(line: str) -> str:
    return "".join(cjk_chars(t2s(strip_brackets(line))))


def register_of(poem) -> str:
    """时代×文体类目（统计归属的标签空间）。"""
    g = poem.genre
    kind = "曲" if g == "曲" else "词" if g == "词" else "诗"
    return f"{poem.dynasty}{kind}"


# ══════════════════════════════════════════════════════════════════
# 1. 插值 Kneser-Ney 字三元语言模型
# ══════════════════════════════════════════════════════════════════

class CharLM:
    BOS, EOS = "^", "$"
    D = 0.75

    def __init__(self):
        self.c3: Dict[str, int] = {}
        self.ctx2: Dict[str, int] = {}        # c(uv·)
        self.n1_ctx2: Dict[str, int] = {}     # N1+(uv·)
        self.cont2: Dict[str, int] = {}       # N1+(·vw)
        self.cont_ctx1: Dict[str, int] = {}   # Σ_w N1+(·vw)
        self.n1_cont1: Dict[str, int] = {}    # N1+(v·) over continuation bigrams
        self.cont1: Dict[str, int] = {}       # N1+(·w)
        self.total1 = 0
        self.vocab: Dict[str, int] = {}       # 字频
        self.succ: Dict[str, List[str]] = {}  # 解码用后继表（按频次降序）
        self.n_lines = 0
        self.c2: Dict[str, int] = {}          # 原始 bigram 计数（黏合度/切分用）
        self.n_tokens = 0

    def fit(self, lines: Iterable[str], max_succ: int = 160) -> "CharLM":
        padded = []
        for ln in lines:
            if ln:
                padded.append(self.BOS + self.BOS + ln + self.EOS)
                self.n_lines += 1
        s = "".join(padded)
        c3 = Counter(map(operator.add, map(operator.add, s, s[1:]), s[2:]))
        # 去掉跨句三元组（句尾符只能出现在末位）
        self.c3 = {k: v for k, v in c3.items() if self.EOS not in k[:2]}
        self.vocab = dict(Counter(ch for ch in s if ch not in (self.BOS, self.EOS)))
        ctx2: Counter = Counter()
        n1_ctx2: Counter = Counter()
        cont2: Counter = Counter()
        c2raw: Counter = Counter()
        for k, v in self.c3.items():
            ctx2[k[:2]] += v
            n1_ctx2[k[:2]] += 1
            cont2[k[1:]] += 1
            c2raw[k[1:]] += v
        cont_ctx1: Counter = Counter()
        n1_cont1: Counter = Counter()
        cont1: Counter = Counter()
        for k, v in cont2.items():
            cont_ctx1[k[0]] += v
            n1_cont1[k[0]] += 1
            cont1[k[1]] += 1
        self.ctx2, self.n1_ctx2 = dict(ctx2), dict(n1_ctx2)
        self.cont2, self.cont_ctx1 = dict(cont2), dict(cont_ctx1)
        self.n1_cont1, self.cont1 = dict(n1_cont1), dict(cont1)
        self.total1 = len(cont2)
        succ: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        for k, v in c2raw.items():
            if k[1] != self.EOS:
                succ[k[0]].append((v, k[1]))
        self.succ = {a: [w for _, w in sorted(lst, key=lambda x: (-x[0], x[1]))[:max_succ]]
                     for a, lst in succ.items()}
        self.c2 = {k: v for k, v in c2raw.items()
                   if self.BOS not in k and self.EOS not in k}
        self.n_tokens = sum(self.vocab.values())
        return self

    def cohesion(self, a: str, b: str) -> float:
        """相邻字黏合度 PMI(a,b)=log P(ab)/(P(a)P(b))（加 0.5 平滑；词内高、词界低）。"""
        n = self.n_tokens or 1
        ab = self.c2.get(a + b, 0) + 0.5
        fa = self.vocab.get(a, 0) + 0.5
        fb = self.vocab.get(b, 0) + 0.5
        return math.log(ab * n / (fa * fb))

    def prob(self, w: str, u: str, v: str) -> float:
        V = len(self.vocab) + 1
        p = (self.cont1.get(w, 0) + 0.5) / (self.total1 + 0.5 * V)
        cc = self.cont_ctx1.get(v)
        if cc:
            p = (max(self.cont2.get(v + w, 0) - self.D, 0.0) / cc
                 + self.D * self.n1_cont1.get(v, 0) / cc * p)
        c = self.ctx2.get(u + v)
        if c:
            p = (max(self.c3.get(u + v + w, 0) - self.D, 0.0) / c
                 + self.D * self.n1_ctx2.get(u + v, 0) / c * p)
        return p

    def logprob_line(self, line: str, with_eos: bool = True) -> Tuple[float, List[float]]:
        """返回（总对数概率，逐字意外度 surprisal（bit））。"""
        u, v = self.BOS, self.BOS
        surpr: List[float] = []
        total = 0.0
        for w in line + (self.EOS if with_eos else ""):
            p = self.prob(w, u, v)
            lp = math.log(p)
            total += lp
            if w != self.EOS:
                surpr.append(-lp / math.log(2))
            u, v = v, w
        return total, surpr

    def perplexity(self, lines: Sequence[str]) -> float:
        tot, n = 0.0, 0
        for ln in lines:
            lp, s = self.logprob_line(ln)
            tot += lp
            n += len(s) + 1
        return math.exp(-tot / n) if n else float("inf")


# ══════════════════════════════════════════════════════════════════
# 2. PPMI 分布式语义空间
# ══════════════════════════════════════════════════════════════════

def _l2(vec: Dict[str, float]) -> Dict[str, float]:
    n = math.sqrt(sum(x * x for x in vec.values()))
    return {k: x / n for k, x in vec.items()} if n > 0 else {}


def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(x * b.get(k, 0.0) for k, x in a.items())
    na = math.sqrt(sum(x * x for x in a.values()))
    nb = math.sqrt(sum(x * x for x in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class SemanticSpace:
    def __init__(self):
        self.vectors: Dict[str, Dict[str, float]] = {}   # 字 → 单位化稀疏 PPMI 向量
        self.freq: Dict[str, int] = {}
        self.total = 0
        self._inv: Optional[Dict[str, List[Tuple[str, float]]]] = None

    def fit(self, lines: Iterable[str], min_count: int = 8, window: int = 3,
            topk: int = 96, alpha: float = 0.75) -> "SemanticSpace":
        lines = [ln for ln in lines if ln]
        freq = Counter("".join(lines))
        vocab = {c for c, n in freq.items() if n >= min_count}
        sep = "|" * window
        table = {ord(c): "|" for c in freq if c not in vocab}
        s = sep.join(ln.translate(table) for ln in lines)
        pair: Counter = Counter()
        for k in range(1, window + 1):
            pair.update(map(operator.add, s, s[k:]))
        co: Dict[str, Counter] = defaultdict(Counter)
        for ab, n in pair.items():
            a, b = ab[0], ab[1]
            if a == "|" or b == "|" or a == b:
                continue
            co[a][b] += n
            co[b][a] += n
        row_sum = {a: sum(c.values()) for a, c in co.items()}
        ctx_alpha = {b: (sum(co[b].values()) ** alpha) for b in co}
        z_alpha = sum(ctx_alpha.values()) or 1.0
        total = sum(row_sum.values()) or 1
        vectors = {}
        for a, ctxs in co.items():
            ra = row_sum[a]
            scored = []
            for b, n in ctxs.items():
                pmi = math.log((n / total) / ((ra / total) * (ctx_alpha[b] / z_alpha)))
                if pmi > 0:
                    scored.append((pmi, b))
            scored.sort(key=lambda x: (-x[0], x[1]))
            vectors[a] = _l2({b: round(w, 5) for w, b in scored[:topk]})
        self.vectors = vectors
        self.freq = {c: freq[c] for c in vocab}
        self.total = sum(self.freq.values())
        self._inv = None
        return self

    def vec(self, ch: str) -> Dict[str, float]:
        return self.vectors.get(ch) or self.vectors.get(t2s(ch)) or {}

    def sif(self, ch: str, a: float = 1e-3) -> float:
        """SIF 权重 a/(a+p(w))：高频虚字自动降权（Arora 等 2017）。"""
        p = self.freq.get(ch, 0) / (self.total or 1)
        return a / (a + p)

    def text_vector(self, text: str, exclude: Iterable[str] = ()) -> Dict[str, float]:
        ex = set(exclude)
        acc: Dict[str, float] = defaultdict(float)
        for ch in clean_line(text):
            if ch in ex:
                continue
            v = self.vec(ch)
            if not v:
                continue
            w = self.sif(ch)
            for k, x in v.items():
                acc[k] += w * x
        return _l2(dict(acc))

    def similarity(self, a: str, b: str) -> float:
        return cosine(self.vec(a), self.vec(b))

    def _inverted(self) -> Dict[str, List[Tuple[str, float]]]:
        if self._inv is None:
            inv: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
            for w, v in self.vectors.items():
                for k, x in v.items():
                    inv[k].append((w, x))
            self._inv = dict(inv)
        return self._inv

    def neighbors_of_vector(self, q: Dict[str, float], k: int = 10,
                            exclude: Iterable[str] = ()) -> List[Tuple[str, float]]:
        inv = self._inverted()
        scores: Dict[str, float] = defaultdict(float)
        for ctx, x in q.items():
            for w, y in inv.get(ctx, ()):
                scores[w] += x * y
        ex = set(exclude)
        ranked = sorted(((s, w) for w, s in scores.items() if w not in ex),
                        key=lambda t: (-t[0], t[1]))
        return [(w, round(s, 4)) for s, w in ranked[:k]]

    def neighbors(self, ch: str, k: int = 10) -> List[Tuple[str, float]]:
        ch = t2s(ch)
        return self.neighbors_of_vector(self.vec(ch), k=k, exclude={ch})


# ══════════════════════════════════════════════════════════════════
# 3. 位置先验 P(字 | 句长, 位置)
# ══════════════════════════════════════════════════════════════════

class PositionalPrior:
    def __init__(self):
        self.counts: Dict[str, Dict[str, int]] = {}  # "7:3" → Counter
        self.totals: Dict[str, int] = {}
        self.unigram: Dict[str, int] = {}
        self.n_unigram = 0

    def fit(self, lines: Iterable[str]) -> "PositionalPrior":
        counts: Dict[str, Counter] = defaultdict(Counter)
        uni: Counter = Counter()
        for ln in lines:
            if len(ln) in (5, 7):
                for i, ch in enumerate(ln):
                    counts[f"{len(ln)}:{i}"][ch] += 1
                uni.update(ln)
        self.counts = {k: dict(v) for k, v in counts.items()}
        self.totals = {k: sum(v.values()) for k, v in counts.items()}
        self.unigram = dict(uni)
        self.n_unigram = sum(uni.values())
        return self

    def logprob(self, ch: str, length: int, pos: int, beta: float = 50.0) -> float:
        key = f"{length}:{pos}"
        n = self.totals.get(key, 0)
        p_uni = (self.unigram.get(ch, 0) + 0.5) / (self.n_unigram + 0.5 * 8000)
        c = self.counts.get(key, {}).get(ch, 0)
        return math.log((c + beta * p_uni) / (n + beta))

    def log_ratio(self, ch: str, length: int, pos: int) -> float:
        """位置偏好：log P(字|位置) − log P(字)（>0 表示该字偏好此位置）。"""
        p_uni = (self.unigram.get(ch, 0) + 0.5) / (self.n_unigram + 0.5 * 8000)
        return self.logprob(ch, length, pos) - math.log(p_uni)


# ══════════════════════════════════════════════════════════════════
# 4. 时代×文体统计归属（多项式朴素贝叶斯）
# ══════════════════════════════════════════════════════════════════

def _feats(text: str) -> List[str]:
    out: List[str] = []
    for ln in text.split("\n"):
        s = clean_line(ln)
        out.extend(s)
        out.extend(map(operator.add, s, s[1:]))
    return out


def is_reserved(pid: str, mod: int = 10) -> bool:
    """评测预留切分（md5(poem_id)%10==0，确定性）：在**任何**模型训练之前预留，
    语言模型/语义空间/位置先验/文体分类/能量模型/情感融合都不见这部分作品，
    全部留出指标只在此集合上报告（防记忆泄漏把流畅度特征虚高）。"""
    return int(hashlib.md5(pid.encode("utf-8")).hexdigest()[:8], 16) % mod == 0


_holdout = is_reserved


def reserved_fold(pid: str) -> int:
    """预留集内部再二分（0=能量/融合模型训练，1=评测）：两半都从未进入
    语言模型/语义空间训练，判别器学到的是「未见作品」上的特征分布，
    不会把对训练集的记忆（流畅度虚高）当成诗性信号。"""
    return (int(hashlib.md5(pid.encode("utf-8")).hexdigest()[:8], 16) // 10) % 2


class StyleClassifier:
    def __init__(self):
        self.classes: List[str] = []
        self.log_prior: Dict[str, float] = {}
        self.counts: Dict[str, Dict[str, int]] = {}
        self.totals: Dict[str, int] = {}
        self.vocab_size = 1
        self.global_counts: Dict[str, int] = {}
        self.global_total = 0
        self.mu = 500.0
        self.heldout: Dict = {}

    def fit(self, poems: Sequence, min_class: int = 80, min_feat: int = 2) -> "StyleClassifier":
        by_cls = Counter(register_of(p) for p in poems)
        self.classes = sorted(c for c, n in by_cls.items() if n >= min_class)
        keep = set(self.classes)
        train = [p for p in poems if register_of(p) in keep and not _holdout(p.poem_id)]
        test = [p for p in poems if register_of(p) in keep and _holdout(p.poem_id)]
        counts: Dict[str, Counter] = {c: Counter() for c in self.classes}
        n_docs: Counter = Counter()
        for p in train:
            c = register_of(p)
            counts[c].update(_feats(p.text))
            n_docs[c] += 1
        glob: Counter = Counter()
        for c in self.classes:
            glob.update(counts[c])
        vocab = {f for f, n in glob.items() if n >= min_feat}
        self.counts = {c: {f: n for f, n in counts[c].items() if f in vocab} for c in self.classes}
        self.totals = {c: sum(self.counts[c].values()) for c in self.classes}
        self.vocab_size = len(vocab) + 1
        self.global_counts = {f: n for f, n in glob.items() if f in vocab}
        self.global_total = sum(self.global_counts.values())
        nd = sum(n_docs.values()) or 1
        self.log_prior = {c: math.log((n_docs[c] + 1) / (nd + len(self.classes))) for c in self.classes}
        correct = 0
        confusion: Dict[str, Counter] = defaultdict(Counter)
        for p in test:
            pred = self.predict(p.text)["label"]
            gold = register_of(p)
            confusion[gold][pred] += 1
            correct += pred == gold
        recall = {g: round(cnt[g] / sum(cnt.values()), 3) for g, cnt in sorted(confusion.items())}
        self.heldout = {"n": len(test), "accuracy": round(correct / len(test), 4) if test else None,
                        "macro_recall": round(sum(recall.values()) / len(recall), 4) if recall else None,
                        "per_class_recall": recall,
                        "smoothing": f"Dirichlet 回退全局分布（μ={self.mu:g}），抑制小类偏置",
                        "split": "md5(poem_id)%10==0 留出，确定性"}
        return self

    def _loglik(self, c: str, f: str) -> float:
        # Dirichlet 平滑：未见特征回退到全局分布，而不是加性常数
        # （加性平滑会让小语料类对未见特征给出更高概率，系统性吸走大类样本）
        p_glob = (self.global_counts.get(f, 0) + 0.5) / (self.global_total + 0.5 * self.vocab_size)
        return math.log((self.counts[c].get(f, 0) + self.mu * p_glob) / (self.totals[c] + self.mu))

    def predict(self, text: str, explain: int = 0) -> Dict:
        feats = _feats(text)
        if not self.classes:
            return {"label": "", "posterior": {}}
        scores = {c: self.log_prior[c] + sum(self._loglik(c, f) for f in feats) for c in self.classes}
        m = max(scores.values())
        z = sum(math.exp(s - m) for s in scores.values())
        post = {c: math.exp(s - m) / z for c, s in scores.items()}
        ranked = sorted(post.items(), key=lambda kv: -kv[1])
        out = {"label": ranked[0][0],
               "posterior": {c: round(p, 4) for c, p in ranked[:4]}}
        if explain and len(ranked) > 1:
            top, second = ranked[0][0], ranked[1][0]
            contrib = Counter()
            for f in feats:
                contrib[f] += self._loglik(top, f) - self._loglik(second, f)
            out["evidence_features"] = [{"feature": f, "log_ratio": round(v, 3)}
                                        for f, v in contrib.most_common(explain) if v > 0]
            out["versus"] = second
        return out


# ══════════════════════════════════════════════════════════════════
# 5. 声情计量：韵脚声音 × 篇章情感
# ══════════════════════════════════════════════════════════════════

class SoundEmotion:
    def __init__(self):
        self.table: List[Dict] = []
        self.cond: Dict[str, Dict[str, float]] = {}   # sound_key → P(emotion | key)（平滑）
        self.prior: Dict[str, float] = {}
        self.n_poems = 0

    def fit(self, poems: Sequence, phonetic, min_joint: int = 12) -> "SoundEmotion":
        from ..lexicon import EMOTION_SURFACE, EMOTIONS
        cats = list(EMOTIONS)
        joint: Counter = Counter()
        n_key: Counter = Counter()
        n_emo: Counter = Counter()
        N = 0
        for p in poems:
            feet_lines = [clean_line(ln) for ln in p.lines[1::2]]
            feet_lines = [s for s in feet_lines if s]
            if len(feet_lines) < 2 or not p.emotions:
                continue
            # 防泄漏：韵脚字本身构成的情感标记不计入该情感
            leak = set()
            for s in feet_lines:
                for surface, cat in EMOTION_SURFACE:
                    if s.endswith(surface):
                        leak.add(cat)
            emos = [e for e in p.emotions if e in cats and e not in leak]
            if not emos:
                continue
            key_votes: Counter = Counter()
            for s in feet_lines:
                key_votes.update(phonetic.foot_sound_keys(s[-1]))
            keys = [k for k, v in key_votes.items() if v >= len(feet_lines) / 2.0]
            if not keys:
                continue
            N += 1
            n_key.update(keys)
            n_emo.update(emos)
            for k in keys:
                for e in emos:
                    joint[(k, e)] += 1
        self.n_poems = N
        rows = []
        for (k, e), a in joint.items():
            if a < min_joint:
                continue
            b, c = n_key[k] - a, n_emo[e] - a
            d = N - a - b - c
            exp_a = n_key[k] * n_emo[e] / N
            pmi = math.log2(a / exp_a) if exp_a else 0.0
            rows.append({"sound": k, "emotion": e, "joint": a, "expected": round(exp_a, 1),
                         "lift": round(a / exp_a, 3) if exp_a else None,
                         "pmi": round(pmi, 3), "g2": round(_g2(a, b, c, d), 2)})
        rows.sort(key=lambda r: (-r["g2"], r["sound"], r["emotion"]))
        self.table = rows
        self.prior = {e: (n_emo[e] + 1) / (sum(n_emo.values()) + len(cats)) for e in cats}
        cond = {}
        for k, nk in n_key.items():
            tot = sum(joint[(k, e)] for e in cats)
            cond[k] = {e: (joint[(k, e)] + 5 * self.prior[e]) / (tot + 5) for e in cats}
        self.cond = cond
        return self

    def significant(self, g2_min: float = 10.83, top: int = 20) -> List[Dict]:
        """G² ≥ 10.83 ≈ p<0.001（1 自由度）。正负关联均报告（lift<1 为回避）。"""
        return [r for r in self.table if r["g2"] >= g2_min][:top]


def _g2(a: float, b: float, c: float, d: float) -> float:
    n = a + b + c + d
    if n <= 0:
        return 0.0
    rows = (a + b, c + d)
    cols = (a + c, b + d)
    g = 0.0
    for obs, r, cl in ((a, rows[0], cols[0]), (b, rows[0], cols[1]),
                       (c, rows[1], cols[0]), (d, rows[1], cols[1])):
        e = r * cl / n
        if obs > 0 and e > 0:
            g += obs * math.log(obs / e)
    return 2.0 * g


# ══════════════════════════════════════════════════════════════════
# 模型束：训练 / 落盘 / 懒加载（语料指纹失效即重训）
# ══════════════════════════════════════════════════════════════════

class NesyModels:
    def __init__(self):
        self.lm = CharLM()
        self.sem = SemanticSpace()
        self.pos = PositionalPrior()
        self.style = StyleClassifier()
        self.sound_emotion = SoundEmotion()
        self.energy = None           # coupling.EnergyModel（训练后挂载）
        self.emotion_fusion = None   # coupling 融合权重
        self.meta: Dict = {}

    @classmethod
    def train(cls, poems: Sequence, verbose: bool = False, with_energy: bool = True) -> "NesyModels":
        from .phonetic import get_phonetic
        log = print if verbose else (lambda *a, **k: None)
        m = cls()
        t0 = time.time()
        train = [p for p in poems if not is_reserved(p.poem_id)]
        shi_lines = [clean_line(ln) for p in train if p.genre not in SHI_EXCLUDE_GENRES
                     for ln in p.lines]
        shi_lines = [s for s in shi_lines if 2 <= len(s) <= 12]
        all_lines = [s for s in (clean_line(ln) for p in train for ln in p.lines) if s]
        timings = {}
        t = time.time(); m.lm.fit(shi_lines); timings["char_lm"] = round(time.time() - t, 2)
        log(f"  · 字三元语言模型（KN）：{len(shi_lines)} 句 / 字表 {len(m.lm.vocab)}")
        t = time.time(); m.sem.fit(all_lines); timings["semantic_space"] = round(time.time() - t, 2)
        log(f"  · PPMI 语义空间：{len(m.sem.vectors)} 字")
        t = time.time(); m.pos.fit(shi_lines); timings["positional"] = round(time.time() - t, 2)
        t = time.time(); m.style.fit(poems); timings["style"] = round(time.time() - t, 2)
        log(f"  · 时代×文体归属：{len(m.style.classes)} 类，留出准确率 {m.style.heldout.get('accuracy')}")
        t = time.time(); m.sound_emotion.fit(train, get_phonetic()); timings["sound_emotion"] = round(time.time() - t, 2)
        log(f"  · 声情计量：{m.sound_emotion.n_poems} 首入样，显著关联 "
            f"{len(m.sound_emotion.significant(top=999))} 组")
        m.meta = {"version": MODEL_VERSION, "n_poems": len(poems),
                  "n_train_poems": len(train), "n_reserved_poems": len(poems) - len(train),
                  "split": "md5(poem_id)%10==0 预留为评测集（全部模型训练前切分）",
                  "n_shi_lines": len(shi_lines), "n_all_lines": len(all_lines),
                  "timings_sec": timings}
        if with_energy:
            from .coupling import EmotionFusion, EnergyModel
            t = time.time()
            m.energy = EnergyModel.train(poems, m)
            timings["energy_model"] = round(time.time() - t, 2)
            log(f"  · 诗性能量模型（真伪对比自监督）：留出 AUC {m.energy.report.get('auc_heldout')}")
            t = time.time()
            m.emotion_fusion = EmotionFusion.calibrate(poems, m)
            timings["emotion_fusion"] = round(time.time() - t, 2)
            log(f"  · 多通道情感融合权重：{m.emotion_fusion.weights}")
        m.meta["timings_sec"]["total"] = round(time.time() - t0, 2)
        return m

    def summary(self) -> Dict:
        """可审计的训练摘要：规模、耗时、留出评测（不含模型参数本身）。"""
        out = {"meta": self.meta,
               "char_lm": {"vocab": len(self.lm.vocab), "tokens": self.lm.n_tokens, "discount": self.lm.D},
               "semantic_space": {"n_chars": len(self.sem.vectors)},
               "style": {"classes": list(self.style.classes), "heldout": self.style.heldout},
               "sound_emotion": {"n_poems": self.sound_emotion.n_poems,
                                 "significant": self.sound_emotion.significant(top=10)}}
        if self.energy is not None:
            r = self.energy.report
            out["energy"] = {k: r.get(k) for k in ("auc_heldout", "n_train", "n_test", "ablation",
                                                    "weights", "protocol")}
        if self.emotion_fusion is not None:
            out["emotion_fusion"] = {"temperature": self.emotion_fusion.temperature,
                                     **self.emotion_fusion.report}
        return out

    def save(self, fingerprint: str = "") -> None:
        NESY_DIR.mkdir(parents=True, exist_ok=True)
        self.meta["fingerprint"] = fingerprint
        tmp = MODEL_FILE.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(MODEL_FILE)

    @staticmethod
    def load(fingerprint: str = "") -> Optional["NesyModels"]:
        try:
            with MODEL_FILE.open("rb") as fh:
                m = pickle.load(fh)
        except (OSError, pickle.PickleError, EOFError, AttributeError, ImportError):
            return None
        if not isinstance(m, NesyModels) or m.meta.get("version") != MODEL_VERSION:
            return None
        if fingerprint and m.meta.get("fingerprint") != fingerprint:
            return None
        return m


_models: Optional[NesyModels] = None


def corpus_fingerprint() -> str:
    from ..apps.engine import Engine
    return MODEL_VERSION + "|" + Engine._corpus_fingerprint()


def get_models(poems: Optional[Sequence] = None, build: bool = True) -> NesyModels:
    """懒加载：落盘模型指纹相符则载入，否则用语料重训并落盘。"""
    global _models
    if _models is not None:
        return _models
    fp = corpus_fingerprint()
    m = NesyModels.load(fp)
    if m is None:
        if not build:
            raise RuntimeError("NeSy 模型未训练：请运行 `python3 -m hermes_poetry nesy-train`")
        if poems is None:
            from ..apps.engine import get_engine
            poems = get_engine().poems
        m = NesyModels.train(poems)
        m.save(fp)
    _models = m
    return m


def set_models(m: Optional[NesyModels]) -> None:
    global _models
    _models = m
