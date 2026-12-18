"""音韵通道（Phonetic channel）：《广韵》音系 → 可计量的声学/音系特征。

既有 extract/phonology.py 只用到「平仄 + 韵目」。本模块把同一份《广韵》
字音表展开为完整的中古音系特征束（全部为确定性 B 层计量）：

  * 四声：平 / 上 / 去 / 入（不只二分平仄——入声的短促感是声情分析的关键）；
  * 声母（三十六字母 + 广韵分化）→ 发音部位（唇/舌头/舌上/齿头/正齿/牙/喉/半舌/半齿）
    与清浊（全清/次清/全浊/次浊）；
  * 韵系 → 十六摄、等第（一二三四等 → 洪音/细音）、开合；
  * 韵尾类：阴声（元音收尾）/ 阳声（-m/-n/-ŋ 鼻音）/ 入声（-p/-t/-k 塞音）。

在此之上计算诗学音韵现象：双声（相邻字同声母）、叠韵（相邻字同韵系）、
叠字、声调熵、入声密度、韵脚洪细与鼻韵比例——这些是「声情」（sound-
emotion）研究的可复算底座。多音字保留全部读音并按等权分摊（不静默取首），
与全系统「两读」口径一致。
"""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

from .. import config
from ..textutil import cjk_chars, strip_brackets, t2s

# ── 声母 → 发音部位 / 清浊（传统等韵学口径）────────────────────────────
_PLACE = {}
for _place, _inits in {
    "唇音": "幫滂並明非敷奉微",
    "舌头": "端透定泥",
    "舌上": "知徹澄孃",
    "齿头": "精清從心邪",
    "正齿": "莊初崇生俟章昌船書常",
    "牙音": "見溪羣疑",
    "喉音": "影曉匣云以",
    "半舌": "來",
    "半齿": "日",
}.items():
    for _c in _inits:
        _PLACE[_c] = _place

_MANNER = {}
for _m, _inits in {
    "全清": "幫非端知精心莊生章書見影曉",
    "次清": "滂敷透徹清初昌溪",
    "全浊": "並奉定澄從邪崇俟船常羣匣",
    "次浊": "明微泥孃來日疑云以",
}.items():
    for _c in _inits:
        _MANNER[_c] = _m

# ── 韵系（以平声或入声韵名标识）→ 十六摄 ─────────────────────────────
_SHE = {}
for _she, _yuns in {
    "通": "東冬鍾屋沃燭",
    "江": "江覺",
    "止": "支脂之微",
    "遇": "魚虞模",
    "蟹": "齊佳皆灰咍祭泰夬廢",
    "臻": "眞真諄臻文欣魂痕質術櫛物迄沒麧",
    "山": "元寒桓刪山先仙月曷末黠鎋屑薛",
    "效": "蕭宵肴豪",
    "果": "歌戈",
    "假": "麻",
    "宕": "陽唐藥鐸",
    "梗": "庚耕清青陌麥昔錫",
    "曾": "蒸登職德",
    "流": "尤侯幽",
    "深": "侵緝",
    "咸": "覃談鹽添咸銜嚴凡合盍葉怗洽狎業乏",
}.items():
    for _y in _yuns:
        _SHE[_y] = _she

# 摄 → 韵尾（阳声/入声同部位配对：-ŋ/-k，-n/-t，-m/-p）
_SHE_CODA = {"通": "ng", "江": "ng", "宕": "ng", "梗": "ng", "曾": "ng",
             "臻": "n", "山": "n", "深": "m", "咸": "m"}
_RU_CODA = {"ng": "k", "n": "t", "m": "p"}

# 韵系 → 等第（显式标注「一二三」者以标注为准；重纽 A/B 属三等）
_GRADE = {}
for _g, _yuns in {
    1: "冬模泰灰咍魂痕寒桓豪歌唐登侯覃談沃沒麧曷末鐸德合盍",
    2: "江佳皆夬刪山肴耕咸銜覺黠鎋麥洽狎",
    3: "鍾支脂之微魚虞祭廢眞真諄臻文欣元仙宵陽清蒸尤幽侵鹽嚴凡燭質術櫛物迄月薛藥昔職緝葉業乏",
    4: "齊先蕭青添屑錫怗",
}.items():
    for _y in _yuns:
        _GRADE[_y] = _g

_TONE_OF_YUN: Dict[str, str] = {}
for _tone, _names in {
    "平": "東冬鍾江支脂之微魚虞模齊佳皆灰咍真眞諄臻文欣元魂痕寒桓刪山先仙蕭宵肴豪歌戈麻陽唐庚耕清青蒸登尤侯幽侵覃談鹽添咸銜嚴凡",
    "上": "董腫講紙旨止尾語麌姥薺蟹駭賄海軫準吻隱阮混很旱緩潸產銑獮篠小巧晧哿果馬養蕩梗耿靜迥拯等有厚黝寑感敢琰忝豏檻儼范湩",
    "去": "送宋用絳寘至志未御遇暮霽祭泰卦怪夬隊代廢震稕問焮願慁恨翰換諫襉襇霰線嘯笑效號号箇過禡漾宕映諍勁徑證嶝宥候幼沁勘闞豔㮇陷鑑釅梵櫬",
    "入": "屋沃燭覺質術櫛物迄月沒曷末黠鎋屑薛藥鐸陌麥昔錫職德緝合盍葉怗洽狎業乏麧",
}.items():
    for _n in _names:
        _TONE_OF_YUN[_n] = _tone

TONES4 = ("平", "上", "去", "入")
PLACES = ("唇音", "舌头", "舌上", "齿头", "正齿", "牙音", "喉音", "半舌", "半齿")
MANNERS = ("全清", "次清", "全浊", "次浊")
CODA_CLASSES = ("阴声", "阳声", "入声")


def _base_yunxi(raw: str) -> str:
    """「仙A開」「東一」「庚三合」→ 韵系基名（仙/東/庚）。"""
    return "".join(ch for ch in raw if ch not in "AB一二三四開合") or raw


def _grade_of(raw: str, base: str) -> Optional[int]:
    for mark, g in (("一", 1), ("二", 2), ("三", 3), ("四", 4)):
        if mark in raw:
            return g
    return _GRADE.get(base)


class PhoneticEncoder:
    """字 → 中古音系特征束列表（多音字保留全部读音）。"""

    def __init__(self):
        self._readings: Dict[str, List[Dict]] = {}
        syl_path = config.RAW_DIR / "ytenx" / "guangyun_syllables.tsv"
        chars_path = config.RAW_DIR / "ytenx" / "guangyun_chars.tsv"
        if not (syl_path.exists() and chars_path.exists()):
            return
        syl: Dict[str, Dict] = {}
        with syl_path.open(encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) < 6:
                    continue
                initial, yunxi_raw, yun_raw = p[2], p[3], p[4]
                yun = yun_raw.rstrip("AB")
                tone = _TONE_OF_YUN.get(yun)
                base = _base_yunxi(yunxi_raw)
                she = _SHE.get(base, "")
                if tone is None or not she:
                    continue
                coda = _SHE_CODA.get(she, "")
                if tone == "入":
                    coda = _RU_CODA.get(coda, "k")
                    coda_class = "入声"
                else:
                    coda_class = "阳声" if coda else "阴声"
                grade = _grade_of(yunxi_raw, base)
                syl[p[0]] = {
                    "tone4": tone, "initial": initial,
                    "place": _PLACE.get(initial, ""), "manner": _MANNER.get(initial, ""),
                    "yunxi": base, "yun": yun, "she": she,
                    "coda": coda or "V", "coda_class": coda_class,
                    "grade": grade or 0,
                    "hongxi": ("洪" if grade in (1, 2) else "细" if grade in (3, 4) else ""),
                    "kaihe": ("合" if "合" in yunxi_raw else "开" if "開" in yunxi_raw else ""),
                }
        with chars_path.open(encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) < 2 or p[1] not in syl:
                    continue
                entry = syl[p[1]]
                for key in {p[0], t2s(p[0])}:
                    lst = self._readings.setdefault(key, [])
                    if entry not in lst:
                        lst.append(entry)

    @property
    def ready(self) -> bool:
        return bool(self._readings)

    def readings(self, ch: str) -> List[Dict]:
        return self._readings.get(ch) or self._readings.get(t2s(ch)) or []

    # ── 单字：分布式特征（多音等权分摊）──────────────────────────────
    def char_distribution(self, ch: str) -> Dict[str, float]:
        rs = self.readings(ch)
        if not rs:
            return {}
        w = 1.0 / len(rs)
        out: Dict[str, float] = {}
        for r in rs:
            for key in ("tone4", "place", "manner", "coda_class", "she", "hongxi", "kaihe"):
                v = r.get(key)
                if v:
                    k = f"{key}:{v}"
                    out[k] = out.get(k, 0.0) + w
        return out

    def tone4(self, ch: str) -> str:
        tones = {r["tone4"] for r in self.readings(ch)}
        if not tones:
            return "无考"
        return next(iter(tones)) if len(tones) == 1 else "多读"

    def _attr_set(self, ch: str, key: str) -> set:
        return {r[key] for r in self.readings(ch) if r.get(key)}

    # ── 相邻字诗学音韵现象 ─────────────────────────────────────────
    def pair_relations(self, a: str, b: str) -> List[str]:
        rel = []
        if a == b:
            return ["叠字"]
        ia, ib = self._attr_set(a, "initial"), self._attr_set(b, "initial")
        ya, yb = self._attr_set(a, "yunxi"), self._attr_set(b, "yunxi")
        if ia and ib and ia & ib:
            rel.append("双声")
        if ya and yb and ya & yb:
            rel.append("叠韵")
        return rel

    def line_profile(self, line: str) -> Dict:
        chars = cjk_chars(strip_brackets(line))
        agg: Counter = Counter()
        unknown = 0
        for c in chars:
            d = self.char_distribution(c)
            if not d:
                unknown += 1
            agg.update(d)
        pairs = []
        for i, (a, b) in enumerate(zip(chars, chars[1:])):
            rel = self.pair_relations(a, b)
            if rel:
                pairs.append({"pos": i + 1, "chars": a + b, "relations": rel})
        return {"chars": len(chars), "unknown": unknown, "dist": dict(agg), "pairs": pairs,
                "tone4_seq": [self.tone4(c) for c in chars]}

    def poem_profile(self, lines: Sequence[str]) -> Dict:
        """全篇音韵画像：数值特征（供耦合层）+ 可读现象清单（供解释层）。"""
        n_chars = 0
        agg: Counter = Counter()
        pair_slots = 0
        phenomena: List[Dict] = []
        rel_count: Counter = Counter()
        tone_seq_all: List[str] = []
        for li, ln in enumerate(lines):
            lp = self.line_profile(ln)
            n_chars += lp["chars"] - lp["unknown"]
            agg.update(lp["dist"])
            pair_slots += max(0, lp["chars"] - 1)
            tone_seq_all += lp["tone4_seq"]
            for pr in lp["pairs"]:
                for r in pr["relations"]:
                    rel_count[r] += 1
                phenomena.append({"line": li + 1, **pr})
        denom = float(n_chars) or 1.0
        tone_d = {t: agg.get(f"tone4:{t}", 0.0) / denom for t in TONES4}
        coda_d = {c: agg.get(f"coda_class:{c}", 0.0) / denom for c in CODA_CLASSES}
        place_d = {p: agg.get(f"place:{p}", 0.0) / denom for p in PLACES}
        manner_d = {m: agg.get(f"manner:{m}", 0.0) / denom for m in MANNERS}
        hong = agg.get("hongxi:洪", 0.0)
        xi = agg.get("hongxi:细", 0.0)
        feet = self.rhyme_feet_profile(lines)
        slots = float(pair_slots) or 1.0
        return {
            "n_chars": n_chars,
            "tone4_distribution": _round(tone_d),
            "coda_distribution": _round(coda_d),
            "place_distribution": _round(place_d),
            "manner_distribution": _round(manner_d),
            "tone_entropy": round(_entropy(tone_d.values()), 4),
            "place_entropy": round(_entropy(place_d.values()), 4),
            "hong_ratio": round(hong / (hong + xi), 4) if (hong + xi) else None,
            "alliteration_rate": round(rel_count["双声"] / slots, 4),
            "assonance_rate": round(rel_count["叠韵"] / slots, 4),
            "reduplication_rate": round(rel_count["叠字"] / slots, 4),
            "phenomena": phenomena[:40],
            "rhyme_feet": feet,
            "tone4_sequence": tone_seq_all,
        }

    def rhyme_feet_profile(self, lines: Sequence[str]) -> Dict:
        """偶数句韵脚的音色：韵尾类/摄/洪细（声情分析的核心观测）。"""
        feet = [cjk_chars(strip_brackets(ln))[-1] for ln in lines[1::2]
                if cjk_chars(strip_brackets(ln))]
        dist: Counter = Counter()
        for f in feet:
            dist.update({k: v for k, v in self.char_distribution(f).items()
                         if k.split(":")[0] in ("coda_class", "she", "hongxi", "tone4")})
        n = float(len(feet)) or 1.0
        top_she = sorted(((k[4:], v) for k, v in dist.items() if k.startswith("she:")),
                         key=lambda kv: -kv[1])[:2]
        return {"feet": feet,
                "coda_class": _round({c: dist.get(f"coda_class:{c}", 0.0) / n for c in CODA_CLASSES}),
                "tone4": _round({t: dist.get(f"tone4:{t}", 0.0) / n for t in TONES4}),
                "hong_ratio": round(dist.get("hongxi:洪", 0.0) / n, 4),
                "dominant_she": [s for s, _ in top_she]}

    def foot_sound_keys(self, ch: str) -> List[str]:
        """韵脚字的离散声音标签（声情统计的观测变量）。"""
        rs = self.readings(ch)
        keys = set()
        for r in rs:
            keys.add(f"韵尾:{r['coda_class']}")
            keys.add(f"摄:{r['she']}")
            if r["hongxi"]:
                keys.add(f"洪细:{r['hongxi']}")
        return sorted(keys)


def _entropy(probs) -> float:
    ps = [p for p in probs if p > 0]
    s = sum(ps)
    if s <= 0:
        return 0.0
    return -sum((p / s) * math.log2(p / s) for p in ps)


def _round(d: Dict[str, float]) -> Dict[str, float]:
    return {k: round(v, 4) for k, v in d.items()}


_encoder: Optional[PhoneticEncoder] = None


def get_phonetic() -> PhoneticEncoder:
    global _encoder
    if _encoder is None:
        _encoder = PhoneticEncoder()
    return _encoder


@lru_cache(maxsize=65536)
def tone_class(ch: str) -> str:
    """平 / 仄 / 两读 / 无考（复用全系统口径，带缓存供解码器高频调用）。"""
    from ..extract.phonology import get_phonology
    return get_phonology().ping_ze(ch)
