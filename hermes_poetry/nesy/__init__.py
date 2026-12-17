"""hermes_poetry.nesy —— 神经-符号耦合（Neuro-Symbolic Coupling）诗学智能体。

四个感知通道 × 两种范式，在显式的耦合层里互相约束：

  通道           符号侧（可解释规则）                  亚符号侧（语料统计习得）
  ─────────────────────────────────────────────────────────────────────────
  音韵 phonetic  《广韵》四声/声纽/摄/等/开合/韵尾，    四声熵、入声比、双声叠韵率、
                 近体严格位、平水韵                     声情 PMI/G² 关联表
  语义 semantic  意象/情感词库                          PPMI 字向量 + SIF 句向量、
                                                        意象→情感条件分布、Rocchio 原型
  语言 linguistic 句读节奏模板、虚词/口语标记、         凝聚度 PMI 切分、范畴 kNN 传播、
                 合掌禁忌                               多通道对仗打分
  统计 statistical —                                    KN 字三元语言模型、位置先验、
                                                        时代×文体 Dirichlet 朴素贝叶斯

  耦合（coupling.py）
    * EnergyModel   System 1：真诗 vs 五类扰动的 IRLS 逻辑回归，留出集 AUC + 通道消融
    * SoftLogic     System 2：Łukasiewicz 软逻辑（PSL 铰链语义），含从统计诱导的规则
    * EmotionFusion 多通道对数线性池化，权重网格校准，JS 散度度量通道一致性
  生成（decoder.py / verifiers.py）
    * 约束程序 → 符号硬掩码下的集束搜索 → 验证器栈 → 最小编辑修复 → 能量重排
  运行框架（harness.py）
    * perceive→ground→infer→act→verify→repair→report，黑板 + 事件链哈希 + 元认知升级

全部纯标准库实现；模型训练约 30 秒，落盘于 data/poetry/nesy/models.pkl，按语料指纹失效。
"""
from .distributional import MODEL_VERSION, NesyModels, corpus_fingerprint, get_models, set_models
from .features import CHANNEL_CN, CHANNELS, FEATURES, FeatureExtractor
from .harness import HarnessConfig, NeSyHarness, get_harness
from .phonetic import PhoneticEncoder, get_phonetic

__all__ = [
    "MODEL_VERSION", "NesyModels", "corpus_fingerprint", "get_models", "set_models",
    "CHANNEL_CN", "CHANNELS", "FEATURES", "FeatureExtractor",
    "HarnessConfig", "NeSyHarness", "get_harness",
    "PhoneticEncoder", "get_phonetic",
]
