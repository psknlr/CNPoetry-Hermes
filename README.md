# Hermes-CNPoetry（诗海赫尔墨斯）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/psknlr/CNPoetry-Hermes/blob/main/notebooks/CNPoetry_Hermes_Colab.ipynb)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.9-12669e)](https://www.python.org/)
[![Zero Dependency](https://img.shields.io/badge/dependencies-0-3d6b52)](#快速开始)
[![License: MIT](https://img.shields.io/badge/license-MIT-a63a2b)](THIRD_PARTY_NOTICES.md)

**中华古典诗词自主规则挖掘与 Skill 生成系统** —— 把古典诗词语料转化为一个
可回源、可推理、可比较、可教学、可研究、可调用的规则系统与多智能体。

**▶ 一键在线体验：[打开 Colab 笔记本](https://colab.research.google.com/github/psknlr/CNPoetry-Hermes/blob/main/notebooks/CNPoetry_Hermes_Colab.ipynb)** ——
零依赖跑通全流水线（约 1–2 分钟），体验检索/诗境/格律/训诂/智能体合议/创作实验室/
飞花令，在 Colab 中直接打开中国风 Web 控制台，并可经 **ngrok 一键映射为公开链接**分享。

研发机构：**医哲未来人工智能研究院（IMPF-AI）**

> 架构参照 [Shanghan-Hermes（伤寒-赫尔墨斯）](https://github.com/pariskang/Shanghan-Hermes)：
> 同一套「证据优先」设计理念，从《伤寒论》条文域完整移植到古典诗词域。

```text
chinese-poetry 原始语料 → 作品级归一化（简繁双轨）→ 格律计量层
→ 意象/情感/题材规则挖掘 → 自主审核闸门（逐字回源）→ 跨诗归纳
→（意象档案｜词牌定格｜诗人档案｜韵伴聚类｜互文检测）
→ Hermes Skill 编译 → 检索/荐诗/对比/教学/研究/多智能体合议多端调用
→ 神经-符号耦合层（音韵×语义×语言×统计 四通道 · 能量/软逻辑双系统 · 约束生成 harness）
→ 迭代优化回路（评审 → 文本梯度 → 本地算子/大模型提议 → 守门 → 约束支配选择）
```

> **新增：神经-符号耦合诗学智能体（NeSy Harness）**——四通道感知（《广韵》音系、
> PPMI 语义、节奏/对仗、KN 语言模型与文体分布）× 双系统耦合（自监督诗性能量 +
> Łukasiewicz 软逻辑，含统计诱导规则）× 约束生成（符号掩码解码 → 验证器 → 修复 →
> 能量重排）。留出集消融：耦合 AUC 0.834（仅亚符号 0.641）；多通道情感融合 0.377
> （单通道 ≤0.310）；约束生成硬约束通过率 100%，无约束统计解码 0%。
> **迭代优化**：harness 第八阶段 `optimize`。符号-统计评审产出带坐标的「文本梯度」，
> 本地算子（UCB 分配）或大模型（OPRO 式历史轨迹提示）据此提议，经验证器守门、按约束支配
> 选择，逐轮推进。大模型有调用预算、信任降级和停滞升级。同评测预算下，评审分对多采样取优
> 8/8 全胜，4-gram 袭用率减半。但 S1 诗性没有上升，这一点已如实写入文档。
> 设计、全部实验与诚实边界见 **[docs/NESY.md](docs/NESY.md)**。

## 核心原则

> 无原文，不成论断。无篇目编号，不成证据。无证据链，不成回答。
> 意象规则必须逐字回源到具体诗句；回源失败直接进入 rejected/。
> 论断必须区分证据层级；韵伴聚类与词牌定格是语料归纳，不得冒称韵书词谱权威。
> 智能体不得杜撰诗句、不得张冠李戴、不得把生成内容伪托为古人作品。

这些不是口号，而是流水线中的硬性闸门：每条规则的 `evidence_span` 必须逐字
存在于对应作品（简繁异体折叠后判定）；证据回源失败的规则直接进入
`rejected/`；对抗性测试（`tests/test_review.py`）注入伪造证据、错误篇目、
否定语境情感、强度虚标与后世套语，并断言其被拒绝或修复降级。

## 证据分级（贯穿全系统）

| 层级 | 含义 | 来源 |
|---|---|---|
| **A 原文** | 语料原文直录 | chinese-poetry 各集子 |
| **B 计量** | 确定性算法可复算的形式事实 | 句式/体裁判定/韵脚位置/韵伴聚类/**平仄与韵部（依《广韵》）** |
| **C 旁证** | 集内注释、作者小传、白话导读、字义训诂 | 花间集/南唐二主词 notes、全唐诗小传、水墨唐诗、说文解字/尔雅（gujilab） |
| **D 外部分析** | 外部数据集 LLM 生成（非本系统结论） | PoetryMTEB（DeepSeek-V3.1 分析层），3,084 首双向回源绑定 |
| **E 模型解释** | 本系统模型推理，全部过引用核验 | 可选接入的真实大模型 |

## 快速开始

纯 Python 标准库实现，**零第三方依赖**（Python ≥ 3.9），离线全功能可跑。

```bash
git clone <本仓库>
cd CNPoetry-Hermes

# 一键全量流水线（语料 → 计量 → 规则 → 审核 → 归纳 → Skill → NeSy 模型，约 65 秒；
# HERMES_SKIP_NESY=1 可跳过第 9 阶段，NeSy 模型在首次使用时按语料指纹懒训练）
python3 -m hermes_poetry pipeline

# 规则库统计 / 就绪探针
python3 -m hermes_poetry stats
python3 -m hermes_poetry readyz

# 原文检索（简繁皆可输入；BM25 + 结构化过滤 + 意象覆盖重排）
python3 -m hermes_poetry search "大漠孤烟直"
python3 -m hermes_poetry search "明月" --dynasty 宋 --expand
python3 -m hermes_poetry search "《静夜思》"

# 情境荐诗（心境 → 意象/题材/情感 → 证据计分）
python3 -m hermes_poetry match --mood "一个人在外地想家了"
python3 -m hermes_poetry match --imagery 月,雁 --themes 思乡羁旅

# 对比鉴赏（体裁/意象/题材/情感/互文逐轴）
python3 -m hermes_poetry differential "《静夜思》" "《月下独酌》"

# 作品全息（A原文/B计量/C旁证/D外部分析/互文）；同题多作用 @作者 消歧
python3 -m hermes_poetry poem "《春晓》"
python3 -m hermes_poetry poem "《无题》@李商隐"     # 不指定则返回候选消歧卡

# 格律（句式 + 平仄/韵部/近体律则，依《广韵》；平水韵/词林正韵由广韵合并推导）
python3 -m hermes_poetry metrics "《春晓》"          # → 仄韵（篠/小韵）、失粘检出

# 诗境 / 典故 / 创作实验室 / 对抗基准
python3 -m hermes_poetry scene "《静夜思》"          # 逐句意象/情感/平仄/典故+情感曲线
python3 -m hermes_poetry allusion --text "西出阳关无故人"
python3 -m hermes_poetry compose --genre 七绝 --mood 深夜离乡 --avoid 月 --rhyme-char 乡
python3 -m hermes_poetry bench                       # CNPoetryBench 六类对抗任务

# 教学（题材/体裁/意象/诗人）
python3 -m hermes_poetry teach 送别怀人
python3 -m hermes_poetry teach 七绝
python3 -m hermes_poetry teach 李白

# 意象档案 / 词牌定格 / 诗人档案 / 韵伴 / 互文 / 字义训诂
python3 -m hermes_poetry imagery 月
python3 -m hermes_poetry cipai 浣溪沙
python3 -m hermes_poetry author 杜甫
python3 -m hermes_poetry rhyme --char 天
python3 -m hermes_poetry intertext --text "月是故乡明"
python3 -m hermes_poetry gloss --chars 婵娟          # 说文解字/尔雅（C层）
python3 -m hermes_poetry gloss --poem "《静夜思》"    # 按作品高频字训诂

# 研究端（意象共现网络/朝代分布/情感×意象矩阵）
python3 -m hermes_poetry research

# 智能体问答（单体 ReAct + 引用核验）与多智能体合议
python3 -m hermes_poetry ask "明月在古诗里代表什么？" --answer-only
python3 -m hermes_poetry council "对比《静夜思》和《月下独酌》的异同" --answer-only

# 三大自监督评测（检索/体裁计量/引用落地）
python3 -m hermes_poetry evaluate

# 列出已编译 Skill
python3 -m hermes_poetry skills
```

## Web 控制台（中国风 · 宣纸昼／夜读双主题）

```bash
python3 -m hermes_poetry serve        # 打开 http://127.0.0.1:8765/
# 非本机部署：设 HERMES_SERVER_TOKEN=… 开启 Bearer 鉴权（同时关闭开放 CORS）；
# 请求体上限 256KB，整数参数钳位，异常只回 trace_id 不回内部细节
```

![总览 · 宣纸昼主题](docs/assets/ui-dashboard-light.png)

**设计语言**：宣纸底色 + 纸纤维肌理（内联 SVG，无外链资源）、墨/朱砂/黛青/竹青
传统设色、印章式落款与按钮、古籍文武线版框、界栏竖排原文（自右而左展卷）、
远山水墨剪影；「夜读」深色主题一键切换（右上角 昼/夜）。图表用色经色觉安全
校验（明度带/彩度下限/CVD 分离/对比度四查通过）。纯标准库 + 原生 JS 单页应用，
无构建、无 CDN、离线可用，移动端自适应，`#视图名` 哈希深链接。

| 竖排展卷（作品全息抽屉） | 进入一首诗（逐句诗境） |
|---|---|
| ![竖排原文](docs/assets/ui-drawer-vpoem-light.png) | ![诗境](docs/assets/ui-scene-light.png) |

**19 个功能视图**，按用户旅程分五卷：
**卷一 问诗词**（智能体 · 多智能体合议——规划→取证→意象/格律/题材/比较专家→
批评→共识裁决→综合，时间线可视化，每步附证据）· **卷二 读一首**（进入一首诗 ·
原文检索 · 情境荐诗 · 对比鉴赏 · 字义训诂）· **卷三 学诗词**（教学 · 意象档案——
支持**全部例证作品浏览** · 词牌定格——**龙榆生《唐宋词格律》权威谱 + 语料归纳
双层互证，同调异名归并，全部例词可回源** · 诗人档案——**支持字/号/别称：
苏东坡→苏轼、稼轩→辛弃疾**）· **卷四 创作·游艺**（创作实验室：四起式标准谱／
龙谱词牌 + 平水韵候选字 + 意象点选 + 草稿平仄/律则/撞句复核 · **古风长篇**：
歌行体 AI 智能体创作，检索规则组合成换韵方案，参照长恨歌等语料范例，代拟稿过
形式核验 · **飞花令**：对句须语料实有，逐字回源判定，参照中国诗词大会规则）·
**卷五 研究端**（韵伴聚类——**实押例句可点击回源** · 互文检测 · 统计资产 · Skill 库）。

| 词牌定格（龙谱 + 语料互证） | 飞花令（逐字回源判定） |
|---|---|
| ![词牌定格](docs/assets/ui-cipai-light.png) | ![飞花令](docs/assets/ui-feihua-light.png) |

![创作实验室 · 夜读主题](docs/assets/ui-compose-dark.png)

证据优先：答案中的 `poem_id` 一律可点击，展开**作品全息抽屉**（A/B/C/D 分层
色标，原文按古籍版式竖排）。

## 多智能体合议

`Council.deliberate()` 把一次回答拆成可审计的流程：

1. **规划者**解析问题中的题名/意象/题材实体，决定派遣哪些专家；
2. **取证员**先行检索建立证据池；
3. **意象/格律/题材/比较专家**各自用自己的工具取证，产出结构化 judgment；
   接入真实大模型时每位专家附一句合议评述——评述只许引用自己证据内的
   poem_id，逐句过 CitationGuard，未过即弃用；
4. **批评者**清点无证据/报错的专家结论；
5. **共识裁决**按固定量表打分（直接证据/覆盖/广度/完整性−缺陷罚分），
   产出 `probable / needs_more_information / insufficient_evidence` 三级裁决；
6. **综合者**成稿，整稿再过 CitationGuard 并附【证据核验】落款。

### CitationGuard 三重核验 + ClaimGuard 论断核验

CitationGuard（引文真实性）：
- **存在性**：被引 poem_id 必须在语料中，否则标记「疑似杜撰」；
- **引文**：引号内诗句必须**逐字**（简繁折叠后）存在于被引作品——改一字
  也会被抓住，相似度只作诊断不作放行；并做就近归属检查；
- **取证闭环**：本轮工具证据之外的真实编号同样违规（**存在≠取证**；
  传入空证据列表即 fail-closed，猜中的真实编号也不放行）。

ClaimGuard（论断真实性，第二道闸门）：引文真实不等于推论成立。答案被拆为
分型论断核验——作者/朝代归属查库（「《静夜思》是杜甫所作」→ 违例并给出
正确归属）、句数等数字复算、对古人心理状态的强断言与无证据无限定语的
强解释标记「过度阐释风险」。启发式下界核验，边界如实声明。

## 神经-符号耦合（NeSy Harness）

```bash
python3 -m hermes_poetry nesy "《春望》@杜甫"              # 四通道全息 × System1/System2 双系统裁决
python3 -m hermes_poetry nesy-compose --genre 七绝 --theme 秋夜思乡 --keywords 月,雁
python3 -m hermes_poetry nesy-critique 春风吹绿江南岸 明月何时照我还 故人一别三千里 独上高楼望远山
python3 -m hermes_poetry nesy-char 愁                     # 字的音韵/语义/词类/位置偏好档案
python3 -m hermes_poetry nesy-optimize --genre 七绝 --theme 送别友人             # 创作后多轮迭代优化
python3 -m hermes_poetry nesy-optimize 秋风萧瑟夜难眠 独坐寒窗对月圆 万里乡关何处是 一灯孤影到天边  # 润色
python3 -m hermes_poetry nesy-eval                        # E1–E5 消融实验（约 5 分钟；--n-opt 0 跳过 E5）
```

| 层 | 符号侧 | 亚符号侧 | 耦合方式 |
|---|---|---|---|
| 音韵 | 《广韵》声纽/摄/等/开合/韵尾、近体严格位、平水韵 | 四声熵、双声叠韵率、声情 G² 关联表 | 显著声情关联 → 自动生成软规则 |
| 语义 | 意象/情感词库 | PPMI 字空间、SIF 句向量、Rocchio 情感原型 | 多通道对数线性池化 + JS 散度一致性 |
| 语言 | 句读节奏模板、虚词/口语、合掌禁忌 | 凝聚度 PMI 切分、范畴 kNN 传播 | 统计切分校验声律节奏；多通道对仗打分 |
| 统计 | — | KN 字三元模型、位置先验、时代×文体 NB | 约束程序作解码硬掩码，验证器诊断 → 统计最小编辑修复 |

harness 七阶段（感知→接地→推理→行动→验证→修复→呈现），每阶段写入黑板事实
（带通道/范式/证据层/置信度）和链式哈希事件；同输入同模型，事件链摘要逐字节一致。
System 1 与 System 2 分歧、情感通道 JS 散度高、文体后验低或越域时，元认知层会
升级到大模型（结论仍须过引用核验），离线时则标注「待复核」。生成内容一律声明
**今人拟作**；诊稿只给建议，不改原稿。

## 接入真实大模型（可选）

**方式 A：原生直连（零依赖，标准库 urllib，支持模型自主工具调用）**

```bash
# Azure OpenAI
export HERMES_LLM_BACKEND=azure
export AZURE_OPENAI_ENDPOINT=https://<资源名>.openai.azure.com
export AZURE_OPENAI_API_KEY=…
export HERMES_LLM_MODEL=<部署名>

# Poe
export HERMES_LLM_BACKEND=poe POE_API_KEY=… HERMES_LLM_MODEL=Claude-Sonnet-4.5

# MiniMax（国内站默认 api.minimaxi.com；国际站 MINIMAX_REGION=intl → api.minimax.io）
export HERMES_LLM_BACKEND=minimax MINIMAX_API_KEY=… HERMES_LLM_MODEL=MiniMax-M3
export MINIMAX_REGION=cn            # cn（默认）/ intl；MINIMAX_BASE_URL 显式覆盖优先

# 任意 OpenAI 兼容端点
export HERMES_LLM_BACKEND=openai_compat HERMES_LLM_BASE_URL=… HERMES_LLM_API_KEY=…
```

**方式 B：LiteLLM（100+ 供应商）**

```bash
pip install litellm
export ANTHROPIC_API_KEY=…             # 或 OPENAI_API_KEY / DEEPSEEK_API_KEY 等
export HERMES_LLM_MODEL=claude-sonnet-5
python3 -m hermes_poetry llm-status
```

`HERMES_LLM_BACKEND=auto`（默认）按 专属直连变量 → litellm → local 的顺序解析。
智能体是**模型自主思考选择工具**的 ReAct 循环（有界步数与工具预算），全部生成
内容过引用核验 + 论断核验双闸门。无 key 时自动使用**确定性 local 后端**：与真实
模型走完全相同的工具循环与输出模式，全功能离线可跑、可测试、逐字节可复现；
真实模型调用失败时优雅回退并在文末标注，回退产物绝不写入真实后端缓存。

## 数据源与落盘策略（三个数据源全部实质纳入）

- **① chinese-poetry（A 层核心语料 + C 层旁证，`data/raw/chinese_poetry/`，MIT）**：
  诗经 305 / 楚辞 65 / 唐诗三百首 / 千家诗 / 水墨唐诗（含白话导读）/
  全唐诗抽样 1 万 / 花间集 9 卷 + 南唐二主词（含注释）/ 全宋诗抽样 /
  宋词三百首 + 全宋词抽样 / 元曲全量 1.1 万 / 曹操诗集 / 纳兰词 /
  唐宋作者小传。
- **② PoetryMTEB/ChineseClassicalPoetryDatabase（D 层外部分析，
  `data/raw/hf_poetrymteb/`）**：按本语料 536 位作者定向抓取的分析行
  4,967 条（DeepSeek-V3.1 生成的题材/主题/意图/情感），经**双向回源**
  （作者一致 + 分析文本逐字含该诗首句）绑定 3,084 首，全部标注
  「外部 LLM 生成，非本系统结论」。
- **③ gujilab/chinese-classical-corpus（C 层训诂，`data/raw/gujilab/`，CC0）**：
  说文解字 9,829 条逐字条目（部首/反切/释文）+ 尔雅 298 组训释，
  驱动 `poetry_gloss` 字义工具与 Web 端「字义训诂」视图；简体查询
  自动命中繁体字头。
- **④ 《广韵》字音表（B 层音韵，`data/raw/ytenx/`，韵典网整理本）**：
  25,333 字条 / 3,874 小韵（声母/韵目/反切），驱动平仄标注（多音字标
  「两读」）、韵目归部、三平尾/失粘/失对等近体律则检测与韵伴聚类的
  声调纯度交叉验证；206 韵四声由内嵌规范表判定，装载时 fail-loud。
- **⑤ 龙榆生《唐宋词格律》（词谱权威层，`data/raw/longyusheng/`）**：
  153 调结构化词谱（调名异名/类别/说明/定格变格符号谱，○平●仄⊙可平可仄
  △平韵▲仄韵），驱动词牌定格「权威谱 + 语料归纳」双层互证与创作实验室
  词牌模式；同调异名（忆江南=望江南=梦江南=江南好）自动归并。
- 另：OpenCC `TSCharacters.txt`（简繁归一字表，Apache-2.0）。
- **生成产物（不入库）**：`data/poetry/` 与 `data/skills/` 由
  `pipeline` 零依赖确定性重建（约 65 秒，含 NeSy 模型），manifest 记录逐文件 sha256
  语料指纹；`readyz` 探针防「假健康」；BM25 索引扁平数组落盘缓存
  （指纹失效自动重建），CLI 冷启动端到端 12s → 2s。
- **扩充**：`python3 -m hermes_poetry fetch` 可下载全唐诗全量（5.7 万首）、
  全宋词全量等，见 `fetch --list`。

## 规则库规模（种子语料一次 pipeline 后）

| 资产 | 规模 |
|---|---|
| 归一化作品 | 26,720 首（跨集去重保留全本；异文版本并存；元曲支曲救回） |
| 初始规则（过闸门） | 48,252 条（拒绝 1,057 条，全量审计 ~29 万条）——权威口径以 `python3 -m hermes_poetry stats` 实时输出为准 |
| 意象档案 | 50 个（如「月」，相反情感并存如实呈现，证据链跨朝代轮转采样） |
| 题材/词牌曲牌/诗人档案 | 9 / 578 / 487 个（元曲曲牌已入档；「失调名」占位符剔除） |
| 韵伴聚类 | 53 组（相邻韵脚连边归纳；平/入声零混杂，如「竹·宿」入声组、「年·天·烟」一先组） |
| 互文规则 | 14,037 条全量挖掘（重出互见/袭用/化用；科白体例已滤净） |
| D 层外部分析绑定 | 3,139 首（双向回源） |
| 编译 Skill | 828 个 |

## 评测（自监督，确定性可复现）

| 套件 | 口径 | 结果 |
|---|---|---|
| retrieval | 每首取最长一句作查询，命中原诗 | Top-1 94.0%，Top-5 98.7%，MRR 0.962 |
| metrics | 体裁计量 vs 语料金标签（唐诗三百首等 tags） | 一致率 97.7% |
| grounding | 自动问题库跑智能体，引用核验通过率 | 100%（local 后端） |
| nesy E1 | 诗性能量判别：真诗 vs 5 类受控扰动（训练前预留切分） | 耦合 AUC 0.834；仅符号 0.813；仅亚符号 0.641 |
| nesy E3 | 多通道情感融合（不含词表通道） | 0.377，多数类基线 0.308 |
| nesy E4 | 约束生成硬约束通过率（平仄/押韵/原创） | 耦合 100%；无约束统计解码 0% |
| nesy E5 | 迭代优化 vs 同评测预算多采样取优（中立评审 + 旁证裁判） | 评审分 0.828 vs 0.750（8/8）；4-gram 袭用率 0.19 vs 0.42；S1 诗性 0.808 vs 0.820（未提升） |

> 口径声明：grounding 衡量**检索落地与引用编排正确性**——local 为确定性
> 后端，其高分不代表语言模型的诗学理解能力；解释质量评测（人评/LLM 评）
> 见 [docs/ROADMAP.md](docs/ROADMAP.md) 的 CNPoetryBench 计划。

## 测试与对抗审核

```bash
HERMES_TEST_FAST=1 python3 -m unittest discover -s tests   # 快速层：66 项 <1s（含 NeSy 单元层 32 项）
python3 -m unittest discover -s tests                       # 全量：164 项（含语料级与 NeSy 集成层）
```

`tests/test_review.py` 是「无原文，不成论断」的可执行契约：伪造证据跨度、
错误篇目编号、未见于证据句的意象、否定语境情感（「不愁」计为愁）、
强度虚标（邻句共现冒称同句）、后世鉴赏套语混入规则主体、D 层分析
未双向回源——逐项断言被拒绝或被修复降级。

`tests/test_adversarial_round2.py` 固化了一轮 84 智能体深度审核
（350 万 token，逐条对抗核验）实测击穿后修复的攻击面：简繁折叠丢字
致伪造跨度过闸、改一字引文经相似度兜底冒充已核验、LLM 回退答案污染
磁盘缓存、换韵古体把平/入声韵部焊进同一韵组、科白体例冒充文学化用、
词库映射伪造、语义硬失败规则高分发布等——修复回退即测试失败。

## 包结构

```
hermes_poetry/
├── corpus/       语料登记（fail-closed 白名单）/归一化/扩充下载
├── extract/      格律计量（B层）/意象情感题材标注/初始规则抽取
├── review/       自主审核闸门：schema→证据回源→语义→对抗批评→修复→共识→发布
├── induce/       跨诗归纳：意象/题材/词牌/诗人档案/韵伴聚类/互文/共现网络
├── rag/          BM25（字 unigram+bigram）/作品检索（过滤+覆盖重排+扩展）
├── skills/       Skill 编译（SKILL.md + rules.jsonl + examples.jsonl + manifest）
├── llm/          后端抽象（LiteLLM 可选 + 确定性 local + 磁盘缓存 + 优雅回退）
├── agent/        ToolRegistry（能力代理）/CitationGuard/单智能体/多智能体合议
├── apps/         领域引擎：荐诗/对比/教学/全息/研究
├── eval/         检索/计量/引用落地三大评测
├── nesy/         神经-符号耦合：phonetic/distributional/linguistic/features/coupling/
│                 verifiers/decoder/harness/optimizer/eval（四通道 × 双系统 × 约束生成 × 迭代优化）
├── server/       纯标准库 Web 控制台（21 视图中国风单页应用，宣纸/夜读双主题）
└── cli.py        34 个子命令
```

## 许可与研发机构

MIT。语料版权归各原始数据集，逐源声明见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（chinese-poetry MIT；
OpenCC Apache-2.0；韵典网广韵整理本；龙榆生《唐宋词格律》整理数据；
PoetryMTEB 样本按其数据集条款；gujilab CC0）。

本项目由**医哲未来人工智能研究院（IMPF-AI）**研发，架构承继
Shanghan-Hermes（伤寒-赫尔墨斯）「证据优先」范式。
