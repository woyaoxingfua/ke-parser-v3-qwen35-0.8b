# 数据说明（Data Provenance & Reproduction）

本目录**不包含**任何原始题库 JSONL 或渲染后的数据集文件。本仓库仅发布模型权重、Tokenizer/配置、Modelfile、校验和、文档与评测结果；所有训练/评测语料均需通过 `scripts/` 下的脚本在本地从公开数据源重建。

## 1. 为什么不分发第三方题库 JSONL

KE-Parser v3 的训练与评测数据由多个公开开源题库、基准与学习资料二次整理、清洗、去重并合成为试卷格式。上游项目各有其原始许可与使用条款，包括但不限于：

| 上游数据源 | 说明 |
|---|---|
| C-Eval | 中文多学科考试基准 |
| CS-Bench | 计算机科学能力基准 |
| CMMLU | 中文多任务语言理解基准 |
| GAOKAO-Bench | 高考真题基准 |
| SAS-Bench | 学科试题基准 |
| leetcode-11k | 算法编程题集合 |
| CS-Notes | 计算机科学学习笔记（难负样本来源之一） |
| 408-obsidian | 考研 408 笔记（难负样本来源之一） |
| 408 历年真题 / cseval | 计算机统考真题与评测集（经公开渠道获取） |

为**尊重上述项目的原始协议与版权**，并避免“二次分发改变许可边界”的风险，本仓库不直接重新打包摊派这些第三方题库的 JSONL 文件。需要复现训练或评测时，请通过脚本从各上游官方地址重新拉取原始数据，并自行遵守各上游协议。本仓库同样不包含任何真实私密试卷、考生信息或未公开的机构资料。

## 2. 训练池规模与构成

经统一标准化、全局去重并执行**跨分片零泄漏**划分后，训练池规模如下：

| 池 | 规模 | 来源 / 构成 |
|---|---:|---|
| 去重后的真实试题 | **11,905 题** | C-Eval、CS-Bench、CMMLU、408 历年真题、cseval、GAOKAO-Bench、SAS-Bench、`leetcode-11k` |
| 难负样本文档 | **811 篇** | `CS-Notes`、`408-obsidian`、教学大纲、空白答题卡、实验指导书 |

- 11,905 道题覆盖全部 7 种题型：`single_choice`、`multi_choice`、`true_false`、`fill_blank`、`short_answer`、`composite`、`coding`。
- 811 篇难负样本对应模型应输出 `[]` 的非试题文档（教材正文、技术讲义、实验指导书、教学大纲、目录、空白答题卡、README 等）。
- 训练池与 4 个评测集之间按 `md5(norm(stem))` 严格隔离，跨分片零泄漏。

## 3. Stage 3a 补丁集（`v3_sft_patch.jsonl`，320 份）

Stage 3a 在 v2 训练集基础上追加 320 份 SFT 补丁文档，用于提升题首内联答案抽取的**位置不变性**与高密度 LaTeX 场景的 JSON 稳定性：

| 组成 | 份数 | 说明 |
|---|---:|---|
| 通用题首内联答案增强 | 140 | 仅使用 4 种通用题首标记：`（答：…）`、`[Ans:…]`、`<答:…>`、`★…★`，覆盖 7 类题型 |
| 高密度 LaTeX 公式转义专项 | 60 | 针对公式密集输出中未转义反斜杠（`\frac`、`\alpha`、`\sum` 等）导致的 JSON 失败 |
| v2 分层回放 | 120 | 25 份难负样本 + 30 份真实 RapidOCR 试卷 + 65 份其他正样本试卷（保持 0.0% 负样本误报率） |
| **合计** | **320** | 140 + 60 + 120 = 320；回放 25 + 30 + 65 = 120 |

**模板零泄漏约束：** Stage 3a 仅使用上述 4 种通用标记，**绝不使用** `test_unseen` 中 `prefix_bracket` 模式以 `【A】` 紧随题号的字面模板。`gen_v3_data.py` 末尾的 `verify()` 会对 `【A】` 等模板字面量与 4 个 `test_*.jsonl` 做强制断言检查。

此外，`gen_v3_data.py` 还会生成 RLVR/GRPO 在线 rollout 题池 `v3_grpo_pool.jsonl`（260 份：90 高密度 LaTeX + 60 通用题首内联答案 + 50 复杂答案/多题型/跨页/OCR 难卷 + 60 难负样本）。

## 4. 评测集规模与切分

| 分片 | 文档数 | Gold 题数 | 构成 / 用途 |
|---|---:|---:|---|
| `test_seen` | 150 | 1,232 | 同分布混排试卷，覆盖全部 7 种题型 |
| `test_unseen` | 150 | 1,209 | 5 种答案位置模式：`prefix_bracket`（28 篇 / 232 题）、`tail_grouped_exp`（27 / 204）、`partial_answers`（40 / 337，其中 127 题为答案 gold）、`tail_table`（31 / 247）、`none`（24 / 189） |
| `test_real_ocr` | 100 | 808 | 真实 RapidOCR + XY-Cut++ 多页试卷；499 道选择题、658 道答案 gold；选项排版 `inline` 29 篇、`vertical` 71 篇 |
| `test_negative` | 100 | 0 | 难负样本：教材正文、技术讲义、实验指导书、教学大纲、空白答题卡、README 等，正确输出为 `[]` |
| 视觉消融集（`vl_eval/ccace`） | 30 张单页扫描 | — | 仅用于视觉端到端 vs OCR 文本可行性消融实验 |

## 5. 复现步骤

### 5.1 环境与目录约定

脚本默认使用实验根目录（可通过环境变量覆盖，均为跨平台写法）：

- `KE_LAB_ROOT`：实验根目录，其下包含 `v2/` 与 `v3/` 工作区（默认取脚本所在仓库的相对上级目录）。
- `KE_WORKSPACE_ROOT`：可选，指向外部 `knowledge-engine` 工作区（用于 OCR 后端 `XY-Cut++` 与 `qa-fix` 样本）。

依赖安装（最小集合，另见根目录 `requirements.txt`）：

```bash
pip install pymupdf requests jsonschema pandas pyarrow pillow numpy
# RapidOCR + 后端 XY-Cut++ 为可选，仅在生成 test_real_ocr / 真实 OCR 噪声样本时需要
```

目录布局（脚本硬编码常量与此对应）：

```text
<KE_LAB_ROOT>/
├── v2/
│   ├── raw/          # 下载的原始上游数据
│   ├── pool/         # questions.jsonl / negatives.jsonl
│   ├── ds/           # train / val / test_seen / test_unseen / test_real_ocr / test_negative
│   ├── scripts/      # scripts/v2/*.py
│   └── results/
└── v3/
    ├── ds/           # v3_sft_patch.jsonl / v3_grpo_pool.jsonl
    └── scripts/      # scripts/v3/*.py
```

### 5.2 第一步：拉取并标准化上游数据源

```bash
python scripts/v2/fetch_sources.py
```

该脚本会从公开地址拉取 C-Eval、CS-Bench、CMMLU、GAOKAO-Bench、SAS-Bench、`leetcode-11k`、`CS-Notes`、`408-obsidian`、408 真题等原始文件到 `v2/raw/`，统一标准化、去重并输出：

- `v2/pool/questions.jsonl`（11,905 道去重试题）
- `v2/pool/negatives.jsonl`（811 篇难负样本）
- 可选的 `v2/vl_eval/ccace/` 视觉消融素材

也可先用 `python scripts/v2/download_raw.py` 仅下载原始文件。

### 5.3 第二步：生成 v2 训练 / 评测数据集

```bash
python scripts/v2/gen_v2.py --ocr-workers 4 --train-ocr-ratio 0.22
```

生成 `v2/ds/` 下的 `train.jsonl`、`val.jsonl` 以及 4 个评测集 `test_seen.jsonl`、`test_unseen.jsonl`、`test_real_ocr.jsonl`、`test_negative.jsonl`（各自含对应 PDF 与答案 gold）。`--smoke` 可做小规模冒烟测试。

生成后建议校验：

```bash
python scripts/v2/validate_v2.py
python scripts/v2/sanitize_v2_ds.py   # 如需清理裸制表符与非法控制字符
```

### 5.4 第三步：生成 v3 补丁集与 GRPO 题池

```bash
python scripts/v3/gen_v3_data.py
```

输出 `v3/ds/v3_sft_patch.jsonl`（320 份，见第 3 节）与 `v3/ds/v3_grpo_pool.jsonl`（260 份）。脚本末尾会执行强制校验：与 4 个 `test_*.jsonl` 无题干/负样本重叠、无裸 `\t` 与控制字符、`gold_json` 可严格解析为数组、无题首 `【A】` 模板泄漏。

### 5.5 说明

- 数据生成脚本读写的路径均基于 `KE_LAB_ROOT` / `KE_WORKSPACE_ROOT` 环境变量或相对仓库的路径推导，不含任何本地用户路径。
- 若上游仓库地址或数据格式发生变化，请以各上游官方页面为准；本仓库不对第三方数据的可用性作保证。
- 所有二次生成数据（`v2/pool/*.jsonl`、`v2/ds/*.jsonl`、`v3/ds/*.jsonl`）均被根目录 `.gitignore` 排除，不应提交到版本库。
