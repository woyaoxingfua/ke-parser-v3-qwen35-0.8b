# KE-Parser v3 (`Qwen3.5-0.8B`)

**面向中文试卷与学习资料的高精 0.8B 结构化解析模型** —— 将 OCR 纯文本确定性地解析为严格 Schema 的 JSON 数组，或将非试题文档稳定拒识为 `[]`。

> 本仓库为本科毕业设计《基于知识点掌握度的习题推荐系统的设计与实现》（Knowledge Engine）中的**结构化解析子模型**开源工程仓。

[![CI](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/actions/workflows/ci.yml/badge.svg)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v3.0.0-success.svg)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-Qwen3.5--0.8B-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3.5-0.8B)
![Real-OCR F1](https://img.shields.io/badge/Real--OCR%20F1-98.4%25-success.svg)
![Strict JSON](https://img.shields.io/badge/Strict%20JSON-97.0%25-brightgreen.svg)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-yellow.svg)](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b)
[![ModelScope](https://img.shields.io/badge/ModelScope-Mirror-blue.svg)](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b)

**简体中文** | [English](README_en.md) | [完整模型卡](docs/MODEL_CARD_ZH.md) | [Release `v3.0.0`](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) | [Hugging Face](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) | [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b)

---

## 为什么做这个项目？

- **OCR + 0.8B 纯文本 > 0.8B 视觉端到端直出**：原版 `Qwen3.5-0.8B` 视觉直出在 30 张单页扫描原图上 JSON 合法率仅 **60.0%**、**57.5 s/页**；改为 **RapidOCR + XY-Cut++ → KE-Parser v3** 后，100 份真实多页 OCR 整卷达 **F1 98.4%**、**严格 JSON 97.0%（容错 98.0%）**、**6.26 s/篇**。
- **零模板泄漏的答案位置泛化**：通过 Stage 3a 通用题首标记增强 + Stage 3b **80 步 RLVR/GRPO**，未见题首模式 `prefix_bracket`（`【A】`）答案准确率从 **20.7% → 81.9%**，且增强集与测试集模板字面零重叠。
- **难负样本稳健拒识**：面对教材正文、讲义、实验指导书、README、教学大纲、空白答题卡等 100 篇非试题文档，误报率 **0.0%**（规则基线 `rules_v2` 为 15.0%）。
- **消费级本地部署**：推荐 **`Q8_0` GGUF（774.24 MB）**，RTX 4060 Laptop 8 GB 实测峰值显存 **1,583 MB**、`tg512` **230.9 tok/s**、`pp2048` **17,478.3 tok/s**。

```mermaid
flowchart LR
    PDF["PDF / 扫描件"] --> OCR["RapidOCR + XY-Cut++\n(版式与阅读顺序)"]
    OCR --> Win["分窗切分"]
    Win --> Model["KE-Parser v3\n(llama.cpp / Ollama · Q8_0)"]
    Model -->|试题文档| Repair["L1–L4 JSON 容错\n+ Schema 校验 + 跨窗去重"]
    Model -->|非试题文档| Empty["严格输出 [] 拒识"]
    Repair --> DB["结构化题库 / 知识点推荐系统"]
```

---

## 核心指标速览

> 完整 5 路线消融、分题型明细、VL 端到端量级对比与 JSON 失败归因见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

| 评测集 | `v2` (全参 SFT) | `v2.1` (Stage 3a) | **`v3` (GRPO 80 步)** | 关键说明 |
|---|---:|---:|---:|---|
| `test_seen` (150 篇 / 1,232 题) | F1 **98.8%** · Ans **96.7%** | F1 98.2% · Ans 96.4% | F1 98.1% · Ans 95.9% | 代码完整率达 **100.0%** |
| `test_unseen` (150 篇 / 1,209 题) | F1 97.2% · Ans 72.6% | F1 97.2% · Ans 89.9% | F1 **97.3%** · Ans **91.2%** | **+18.64 pp** · 幻觉率 0.25% |
| └ `prefix_bracket`（28 篇 / 232 题） | 20.7% | 77.2% | **81.9%** | **+61.2 pp** · 零 `【A】` 泄漏 |
| **`test_real_ocr`** (100 篇 / 808 题) | F1 97.3% · Ans 93.2% | F1 97.9% · Ans 95.3% | **F1 98.4% · Ans 96.5%** | 严格 JSON **97.0%** · 幻觉 **0.0%** |
| `test_negative` (100 篇难负样本) | FPR **0.0%** | FPR **0.0%** | FPR **0.0%** | `rules_v2` 基线为 15.0% |

| 五路线总览 | `prefix_bracket` 突破 |
| :---: | :---: |
| ![五路线主指标对比](assets/fig1_5route_main_comparison.png) | ![prefix_bracket 逆转](assets/fig2_prefix_bracket_breakthrough.png) |

---

## 30 秒快速开始

### 1. 下载推荐模型（`Q8_0` GGUF）

前往 [**GitHub Releases `v3.0.0`**](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) 或使用国内/海外镜像命令行下载：

```bash
# 国内用户（ModelScope）
pip install -U modelscope
modelscope download --model yaoxuexia/ke-parser-v3-qwen35-0.8b \
  ke-parser-v3-qwen35-0.8b-Q8_0.gguf Modelfile.Q8_0 SHA256SUMS.txt \
  --local_dir ./ke-parser-v3

# 海外用户（Hugging Face）
pip install -U "huggingface_hub[cli]"
hf download zhegebuxing/ke-parser-v3-qwen35-0.8b \
  ke-parser-v3-qwen35-0.8b-Q8_0.gguf Modelfile.Q8_0 SHA256SUMS.txt \
  --local_dir ./ke-parser-v3
```

### 2. 一键启动服务 & 调用示例（仅需 Python 标准库）

```bash
# Linux / macOS 启动 llama.cpp（Windows 用 .\deploy\start_llama_server.ps1 -ModelPath ...）
bash deploy/start_llama_server.sh --model ./ke-parser-v3/ke-parser-v3-qwen35-0.8b-Q8_0.gguf

# 调用零依赖推理脚本（自动读取 Modelfile SYSTEM_PROMPT + L1–L4 容错 + Schema 校验）
python examples/infer_openai_compatible.py --input examples/sample_exam.txt --pretty
python examples/infer_openai_compatible.py --input examples/sample_negative.txt
```

<details>
<summary>点击预览示例输入与期望输出（无需启动模型）</summary>

- **正向输入**（节选自 [`examples/sample_exam.txt`](examples/sample_exam.txt)）：含 1 道 TCP 慢开始单选题、1 道 IP 层判断题、1 道 C `popcount` 编程题。
- **正向输出**（完整文件见 [`examples/sample_exam_output.json`](examples/sample_exam_output.json)）：
  - 自动剥离题号前缀与分值标注；
  - 判断题 `错误` 归一化为 `"错"`；
  - 编程题完整保留 Markdown 代码块与缩进。
- **难负样本输出**（[`examples/sample_negative.txt`](examples/sample_negative.txt) → [`examples/sample_negative_output.json`](examples/sample_negative_output.json)）：严格输出 `[]`。

</details>

---

## 文档导航

| 文档 | 内容说明 |
|---|---|
| [`docs/MODEL_CARD_ZH.md`](docs/MODEL_CARD_ZH.md) / [`MODEL_CARD_EN.md`](docs/MODEL_CARD_EN.md) | 完整 1,560+ 行中英文模型卡（与 Hugging Face / ModelScope 一致） |
| [`docs/TRAINING.md`](docs/TRAINING.md) | 三阶段训练路线、Stage 3a 防泄漏补丁、`reward_v3.py` 公式与 Colab 复现 |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | 5 路线消融、分题型、VL 对比、JSON 失败归因与全部 7 张图 |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | `Q8_0` vs `Q4_K_M` 实测选型、Ollama / `llama.cpp` / Transformers / vLLM 部署 |
| [`data/README.md`](data/README.md) | 数据来源说明、合规声明与防泄漏切分 |
| [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) | 版本演进记录、坏例贡献指南与本地 CI 命令 |

---

## 仓库结构

```text
ke-parser-v3-qwen35-0.8b/
├── README.md / README_en.md    # 精炼双语工程主页
├── docs/                       # TRAINING / BENCHMARKS / DEPLOYMENT 与完整 MODEL_CARD_{ZH,EN}
├── assets/                     # 7 张论文级 PNG + figures_pdf/ 矢量 PDF
├── deploy/                     # Modelfile.*、SHA256SUMS.txt、llama serve 一键启动脚本
├── examples/                   # 零依赖 infer_openai_compatible.py、schema.json 与输入输出样例
├── tests/                      # 纯标准库单元测试（L1–L4 容错 / Schema / 提示词契约）
├── scripts/v3/ & scripts/v2/   # 数据构建、SFT/GRPO 训练、奖励函数、评测、分析、GGUF 基准与画图
├── notebooks/                  # Colab 训练笔记本（v2 / v3 GRPO）
├── results/                    # 消融报告、11 份论文 CSV、eval_json/ 与 GGUF 实测日志
├── data/README.md              # 数据来源与复现说明（不重打包第三方题库 JSONL）
└── .github/                    # Actions CI 工作流与 Issue 模板（含脱敏 Badcase 模板）
```

## 权重下载矩阵

> 大体积模型权重不进入 Git 历史，请按需从以下通道下载并参照 [`deploy/SHA256SUMS.txt`](deploy/SHA256SUMS.txt) 校验。

| 文件 | 大小 | 用途 | 下载渠道 |
|---|---:|---|---|
| `ke-parser-v3-qwen35-0.8b-Q8_0.gguf` | 774.24 MB | **首选本地部署**（GPU/CPU） | [GitHub Release](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) · [HF](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) · [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b) |
| `ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf` | 509.94 MB | 极低内存纯 CPU 兜底 | [GitHub Release](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) · [HF](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) · [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b) |
| `model.safetensors` (bf16) | 1,627.00 MB | Transformers / vLLM / 微调 | [HF](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) · [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b) |

---

## 引用与开源协议

采用 **[Apache License 2.0](LICENSE)** 开源（基座模型 [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) 为 Apache-2.0）。

```bibtex
@misc{keparser_v3_2026,
  title  = {{KE-Parser v3 (Qwen3.5-0.8B)}: High-Precision Structured Parser for Chinese Exams and Study Materials},
  author = {woyaoxingfua},
  year   = {2026},
  url    = {https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b}
}
```
