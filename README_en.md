# KE-Parser v3 (`Qwen3.5-0.8B`)

**High-precision 0.8B structured parser for Chinese exams and study materials** — deterministically converts OCR text into a schema-validated JSON array, or rejects non-exam documents as `[]`.

> This repository is the open-source engineering home of the structured-parsing sub-model built for the undergraduate thesis *"Design and Implementation of an Exercise Recommendation System Based on Knowledge-Point Mastery"* (Knowledge Engine).

[![CI](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/actions/workflows/ci.yml/badge.svg)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v3.0.0-success.svg)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-Qwen3.5--0.8B-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3.5-0.8B)
![Real-OCR F1](https://img.shields.io/badge/Real--OCR%20F1-98.4%25-success.svg)
![Strict JSON](https://img.shields.io/badge/Strict%20JSON-97.0%25-brightgreen.svg)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-yellow.svg)](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b)
[![ModelScope](https://img.shields.io/badge/ModelScope-Mirror-blue.svg)](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b)

[简体中文](README.md) | **English** | [Full Model Card](docs/MODEL_CARD_EN.md) | [Release `v3.0.0`](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) | [Hugging Face](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) | [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b)

---

## Why KE-Parser v3?

- **OCR + 0.8B text parser > 0.8B end-to-end vision generation**: un-finetuned `Qwen3.5-0.8B` vision direct extraction hits only **60.0%** valid JSON at **57.5 s/page** on 30 single-page scans. Switching to **RapidOCR + XY-Cut++ → KE-Parser v3** reaches **F1 98.4%**, **strict JSON 97.0% (tolerant 98.0%)**, and **6.26 s/doc** across 100 real multi-page OCR papers.
- **Zero-leakage answer-position generalization**: Stage 3a generic head-marker augmentation + Stage 3b **80-step RLVR/GRPO** lifts the unseen `prefix_bracket` (`【A】`) accuracy from **20.7% → 81.9%** with zero literal marker overlap.
- **Reliable hard-negative rejection**: **0.0% FPR** across 100 non-exam documents (textbooks, notes, lab manuals, syllabi, READMEs, blank sheets), vs. 15.0% for the rule baseline `rules_v2`.
- **Laptop-friendly local serving**: recommended **`Q8_0` GGUF (774.24 MB)** runs on an RTX 4060 Laptop 8 GB at **1,583 MB peak VRAM**, `tg512` **230.9 tok/s**, and `pp2048` **17,478.3 tok/s**.

```mermaid
flowchart LR
    PDF["PDF / Scanned Pages"] --> OCR["RapidOCR + XY-Cut++\n(Layout & reading order)"]
    OCR --> Win["Page windowing"]
    Win --> Model["KE-Parser v3\n(llama.cpp / Ollama · Q8_0)"]
    Model -->|Exam content| Repair["L1-L4 JSON repair\n+ schema check + dedup"]
    Model -->|Non-exam content| Empty["Strict [] rejection"]
    Repair --> DB["Question bank / Recommender"]
```

---

## Headline Results

> Full 5-route ablation, per-type breakdown, VL feasibility comparison, and JSON failure attribution are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Split | `v2` (Full SFT) | `v2.1` (Stage 3a) | **`v3` (GRPO 80 steps)** | Notes |
|---|---:|---:|---:|---|
| `test_seen` (150 docs / 1,232 Q) | F1 **98.8%** · Ans **96.7%** | F1 98.2% · Ans 96.4% | F1 98.1% · Ans 95.9% | `code_ok` reaches **100.0%** |
| `test_unseen` (150 docs / 1,209 Q) | F1 97.2% · Ans 72.6% | F1 97.2% · Ans 89.9% | F1 **97.3%** · Ans **91.2%** | **+18.64 pp** · halluc 0.25% |
| └ `prefix_bracket` (28 / 232 Q) | 20.7% | 77.2% | **81.9%** | **+61.2 pp** · zero `【A】` leak |
| **`test_real_ocr`** (100 / 808 Q) | F1 97.3% · Ans 93.2% | F1 97.9% · Ans 95.3% | **F1 98.4% · Ans 96.5%** | Strict JSON **97.0%** · halluc **0.0%** |
| `test_negative` (100 docs) | FPR **0.0%** | FPR **0.0%** | FPR **0.0%** | `rules_v2` baseline: 15.0% |

| Five-Route Overview | `prefix_bracket` Breakthrough |
| :---: | :---: |
| ![Five-route main comparison](assets/fig1_5route_main_comparison.png) | ![prefix_bracket reversal](assets/fig2_prefix_bracket_breakthrough.png) |

---

## 30-Second Quick Start

### 1. Download Recommended Weights (`Q8_0` GGUF)

Grab the files from [**GitHub Releases `v3.0.0`**](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) or via CLI:

```bash
# Hugging Face (international)
pip install -U "huggingface_hub[cli]"
hf download zhegebuxing/ke-parser-v3-qwen35-0.8b \
  ke-parser-v3-qwen35-0.8b-Q8_0.gguf Modelfile.Q8_0 SHA256SUMS.txt \
  --local_dir ./ke-parser-v3

# ModelScope (mainland China)
pip install -U modelscope
modelscope download --model yaoxuexia/ke-parser-v3-qwen35-0.8b \
  ke-parser-v3-qwen35-0.8b-Q8_0.gguf Modelfile.Q8_0 SHA256SUMS.txt \
  --local_dir ./ke-parser-v3
```

### 2. Start Server & Call with Stdlib-Only Python

```bash
# Linux / macOS (Windows PowerShell: .\deploy\start_llama_server.ps1 -ModelPath ...)
bash deploy/start_llama_server.sh --model ./ke-parser-v3/ke-parser-v3-qwen35-0.8b-Q8_0.gguf

# Zero-dependency client (loads exact SYSTEM_PROMPT + L1-L4 repair + schema check)
python examples/infer_openai_compatible.py --input examples/sample_exam.txt --pretty
python examples/infer_openai_compatible.py --input examples/sample_negative.txt
```

<details>
<summary>Preview sample input & expected output (no server required)</summary>

- **Exam input** ([`examples/sample_exam.txt`](examples/sample_exam.txt)): 1 TCP slow-start single-choice, 1 IP-layer true/false, 1 C `popcount` coding task.
- **Exam output** ([`examples/sample_exam_output.json`](examples/sample_exam_output.json)): strips prefixes/scores, normalizes `错误` → `"错"`, preserves fenced code indentation.
- **Non-exam rejection** ([`examples/sample_negative.txt`](examples/sample_negative.txt) → [`examples/sample_negative_output.json`](examples/sample_negative_output.json)): outputs exact `[]`.

</details>

---

## Documentation Map

| Document | Contents |
|---|---|
| [`docs/MODEL_CARD_EN.md`](docs/MODEL_CARD_EN.md) / [`MODEL_CARD_ZH.md`](docs/MODEL_CARD_ZH.md) | Full 1,560+ line bilingual Model Cards (synced with HF / ModelScope) |
| [`docs/TRAINING.md`](docs/TRAINING.md) | 3-stage pipeline, zero-leak Stage 3a patch, `reward_v3.py`, Colab reproduction |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | 5-route ablation, per-type stats, VL comparison, JSON failure profile & all 7 figures |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | `Q8_0` vs `Q4_K_M` benchmarks, Ollama / `llama.cpp` / Transformers / vLLM guides |
| [`data/README.md`](data/README.md) | Dataset provenance, compliance notes & reproduction |
| [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) | Release history, badcase reporting & local CI checks |

---

## Repository Layout

```text
ke-parser-v3-qwen35-0.8b/
├── README.md / README_en.md    # Concise bilingual project homepages
├── docs/                       # TRAINING / BENCHMARKS / DEPLOYMENT & full MODEL_CARD_{ZH,EN}
├── assets/                     # 7 thesis-quality PNGs + figures_pdf/ vector PDFs
├── deploy/                     # Modelfiles, SHA256SUMS.txt, llama serve launchers
├── examples/                   # Stdlib-only infer_openai_compatible.py, schema.json & samples
├── tests/                      # Stdlib unittest suite (L1-L4 repair / schema / prompt contract)
├── scripts/v3/ & scripts/v2/   # Data build, SFT/GRPO training, reward, eval, bench & plotting
├── notebooks/                  # Colab training notebooks (v2 / v3 GRPO)
├── results/                    # Ablation reports, 11 CSVs, eval_json/ & GGUF benchmark logs
├── data/README.md              # Provenance & reproduction (no redistributed 3rd-party JSONLs)
└── .github/                    # Actions CI workflow & Issue templates (incl. badcase form)
```

## Weight Download Matrix

> Large model weights are kept out of Git history. Verify downloads with [`deploy/SHA256SUMS.txt`](deploy/SHA256SUMS.txt).

| File | Size | Role | Mirrors |
|---|---:|---|---|
| `ke-parser-v3-qwen35-0.8b-Q8_0.gguf` | 774.24 MB | **Recommended local** (GPU/CPU) | [GitHub Release](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) · [HF](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) · [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b) |
| `ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf` | 509.94 MB | Low-memory CPU fallback only | [GitHub Release](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) · [HF](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) · [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b) |
| `model.safetensors` (bf16) | 1,627.00 MB | Transformers / vLLM / fine-tuning | [HF](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) · [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b) |

---

## Citation & License

Released under the **[Apache License 2.0](LICENSE)** (base model [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) is Apache-2.0).

```bibtex
@misc{keparser_v3_2026,
  title  = {{KE-Parser v3 (Qwen3.5-0.8B)}: High-Precision Structured Parser for Chinese Exams and Study Materials},
  author = {woyaoxingfua},
  year   = {2026},
  url    = {https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b}
}
```
