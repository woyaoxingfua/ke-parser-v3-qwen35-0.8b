---
license: apache-2.0
language:
  - zh
  - en
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: finetune
tags:
  - qwen3.5
  - exam-parsing
  - document-extraction
  - structured-output
  - json
  - grpo
  - rlvr
  - gguf
  - ollama
  - llama-cpp
  - education
  - "408"
pipeline_tag: text-generation
library_name: transformers
---

# KE-Parser v3 (Qwen3.5-0.8B) — High-Precision Structured Parser for Chinese Exams & Study Materials

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Base Model](https://img.shields.io/badge/Base-Qwen3.5--0.8B-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3.5-0.8B)
![Params](https://img.shields.io/badge/Params-0.8B-orange.svg)
![Formats](https://img.shields.io/badge/Formats-bf16%20%7C%20GGUF%20Q8__0%20%7C%20Q4__K__M-1f6feb.svg)
![Real-OCR F1](https://img.shields.io/badge/Real--OCR%20F1-98.4%25-success.svg)
![Strict JSON](https://img.shields.io/badge/Real--OCR%20Strict%20JSON-97.0%25-brightgreen.svg)
[![GitHub](https://img.shields.io/badge/GitHub-woyaoxingfua%2Fke--parser--v3--qwen35--0.8b-181717.svg?logo=github)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b)
[![Release](https://img.shields.io/badge/Release-v3.0.0-success.svg)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-zhegebuxing%2Fke--parser--v3--qwen35--0.8b-yellow.svg)](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b)
[![ModelScope](https://img.shields.io/badge/ModelScope-yaoxuexia%2Fke--parser--v3--qwen35--0.8b-blue.svg)](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b)

[← Back to Repo Home](../README.md) | [简体中文模型卡](MODEL_CARD_ZH.md) | **English Model Card** | [GitHub Releases (`v3.0.0`)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) | [Hugging Face](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) | [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b)

**KE-Parser v3** is a 0.8B-parameter structured parser fine-tuned from **`Qwen/Qwen3.5-0.8B`** for Chinese exams and study materials. It takes the plain text produced by a **RapidOCR + XY-Cut++** layout pipeline and returns a **strictly valid JSON array** of questions with seven-type labels, options, sub-questions, answers, and explanations — or exactly `[]` for non-exam documents such as textbook chapters, lecture notes, lab manuals, syllabi, README files, and blank answer sheets. Training follows a **three-stage route**: full-parameter SFT (**v2**) → general answer-position-augmented incremental SFT (**v2.1**, Stage 3a) → 80-step RLVR/GRPO with a verifiable rule reward (**v3**, Stage 3b). On `test_real_ocr` (100 multi-page real OCR papers, 808 questions), v3 reaches **F1 98.4%**, **answer accuracy 96.5%**, **strict JSON 97.0% (tolerant 98.0%)**, and **0.0% hallucination**. On `test_unseen`, answer accuracy rises from **72.6% (v2)** to **91.2% (v3)**, including the unseen `prefix_bracket` answer-position mode from **20.7%** to **81.9%** with **zero literal overlap** between Stage 3a augmentation markers and the test's `【A】` template. For local deployment we recommend **`Q8_0` GGUF (774.24 MB)**: it uses only ~264 MB more disk/VRAM than `Q4_K_M` and avoids the measurable 4-bit degradation observed on boundary samples.

<a id="sec-1"></a>
## 1. TL;DR & Key Results

| Highlight | Result | Setting |
|---|---|---|
| **Real-OCR structure extraction** | **F1 98.4%** · Recall 97.3% · Precision 99.6% | v3 on `test_real_ocr` (100 papers / 808 questions) |
| **Real-OCR answer accuracy** | **96.5%** | +3.34 pp over v2 (93.2%) |
| **Strict / tolerant JSON** | **97.0% / 98.0%** | `test_real_ocr`; only 3 strict-fail docs out of 100, 1 repairable by tolerant parsing |
| **Unseen answer generalization** | **91.2%** | `test_unseen`; +18.64 pp over v2 (72.6%), +1.35 pp over v2.1 (89.9%) |
| **Unseen answer-position mode** | **81.9%** | `prefix_bracket`; v2 20.7% → v2.1 77.2% → v3 81.9%, with zero `【A】` template leakage |
| **Hard-negative rejection** | **0.0% FPR** | 100 hard negatives; v2, v2.1, and v3 all 0.0% (rule baseline `rules_v2`: 15.0%) |
| **Recommended local format** | **`Q8_0` GGUF · 774.24 MB** | RTX 4060 Laptop 8 GB: peak VRAM 1,583 MB, `tg512` 230.9 tok/s, `pp2048` 17,478.3 tok/s |
| **License** | **Apache-2.0** | Base model `Qwen/Qwen3.5-0.8B` (Apache-2.0) |

> **One-sentence summary:** keep the OCR front-end for layout and reading order, and let a small text-only model do what it does best — emit a deterministic, schema-checked JSON structure.

<a id="sec-2"></a>
## 2. Table of Contents

1. [TL;DR & Key Results](#sec-1)
2. [Table of Contents](#sec-2)
3. [Why KE-Parser v3? Design Motivation & Vision-vs-OCR Ablation](#sec-3)
   - [3.1 Why OCR Text + a 0.8B Text Parser Instead of a 0.8B Vision-Language Model](#sec-3-1)
   - [3.2 Vision End-to-End vs OCR Text Path: Ablation Evidence](#sec-3-2)
4. [Model Files, Formats & SHA256](#sec-4)
5. [Three-Stage Training Pipeline & RLVR Reward](#sec-5)
   - [5.1 Pipeline Overview](#sec-5-1)
   - [5.2 Stage 1–2 (v2): Full-Parameter SFT](#sec-5-2)
   - [5.3 Stage 3a (v2.1): General Answer-Position-Augmented Incremental SFT](#sec-5-3)
   - [5.4 Stage 3b (v3): RLVR/GRPO with Verifiable Rule Rewards](#sec-5-4)
   - [5.5 The `reward_v3.py` Multi-Objective Rule Reward](#sec-5-5)
6. [Evaluation & Ablation Analysis](#sec-6)
   - [6.1 Five-Route Main Comparison](#sec-6-1)
   - [6.2 Stage-by-Stage Delta (pp)](#sec-6-2)
   - [6.3 Answer-Position Generalization & `prefix_bracket` Reversal](#sec-6-3)
   - [6.4 Per-Type Breakdown & Real-OCR Option-Layout Evolution](#sec-6-4)
   - [6.5 Trade-offs & JSON Failure Attribution](#sec-6-5)
7. [Local Deployment Benchmarks (GGUF)](#sec-7)
8. [Quick Start & Production Integration](#sec-8)
9. [Prompt Specification, JSON Schema & I/O Examples](#sec-9)
10. [Training & Evaluation Data Provenance](#sec-10)
11. [Limitations, Risks & Intended Use](#sec-11)
12. [License, Citation & Acknowledgements](#sec-12)

<a id="sec-3"></a>
## 3. Why KE-Parser v3? Design Motivation & Vision-vs-OCR Ablation

<a id="sec-3-1"></a>
### 3.1 Why OCR Text + a 0.8B Text Parser Instead of a 0.8B Vision-Language Model

The target task is **not** open-ended visual question answering. It is a strict, repeatable extraction contract: given a document, detect every question, classify it into one of seven types, preserve option layout and code indentation, separate answers and explanations from stems, return `{}` / `[]` for inapplicable fields, and return `[]` when the page is not an exam at all. Four engineering considerations drive the design:

1. **Verifiable output matters more than end-to-end elegance.** A downstream recommendation or exercise system consumes JSON fields, not prose. Every field must validate against a fixed schema, and failures must be attributable to a specific stage. A text-only parser spends all of its 0.8B capacity on structure; a vision model spends a large fraction of the same capacity on pixels, layout, and OCR-like transcription before it can even start structuring.
2. **Layout is a solved, replaceable front-end.** RapidOCR + XY-Cut++ already produces line-ordered text with columns and blocks resolved. Keeping this stage explicit makes OCR upgrades independent from model upgrades, and makes failures diagnosable: if OCR drops a line, no LLM fix is needed; if structure is wrong, the parser is the culprit.
3. **A 0.8B vision-language model degrades badly on full-page, long-output extraction.** Full-page visual direct generation has to copy long Chinese text, count questions, and keep JSON syntax valid over hundreds to thousands of output tokens. At 0.8B scale this leads to repetition, token-budget truncation, and hallucinated question counts — quantified in Section 3.2.
4. **Local deployability.** The OCR front-end plus a `Q8_0` 0.8B parser fits comfortably on an 8 GB laptop GPU (peak VRAM 1,583 MB, Section 7) or runs on CPU, with no large multimodal activations and no image preprocessing inside the LLM server.

<a id="sec-3-2"></a>
### 3.2 Vision End-to-End vs OCR Text Path: Ablation Evidence

The ablation compares the **original, un-finetuned `Qwen3.5-0.8B` vision end-to-end** path on **30 single-page scanned images** (`vl_eval/ccace`, output restricted to a `no/stem` array with no options or answers) against the **OCR text main path** on **`test_real_ocr`** (100 multi-page real RapidOCR papers, 808 questions, full seven-type schema with options and answers).

| Method | Evaluation set | Scale | Output schema | JSON validity | Question-count agreement | F1 | Answer acc | Latency |
|---|---|---|---|---:|---:|---:|---:|---:|
| Original `Qwen3.5-0.8B`, vision end-to-end (`res_vl_ccace.json`) | `vl_eval/ccace` single-page scans | 30 pages | `no/stem` only (no options / answers) | **60.0%** (12/30 failed) | 30.0% exact; MAE **3.433 Q/page** | — | — | **57.5 s/page** (total 1,728.37 s) |
| v2 · OCR text main path | `test_real_ocr` | 100 papers / 808 Q | Full 7-type schema | 95.0% strict / 95.0% tolerant | — | 97.3% | 93.2% | 18.97 s/doc (report) |
| **v3 · OCR text main path** | `test_real_ocr` | 100 papers / 808 Q | Full 7-type schema | **97.0% strict / 98.0% tolerant** | — | **98.4%** | **96.5%** | 6.26 s/doc (report) |

**Vision end-to-end details (`res_vl_ccace.json`):**

- **30 pages, JSON valid rate 60.0%**: 12 of 30 pages failed strict parsing; 11 of those took **≥ 100 s** and were likely truncated at the **2,048-token** generation cap.
- **Question-count exact match 30.0%**, **MAE 3.433 questions/page**; 6 pages severely over-generated, producing **59 extra questions** in total.
- **57.5 s/page**, **1,728.37 s total** — with only a `no/stem` list and no options, answers, or explanations.
- No per-question `idx` was produced, so recall cannot be computed for this ablation.

**OCR text path details (`test_real_ocr`):** v2 achieves strict JSON 95.0%, F1 97.3%, answer accuracy 93.2%; **v3** reaches strict JSON **97.0%** (tolerant **98.0%**), F1 **98.4%**, answer accuracy **96.5%**, and **0.0%** hallucination.

> **Important scope note.** The two sides use **different test sets**: 30 single-page scans for the vision ablation vs. 100 multi-page real OCR papers (808 questions) for the text path. The comparison is a **scale / engineering-feasibility comparison**, not a controlled paired benchmark. It demonstrates that at 0.8B parameters, full-page visual direct generation cannot reliably produce long, schema-complete JSON, whereas the OCR + text-parser route does so at production quality.

![Vision end-to-end vs OCR text path](../assets/fig5_vl_vs_ocr_text.png)

*Figure 5. Order-of-magnitude comparison between 0.8B vision end-to-end extraction (30 single-page scans) and the OCR text path (100 real OCR papers). Different test sets; read as engineering feasibility, not a paired score.*

<a id="sec-4"></a>
## 4. Model Files, Formats & SHA256

The repository publishes the following **12 files**: native bf16 Transformers weights, two GGUF quantizations, the tokenizer/config bundle, two Ollama Modelfiles, a checksum manifest, and this Model Card. Sizes in MB follow the binary convention used by the release artifacts (1 MB = 1,048,576 bytes). `SHA256SUMS.txt` covers the three weight files and is reproduced verbatim in the checksum column below.

| # | File | Format / Role | Exact size | SHA256 |
|---:|---|---|---:|---|
| 1 | `model.safetensors` | bf16 safetensors weights (`Qwen3_5ForConditionalGeneration`) — Transformers / vLLM / further fine-tuning | 1,706,030,528 B (1,627.00 MB) | `7f28386c723615fb5d582062f535d2048402269e0458dc227f67932b6682dcc7` |
| 2 | `ke-parser-v3-qwen35-0.8b-Q8_0.gguf` | GGUF `Q8_0` — **recommended deployment** (GPU ≥ 2 GB VRAM or CPU with ≥ 4 GB RAM) | 811,846,688 B (774.24 MB) | `15d37f78cddd3f5d36bda94405985080ee02ab6df5f5e443e073f875672a00b0` |
| 3 | `ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf` | GGUF `Q4_K_M` — very low-memory CPU fallback; see quantization caveats in Section 7 | 534,707,232 B (509.94 MB) | `a2486aa7ab023894c1921007f25215c9580a4ef0326c7d4907edcbd66260a442` |
| 4 | `config.json` | Model configuration (`architectures: ["Qwen3_5ForConditionalGeneration"]`, bf16) | 2,699 B | — (metadata; not in `SHA256SUMS.txt`) |
| 5 | `generation_config.json` | Generation defaults (EOS/PAD token ids, `use_cache`) | 164 B | — (metadata; not in `SHA256SUMS.txt`) |
| 6 | `tokenizer.json` | Tokenizer vocabulary and merges | 19,989,339 B | — (tokenizer; not in `SHA256SUMS.txt`) |
| 7 | `tokenizer_config.json` | Tokenizer configuration | 1,465 B | — (tokenizer; not in `SHA256SUMS.txt`) |
| 8 | `chat_template.jinja` | Jinja chat template used at training/evaluation time | 7,755 B | — (template; not in `SHA256SUMS.txt`) |
| 9 | `Modelfile.Q8_0` | Ollama import file for `Q8_0`: exact `SYSTEM_PROMPT`, thinking-disabled template, `temperature 0`, `top_p 1`, `num_ctx 8192` | 1,790 B | — (deployment config; not in `SHA256SUMS.txt`) |
| 10 | `Modelfile.Q4_K_M` | Ollama import file for `Q4_K_M` (same prompt/template; CPU fallback only) | 1,905 B | — (deployment config; not in `SHA256SUMS.txt`) |
| 11 | `SHA256SUMS.txt` | SHA256 manifest for the three weight files (lines 1–3) | 288 B | — (manifest; lists the three hashes above) |
| 12 | `README.md` | This Model Card (on Hugging Face: English `README.md` + Chinese `README_zh.md`; on ModelScope: Chinese `README.md` + English `README_en.md`) | — | — |

> The seven PNG figures referenced as `assets/*.png` are documentation-only assets for this Model Card and are not used at inference time.

### GitHub Repository Layout

This GitHub repository hosts all open-source code, reproducible training/evaluation scripts, ablation results, thesis figures, and deployment tooling. **Large model binaries (GGUF) are distributed via [GitHub Releases (`v3.0.0`)](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0) plus Hugging Face / ModelScope** rather than Git history:

```text
ke-parser-v3-qwen35-0.8b/
├── README.md / README_en.md        # Bilingual comprehensive Model Cards (ZH / EN)
├── LICENSE                         # Apache-2.0 License
├── assets/                         # 7 thesis-quality figures (PNG) + figures_pdf/ (vector PDF)
├── deploy/                         # Ollama Modelfiles, SHA256SUMS.txt, llama serve launchers
├── examples/                       # Stdlib-only infer_openai_compatible.py, JSON Schema, synthetic samples
├── data/README.md                  # Provenance & reproduction guide (no redistributed 3rd-party JSONLs)
├── notebooks/                      # Colab training notebooks (v2 / v3 GRPO)
├── scripts/
│   ├── v3/                         # Stage 3a/3b training, RLVR reward, unit tests, eval, GGUF bench & plotting
│   └── v2/                         # v2 data build, SFT training, VL ablation & rule baseline scripts
└── results/                        # Full ablation reports, 11 CSVs, eval_json/ & GGUF benchmark logs
```

### 4.1 Verify Downloads

**Linux (GNU coreutils) and macOS:**

```bash
cd ke-parser-v3
# Linux
sha256sum -c SHA256SUMS.txt
# macOS (if GNU coreutils are not installed)
shasum -a 256 -c SHA256SUMS.txt
```

Expected output:

```text
model.safetensors: OK
ke-parser-v3-qwen35-0.8b-Q8_0.gguf: OK
ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf: OK
```

**Windows PowerShell:**

```powershell
cd .\ke-parser-v3
Get-Content .\SHA256SUMS.txt | ForEach-Object {
    $expected, $file = $_ -split '\s+', 2
    $actual = (Get-FileHash -Path $file -Algorithm SHA256).Hash.ToLower()
    if ($actual -eq $expected) { "OK       $file" } else { "MISMATCH $file (expected $expected, got $actual)" }
}
```

To print the three hashes directly:

```powershell
Get-FileHash .\model.safetensors, `
             .\ke-parser-v3-qwen35-0.8b-Q8_0.gguf, `
             .\ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf `
             -Algorithm SHA256 | Format-Table -AutoSize
```

<a id="sec-5"></a>
## 5. Three-Stage Training Pipeline & RLVR Reward

<a id="sec-5-1"></a>
### 5.1 Pipeline Overview

```text
Qwen/Qwen3.5-0.8B  (bf16, Qwen3_5ForConditionalGeneration, 1,706,030,528 bytes)
        │
        ▼
Stage 1–2   v2      Full-parameter SFT
                  7 question types + hard-negative rejection
                  Pool: 11,905 deduplicated questions + 811 hard negatives
        │
        ▼
Stage 3a    v2.1    General answer-position-augmented incremental SFT (1 epoch)
                  v3_sft_patch.jsonl = 320 docs:
                    140 general prefix-answer augmentation docs
                  +  60 high-density LaTeX escaping docs
                  + 120 v2 stratified replay docs (25 hard negatives + 30 real OCR + 65 other positives)
        │
        ▼
Stage 3b    v3      RLVR / GRPO, 80 optimizer steps, bf16 LoRA (r=16, α=32, dropout=0.05)
                  Verifiable rule reward: strict JSON, structure F1/type/options,
                  answer alignment, stem cleanliness, hallucination penalty, negative FPR
        │
        ▼
merge_and_unload  →  model.safetensors (full bf16 weights)
                  →  llama.cpp GGUF conversion / quantization  →  Q8_0 (recommended) / Q4_K_M
```

<a id="sec-5-2"></a>
### 5.2 Stage 1–2 (v2): Full-Parameter SFT

- **Initialization:** `Qwen/Qwen3.5-0.8B` (bf16).
- **Objective:** full-parameter supervised fine-tuning to cover all seven question types, preserve options/sub-questions/answers/explanations, and reject hard negatives with `[]`.
- **Data:** the deduplicated 11,905-question pool plus 811 hard-negative documents, with cross-shard zero leakage (provenance in Section 10).
- **Hyperparameters:** the v3 ablation report does not record v2's optimizer hyperparameters (learning rate, schedule, steps); they are intentionally **not restated or guessed here**. The v2 checkpoint is the fixed starting point for Stage 3a and the main baseline in Section 6.

<a id="sec-5-3"></a>
### 5.3 Stage 3a (v2.1): General Answer-Position-Augmented Incremental SFT

Stage 3a is a light 1-epoch incremental SFT on `v3_sft_patch.jsonl` that adds **answer-position invariance** and **LaTeX escaping robustness** while replaying v2 data to prevent catastrophic forgetting.

| Data component | Docs | Purpose |
|---|---:|---|
| **Total `v3_sft_patch.jsonl`** | **320** | Stage 3a incremental SFT corpus |
| General prefix inline-answer augmentation | 140 | Answer markers placed at the question head, using only `（答：…）`, `[Ans:…]`, `<答:…>`, `★…★` |
| High-density LaTeX escaping | 60 | Fix unescaped backslashes in formula-heavy gold outputs |
| v2 stratified replay | 120 | 25 hard negatives + 30 real RapidOCR papers + 65 other positive papers |

| Hyperparameter | Value |
|---|---|
| `epochs` | `1.0` |
| `lr` | `8e-6` |
| `per_device_train_batch_size` | `1` |
| `gradient_accumulation_steps` | `16` (effective batch = 16) |
| `max_len` | `8192` |
| `warmup_ratio` | `0.05` |
| `val_ratio` | `0.05` |
| `seed` | `42` |

> **Zero test-template leakage.** Stage 3a uses only four generic question-head inline markers: `（答：…）`, `[Ans:…]`, `<答:…>`, and `★…★`. It never uses the `【A】` marker that defines `test_unseen`'s `prefix_bracket` mode. There is **zero literal overlap** between the augmentation markers and the test template. The `prefix_bracket` answer-accuracy jump from **20.7% to 77.2%** after Stage 3a therefore measures **position-invariant answer extraction**, not template memorization.

<a id="sec-5-4"></a>
### 5.4 Stage 3b (v3): RLVR/GRPO with Verifiable Rule Rewards

Stage 3b applies online RLVR/GRPO on top of v2.1. LoRA adapters are trained in bf16 and then merged back into full weights for `ckpt_v3_grpo/final`. The reward is computed entirely by deterministic Python rules in `reward_v3.py`, with no learned reward model.

| Item | Value |
|---|---|
| Initialization | v2.1 SFT weights |
| Method | bf16 LoRA, merged into full bf16 `model.safetensors` after training |
| LoRA `r` / `lora_alpha` / `lora_dropout` | `16` / `32` / `0.05` |
| **Merged optimizer steps** | **80** (the training script/notebook default cap is 120 steps; the delivered `ckpt_v3_grpo/final` is the **80-step** checkpoint) |
| `lr` | `5e-6` |
| `beta` (KL regularization) | `0.04` |
| `num_generations` | `4` |
| `per_device_train_batch_size` | `4` |
| `gradient_accumulation_steps` | `4` |
| `max_prompt_length` | `1536` |
| `max_completion_length` | `2048` |
| `temperature` | `0.7` |
| `top_p` | `1.0` |
| `seed` | `42` |
| Hardware | Colab Pro `A100-SXM4-40GB` |

<a id="sec-5-5"></a>
### 5.5 The `reward_v3.py` Multi-Objective Rule Reward

The GRPO trainer uses a **single deterministic reward function** (`ke_rlvr_reward_func` in `reward_v3.py`) whose evaluation protocol is aligned with `eval_v2.py`: normalized stem similarity threshold **0.72** with **greedy one-to-one matching**, answer normalization by type, and document-level hallucination / false-positive accounting. Rewards are clipped to **`[-1.5, 1.0]`**.

**Matching and answer-normalization protocol**

| Step | Rule |
|---|---|
| Stem normalization | Remove all non-word characters (`[\W_]+`) and lowercase; compare with `difflib.SequenceMatcher` ratio |
| Question matching | For each gold question, greedily pick the unused prediction with the highest stem similarity; accept iff **similarity ≥ 0.72** |
| `single_choice` answer | Keep `A–H` after uppercasing; take the first remaining letter |
| `multi_choice` answer | Keep `A–H`, deduplicate, sort ascending (e.g. `"ACD"`) |
| `true_false` answer | Normalize `true/t/对/正确/√/yes/1` → `对`; `false/f/错/错误/×/x/no/0` → `错` |
| Objective answers | `single_choice`, `multi_choice`, `true_false`: exact match after normalization |
| Subjective answers | `fill_blank`, `short_answer`, `composite`, `coding`: `SequenceMatcher` similarity; correct iff **≥ 0.80** |
| Hallucination | A gold question whose normalized answer is empty is a hallucination iff the matched prediction has a non-empty answer |

**JSON parsing levels used by the reward**

| Level | Definition | `r_json` (positive) | Negative-branch treatment |
|---|---|---:|---|
| `strict` | `json.loads(raw.strip())` succeeds and returns a `list` — no fence stripping, no control-character tolerance, no backslash repair | `1.0` | valid `[]` → **+1.0** |
| `tolerant` | Strip Markdown fences, extract outermost `[...]`, `json.loads(..., strict=False)`, and if needed repair unescaped LaTeX backslashes (`(?<!\\)\\(?!["\\/bfnrtu])` → `\\\\`) then parse with `strict=False` | `0.2` | valid `[]` → **+0.3** |
| `failed` | All of the above fail | — (positive → **−1.2**) | **−1.2** |

**Sub-scores**

| Sub-score | Definition |
|---|---|
| `r_json` | `1.0` for strict parse, `0.2` for tolerant parse (positive branch) |
| `F1` | `2 * matched / max(len(gold) + len(pred), 1)` |
| `type_acc` | matched predictions with the correct `type` / `matched` |
| `opts_acc` | matched choice questions whose predicted option text equals gold for every gold option key / number of gold choice questions |
| `r_struct` | with choice questions: `0.50 * F1 + 0.25 * type_acc + 0.25 * opts_acc`; without choice questions: `0.75 * F1 + 0.25 * type_acc` |
| `r_ans` | mean answer credit over gold questions that have an answer (`0` if none) |
| `r_clean` | `1.0` iff: no thinking start/end tags, no Markdown code fence (a leading/trailing triple-backtick fence or any line starting with three backticks), output starts with `[` and ends with `]`, and no predicted stem starts with an answer marker (`（答：`, `（答案：`, `[Ans:`, `<答:`, `★A`–`★H`/对/错, `【答案】`, `【正确答案】`, `【标准答案】`) |
| `halluc_rate` | `hallucinated gold questions / max(no-answer gold questions, 1)` |

**Reward formulas**

```text
Positive document, has at least one gold answer:
    score = 0.25 * r_json + 0.35 * r_struct + 0.30 * r_ans + 0.10 * r_clean - 1.20 * halluc_rate

Positive document, all gold questions have empty answers:
    score = 0.25 * r_json + 0.65 * r_struct + 0.10 * r_clean - 1.20 * halluc_rate

Positive branch fallback — JSON parse failed or gold is not a valid non-empty list
(note: `gold == []` is routed to the negative branch before this check):
    score = -1.2
```

**Negative branch** (`is_negative=True`, or forced whenever `gold == []`)

| Model output | Reward |
|---|---:|
| Non-empty prediction (any hallucinated question → false positive) | **−1.5** |
| Strict-valid `[]` | **+1.0** |
| Tolerant-valid `[]` | **+0.3** |
| Parse failure | **−1.2** |

> The negative branch deliberately gives a strict `[]` (`+1.0`) more reward than a tolerant-but-valid `[]` (`+0.3`), which is still positive reward, while any non-empty output receives the harshest penalty (`−1.5`). This is why the 0.0% negative FPR from v2 is preserved through Stage 3a and Stage 3b.

<a id="sec-6"></a>
## 6. Evaluation & Ablation Analysis

All neural routes (`v2`, `v2.1`, `v3`) are evaluated by the same `eval_v2.py` protocol on four fixed test sets:

| Split | Docs | Gold questions | What it tests |
|---|---:|---:|---|
| `test_seen` | 150 | 1,232 | In-distribution mixed papers (all 7 types, standard + position variants) |
| `test_unseen` | 150 | 1,209 | Unseen papers with shifted answer-position modes (`prefix_bracket`, `tail_grouped_exp`, `partial_answers`, `tail_table`, `none`) |
| `test_real_ocr` | 100 | 808 | Real RapidOCR + XY-Cut++ full papers with OCR noise, footers, and isolated answer/explanations |
| `test_negative` | 100 | 0 | Hard negatives: textbook prose, lecture notes, lab manuals, syllabi, blank answer sheets, READMEs |

**Metric definitions (aligned with `eval_v2.py`)**

| Metric | Definition |
|---|---|
| Recall / Precision / F1 | Question matching by normalized stem similarity ≥ 0.72, greedy one-to-one; `F1 = 2·matched/(gold+pred)` |
| Type accuracy | Fraction of matched questions with the correct `type` |
| Stem exact | Fraction of matched questions whose stem matches gold exactly (after cleanup) |
| Options all correct | Fraction of choice questions whose `options` map matches gold for every gold option key |
| Sub-question alignment | Alignment rate of `sub_questions` for `composite` questions |
| Code completeness | Fraction of `coding` questions whose code block/indentation is fully preserved |
| Answer accuracy | Normalized answer match (objective exact; subjective similarity ≥ 0.80) |
| Answer similarity | Mean normalized answer similarity |
| Hallucination rate | Among gold questions with empty answers, fraction where the prediction invents a non-empty answer |
| Negative FPR | On `test_negative`, fraction of documents with a non-empty prediction |
| Strict JSON | Raw trimmed output parses as a JSON list with plain `json.loads` |
| Tolerant JSON | Strict or repaired by the L2/L3 tolerant parser (fence stripping, `strict=False`, LaTeX backslash repair) |
| s/doc | Seconds per document, as recorded in the ablation report |

> **Data-consistency check:** the report runs 37 summary-vs-details checks: **34 OK, 3 DIFF, 0 SKIP**. All 3 DIFFs occur only in the legacy `rules_v2` baseline's `by_type.{composite,coding}.precision` fields, caused by `eval_rules_v2.py` using `max(pred, 1)` as denominator when `pred == 0`. All neural models (`v2`, `v2.1`, `v3`) pass **100%** of summary and details-mapping checks on all four splits.

<a id="sec-6-1"></a>
### 6.1 Five-Route Main Comparison

The five routes are: **`rules_v2`** (non-neural rule/heuristic baseline), **v1 Qwen3-0.6B** (early 0.6B single-choice-only baseline, marked `*`), **v2** (Qwen3.5-0.8B full-parameter SFT), **v2.1** (Stage 3a general position-augmented SFT), and **v3** (Stage 3b SFT + 80-step RLVR/GRPO).

> `*` **v1 Qwen3-0.6B is only a `single_choice` baseline** from `v2/results/thesis_charts/main_comparison.csv`; it has values only for `test_seen` and `test_unseen` and is **not directly comparable** to the full seven-type routes. Its numbers are shown for historical context only.

#### 6.1.1 Structural Extraction Metrics

| Split | Route | Docs | Gold Q | Pred Q | Matched Q | Recall | Precision | **F1** | Type acc | Stem exact | Options all | Sub-align | Code complete |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test_seen`** | `rules_v2` | 150 | 1,232 | 1,046 | 750 | 60.9% | 71.7% | 65.8% | 69.2% | 51.8% | 63.4% | 0.0% | 23.1% |
| | `v1_qwen3_0.6b` * | 150 | 2,190 | 2,037 | 2,026 | 92.5% | 99.5% | 95.9% | — | 91.0% | 87.3% | — | — |
| | `v2_qwen3.5_0.8b` | 150 | 1,232 | 1,211 | 1,207 | **98.0%** | 99.7% | **98.8%** | **99.5%** | **97.4%** | **96.1%** | **90.9%** | 96.2% |
| | `v21_sft_patch` | 150 | 1,232 | 1,195 | 1,191 | 96.7% | 99.7% | 98.2% | 99.2% | 96.5% | 94.7% | 83.6% | 98.1% |
| | **`v3_sft_grpo`** | 150 | 1,232 | 1,191 | 1,188 | 96.4% | **99.8%** | 98.1% | 99.2% | 96.2% | 94.1% | 83.6% | **100.0%** |
| **`test_unseen`** | `rules_v2` | 150 | 1,209 | 287 | 207 | 17.1% | 72.1% | 27.7% | 58.9% | 14.7% | 12.4% | 0.0% | 5.9% |
| | `v1_qwen3_0.6b` * | 150 | 2,330 | 1,990 | 1,980 | 85.0% | 99.5% | 91.7% | — | 82.7% | 80.2% | — | — |
| | `v2_qwen3.5_0.8b` | 150 | 1,209 | 1,162 | 1,152 | 95.3% | 99.1% | 97.2% | **99.8%** | 93.8% | **95.0%** | 82.9% | **96.1%** |
| | `v21_sft_patch` | 150 | 1,209 | 1,163 | 1,153 | 95.4% | 99.1% | 97.2% | 99.7% | **94.5%** | 94.1% | **84.3%** | 94.1% |
| | **`v3_sft_grpo`** | 150 | 1,209 | 1,164 | 1,154 | **95.5%** | 99.1% | **97.3%** | 99.6% | **94.5%** | 93.7% | **84.3%** | **96.1%** |
| **`test_real_ocr`** | `rules_v2` | 100 | 808 | 663 | 495 | 61.3% | 74.7% | 67.3% | 71.5% | 53.2% | 52.1% | 0.0% | 10.9% |
| | `v1_qwen3_0.6b` * | — | — | — | — | — | — | — | — | — | — | — | — |
| | `v2_qwen3.5_0.8b` | 100 | 808 | 769 | 767 | 94.9% | **99.7%** | 97.3% | **100.0%** | 93.1% | 83.4% | **94.3%** | 93.5% |
| | `v21_sft_patch` | 100 | 808 | 780 | 777 | 96.2% | 99.6% | 97.9% | **100.0%** | 93.8% | 86.0% | 88.6% | 91.3% |
| | **`v3_sft_grpo`** | 100 | 808 | 789 | 786 | **97.3%** | 99.6% | **98.4%** | **100.0%** | **94.9%** | **87.2%** | 88.6% | **93.5%** |

#### 6.1.2 Answer Quality & Engineering Metrics

| Split | Route | Docs | **Answer acc** | Answer sim | Hallucination | **Strict JSON** | Tolerant JSON | s/doc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`test_seen`** | `rules_v2` | 150 | 19.4% | 0.1947 | 0.0% | — | 100.0% | 0.04 |
| | `v1_qwen3_0.6b` * | 150 | 98.4% | — | — | 93.3% | 93.3% | — |
| | `v2_qwen3.5_0.8b` | 150 | **96.7%** | **0.9710** | 0.0% | **98.0%** | **98.0%** | 12.68 |
| | `v21_sft_patch` | 150 | 96.4% | 0.9665 | 0.0% | 96.0% | 96.0% | 7.85 |
| | **`v3_sft_grpo`** | 150 | 95.9% | 0.9614 | 0.0% | 96.0% | 96.0% | 5.64 |
| **`test_unseen`** | `rules_v2` | 150 | 2.6% | 0.0258 | 0.0% | — | 100.0% | 0.04 |
| | `v1_qwen3_0.6b` * | 150 | 85.6% | — | — | 85.3% | 85.3% | — |
| | `v2_qwen3.5_0.8b` | 150 | 72.6% | 0.7283 | **0.0%** | **96.7%** | **96.7%** | 15.92 |
| | `v21_sft_patch` | 150 | 89.9% | 0.9024 | 0.5% | 96.0% | 96.0% | 4.86 |
| | **`v3_sft_grpo`** | 150 | **91.2%** | **0.9157** | 0.25% | 96.0% | 96.0% | 5.28 |
| **`test_real_ocr`** | `rules_v2` | 100 | 15.5% | 0.1557 | 0.7% | — | 100.0% | 5.83 |
| | `v2_qwen3.5_0.8b` | 100 | 93.2% | 0.9313 | 0.0% | 95.0% | 95.0% | 18.97 |
| | `v21_sft_patch` | 100 | 95.3% | 0.9541 | 0.0% | 95.0% | 97.0% | 6.15 |
| | **`v3_sft_grpo`** | 100 | **96.5%** | **0.9672** | **0.0%** | **97.0%** | **98.0%** | 6.26 |

#### 6.1.3 Negative Rejection (`test_negative`, 100 hard negatives, 0 gold questions)

| Route | Docs | Pred Q | **Negative FPR** | Strict JSON | Tolerant JSON | s/doc |
|---|---:|---:|---:|---:|---:|---:|
| `rules_v2` | 100 | 0 | 15.0% | — | 100.0% | 0.63 |
| `v1_qwen3_0.6b` * | — | — | — | — | — | — |
| `v2_qwen3.5_0.8b` | 100 | 0 | **0.0%** | 100.0% | 100.0% | 0.08 |
| `v21_sft_patch` | 100 | 0 | **0.0%** | 100.0% | 100.0% | 0.05 |
| **`v3_sft_grpo`** | 100 | 0 | **0.0%** | 100.0% | 100.0% | 0.05 |

> **Reading the trade-off honestly:** v3 is not uniformly best on every single cell. On `test_seen`, v2 retains the highest recall (98.0%), F1 (98.8%), and answer accuracy (96.7%), while v3 is slightly lower (96.4% / 98.1% / 95.9%) but reaches **100.0% code completeness** and the highest precision (**99.8%**). The gains from Stages 3a and 3b are concentrated exactly where v2 was weak: **unseen answer positions** and **real OCR strict JSON**. The `s/doc` values are reported as recorded in the ablation run; the controlled hardware benchmark is in Section 7.

![Five-route main comparison](../assets/fig1_5route_main_comparison.png)

*Figure 1. Main comparison of the five routes across `test_seen`, `test_unseen`, `test_real_ocr`, and `test_negative` (structure F1, answer accuracy, strict/tolerant JSON, and negative FPR).*

<a id="sec-6-2"></a>
### 6.2 Stage-by-Stage Delta (pp)

In the tables below, `Δv2→v2.1` is the net contribution of Stage 3a (general answer-position-augmented SFT), `Δv2.1→v3` is the net contribution of Stage 3b (RLVR/GRPO, 80 steps), `Δv2→v3` is the cumulative change, and `Δrules→v3` is the total gain over the non-neural `rules_v2` baseline. All values are percentage points (pp).

#### `test_seen`

| Metric | v2 | v2.1 | v3 | rules_v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δrules→v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall | 98.0% | 96.7% | 96.4% | 60.9% | -1.30 | -0.24 | -1.54 | +35.55 |
| Precision | 99.7% | 99.7% | 99.8% | 71.7% | +0.00 | +0.08 | +0.08 | +28.05 |
| F1 | 98.8% | 98.2% | 98.1% | 65.8% | -0.66 | -0.09 | -0.75 | +32.21 |
| Type accuracy | 99.5% | 99.2% | 99.2% | 69.2% | -0.26 | +0.00 | -0.26 | +30.04 |
| Options all correct | 96.1% | 94.7% | 94.1% | 63.4% | -1.37 | -0.60 | -1.97 | +30.71 |
| Answer accuracy | 96.7% | 96.4% | 95.9% | 19.4% | -0.29 | -0.58 | -0.87 | +76.45 |
| Hallucination | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 | +0.00 | +0.00 | +0.00 |
| Strict JSON | 98.0% | 96.0% | 96.0% | — | -2.00 | +0.00 | -2.00 | — |
| Tolerant JSON | 98.0% | 96.0% | 96.0% | 100.0% | -2.00 | +0.00 | -2.00 | -4.00 |

#### `test_unseen`

| Metric | v2 | v2.1 | v3 | rules_v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δrules→v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall | 95.3% | 95.4% | 95.5% | 17.1% | +0.08 | +0.08 | +0.16 | +78.33 |
| Precision | 99.1% | 99.1% | 99.1% | 72.1% | +0.00 | +0.00 | +0.00 | +27.01 |
| F1 | 97.2% | 97.2% | 97.3% | 27.7% | +0.05 | +0.04 | +0.09 | +69.59 |
| Type accuracy | 99.8% | 99.7% | 99.6% | 58.9% | -0.18 | -0.08 | -0.26 | +40.63 |
| Options all correct | 95.0% | 94.1% | 93.7% | 12.4% | -0.86 | -0.43 | -1.29 | +81.30 |
| **Answer accuracy** | 72.6% | 89.9% | **91.2%** | 2.6% | **+17.29** | **+1.35** | **+18.64** | **+88.64** |
| Hallucination | 0.0% | 0.50% | 0.25% | 0.0% | +0.50 | -0.25 | +0.25 | +0.25 |
| Strict JSON | 96.7% | 96.0% | 96.0% | — | -0.67 | +0.00 | -0.67 | — |
| Tolerant JSON | 96.7% | 96.0% | 96.0% | 100.0% | -0.67 | +0.00 | -0.67 | -4.00 |

#### `test_real_ocr`

| Metric | v2 | v2.1 | v3 | rules_v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δrules→v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall | 94.9% | 96.2% | 97.3% | 61.3% | +1.23 | +1.12 | +2.35 | +36.02 |
| Precision | 99.7% | 99.6% | 99.6% | 74.7% | -0.12 | +0.00 | -0.12 | +24.96 |
| F1 | 97.3% | 97.9% | 98.4% | 67.3% | +0.59 | +0.57 | +1.16 | +31.13 |
| Type accuracy | 100.0% | 100.0% | 100.0% | 71.5% | +0.00 | +0.00 | +0.00 | +28.48 |
| Options all correct | 83.4% | 86.0% | 87.2% | 52.1% | +2.60 | +1.20 | +3.80 | +35.07 |
| Answer accuracy | 93.2% | 95.3% | 96.5% | 15.5% | +2.13 | +1.21 | +3.34 | +81.00 |
| Hallucination | 0.0% | 0.0% | 0.0% | 0.7% | +0.00 | +0.00 | +0.00 | -0.67 |
| Strict JSON | 95.0% | 95.0% | 97.0% | — | +0.00 | +2.00 | +2.00 | — |
| Tolerant JSON | 95.0% | 97.0% | 98.0% | 100.0% | +2.00 | +1.00 | +3.00 | -2.00 |

#### `test_negative`

| Metric | v2 | v2.1 | v3 | rules_v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δrules→v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Negative FPR | 0.0% | 0.0% | 0.0% | 15.0% | +0.00 | +0.00 | +0.00 | -15.00 |
| Strict JSON | 100.0% | 100.0% | 100.0% | — | +0.00 | +0.00 | +0.00 | — |
| Tolerant JSON | 100.0% | 100.0% | 100.0% | 100.0% | +0.00 | +0.00 | +0.00 | +0.00 |

> **Note on hallucination display.** The raw summary value for v3 on `test_unseen` is `halluc_rate = 0.0025` (**0.25%**); the delta table and narrative use 0.25% (+0.25 pp vs v2, -0.25 pp vs v2.1). One summary table in the source report rounds this cell to 0.2%.

![Delta ablation](../assets/fig4_delta_ablation.png)

*Figure 4. Bidirectional delta bars for Δv2→v2.1, Δv2.1→v3, and Δv2→v3 across metrics and splits.*

<a id="sec-6-3"></a>
### 6.3 Answer-Position Generalization & `prefix_bracket` Reversal

`test_unseen` partitions its 150 documents into five answer-position modes. `prefix_bracket` is the mode that broke v2: 28 documents / 232 gold questions where the answer marker sits immediately after the question number at the head of the question (e.g. `【A】`), a position combination never seen in v2's training distribution. v2 could extract the stems but was insensitive to the answer position.

#### Per-`ans_mode` Breakdown on `test_unseen`

| `ans_mode` | Method | Docs | JSON-fail docs | Gold Q | Matched Q | Recall | Ans-gold | Ans-ok | **Answer acc** | Ans-lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prefix_bracket` | `rules_v2` | 28 | — | 232 | 40 | 17.2% | 232 | 12 | 5.2% | 220 |
| | `v2` | 28 | 2 | 232 | 203 | 87.5% | 232 | 48 | 20.7% | 184 |
| | `v2.1` | 28 | 3 | 232 | 200 | 86.2% | 232 | 179 | **77.2%** | 53 |
| | **`v3`** | 28 | 2 | 232 | 211 | **91.0%** | 232 | 190 | **81.9%** | **42** |
| `tail_grouped_exp` | `rules_v2` | 27 | — | 204 | 31 | 15.2% | 204 | 0 | 0.0% | 204 |
| | `v2` | 27 | 1 | 204 | 195 | 95.6% | 204 | 183 | 89.7% | 21 |
| | `v2.1` | 27 | 0 | 204 | 200 | 98.0% | 204 | 188 | 92.2% | 16 |
| | **`v3`** | 27 | 0 | 204 | 200 | **98.0%** | 204 | 190 | **93.1%** | **14** |
| `partial_answers` | `rules_v2` | 40 | — | 337 | 54 | 16.0% | 127 | 9 | 7.1% | 118 |
| | `v2` | 40 | 1 | 337 | 324 | 96.1% | 127 | 117 | 92.1% | 10 |
| | `v2.1` | 40 | 2 | 337 | 322 | 95.5% | 127 | 119 | **93.7%** | **8** |
| | **`v3`** | 40 | 3 | 337 | 312 | 92.6% | 127 | 117 | 92.1% | 10 |
| `tail_table` | `rules_v2` | 31 | — | 247 | 60 | 24.3% | 247 | 0 | 0.0% | 247 |
| | `v2` | 31 | 1 | 247 | 242 | 98.0% | 247 | 240 | 97.2% | 7 |
| | `v2.1` | 31 | 1 | 247 | 242 | 98.0% | 247 | 242 | **98.0%** | **5** |
| | **`v3`** | 31 | 1 | 247 | 242 | **98.0%** | 247 | 242 | **98.0%** | **5** |
| `none` | `rules_v2` | 24 | — | 189 | 22 | 11.6% | 0 | 0 | — | 0 |
| | `v2` | 24 | 0 | 189 | 188 | 99.5% | 0 | 0 | — | 0 |
| | `v2.1` | 24 | 0 | 189 | 189 | **100.0%** | 0 | 0 | — | 0 |
| | **`v3`** | 24 | 0 | 189 | 189 | **100.0%** | 0 | 0 | — | 0 |

#### `prefix_bracket` Per-Type Detail

| Type | Ans-gold | v2 answer acc | v2.1 answer acc | v3 answer acc | v2 ans-lost | v2.1 ans-lost | v3 ans-lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_choice` | 121 | 0.0% | 75.2% | **79.3%** | 121 | 30 | 25 |
| `multi_choice` | 19 | 0.0% | 94.7% | **100.0%** | 19 | 1 | 0 |
| `true_false` | 34 | 0.0% | 85.3% | **88.2%** | 34 | 5 | 4 |
| `fill_blank` | 13 | 61.5% | 61.5% | **76.9%** | 5 | 5 | 3 |
| `short_answer` | 20 | **85.0%** | 80.0% | 80.0% | 3 | 4 | 4 |
| `composite` | 14 | **92.9%** | 64.3% | 71.4% | 1 | 5 | 4 |
| `coding` | 11 | **90.9%** | 72.7% | 81.8% | 1 | 3 | 2 |

**How to read this reversal:**

1. **v2 fails positionally, not structurally.** On `prefix_bracket`, v2 still gets 87.5% recall (203 matched of 232), but only 20.7% answer accuracy (`ans_lost = 184`). Its answers are usually placed at the tail or in a separate section, so the question-head answer marker is effectively invisible to it.
2. **v2.1 reverses the failure without seeing the test template.** Stage 3a teaches only the general notion that an answer can follow the question head, using four markers (`（答：…）`, `[Ans:…]`, `<答:…>`, `★…★`) that have zero literal overlap with `【A】`. `prefix_bracket` answer accuracy jumps **+56.47 pp** (20.7% → 77.2%) and `ans_lost` drops from 184 to 53. The gain is generalization of position invariance, not memorization.
3. **v3 sharpens the alignment.** GRPO's fine-grained answer-alignment reward pushes `prefix_bracket` to **81.9%** (+4.74 pp over v2.1), `ans_lost` to **42**, and recall to **91.0%**. On `multi_choice`, answer accuracy reaches 100.0%.
4. **The gain is not exclusive to `prefix_bracket`.** The other answer-position modes also improve: `tail_grouped_exp` 89.7% → 92.2% → 93.1%; `partial_answers` 92.1% → 93.7% → 92.1%; `tail_table` 97.2% → 98.0% → 98.0%; `none` recall reaches 100.0% from v2.1 onward. Modes whose answer placement differs from v2's training distribution benefit most.
5. **Honest exceptions.** On `prefix_bracket`, `short_answer`, `composite`, and `coding` decrease after Stage 3a relative to v2 (85.0→80.0, 92.9→64.3, 90.9→72.7) before partially recovering in v3 (`composite` 71.4%, `coding` 81.8%); `composite` and `coding` remain the structural bottlenecks. The largest v2→v2.1 gains on `prefix_bracket` are `multi_choice` (+94.74 pp), `true_false` (+85.29 pp), and `single_choice` (+75.21 pp) — short-answer types whose correctness is most sensitive to answer position.

![prefix_bracket breakthrough](../assets/fig2_prefix_bracket_breakthrough.png)

*Figure 2. The `prefix_bracket` reversal: answer accuracy 20.7% (v2) → 77.2% (v2.1) → 81.9% (v3) with zero `【A】` template overlap, plus the per-type breakdown.*

<a id="sec-6-4"></a>
### 6.4 Per-Type Breakdown & Real-OCR Option-Layout Evolution

Each cell in the following three tables is **Recall / Answer accuracy**. The last column is the v2 → v3 change in percentage points.

#### `test_seen` (1,232 gold questions)

| Type | Gold Q | `rules_v2` | v2 | v2.1 | **v3** | Δv2→v3 (Recall / Answer) |
|---|---:|---:|---:|---:|---:|---:|
| `single_choice` | 548 | 69.5% / 21.9% | 98.4% / 98.0% | 97.3% / 97.8% | 96.7% / 96.8% | -1.64 / -1.30 |
| `multi_choice` | 113 | 65.5% / 16.0% | 97.4% / 97.0% | 97.4% / 95.0% | 97.4% / 95.0% | +0.00 / -2.00 |
| `true_false` | 188 | 61.7% / 6.7% | 98.9% / 98.7% | 97.9% / 98.7% | 97.3% / 98.0% | -1.60 / -0.67 |
| `fill_blank` | 172 | 57.6% / 19.3% | 98.8% / 98.6% | 97.7% / 97.9% | 98.3% / 98.6% | -0.58 / +0.00 |
| `short_answer` | 104 | 58.7% / 35.2% | 93.3% / 90.9% | 95.2% / 94.3% | 94.2% / 93.2% | +0.96 / +2.27 |
| `composite` | 55 | 12.7% / 10.6% | 96.4% / 89.4% | 83.6% / 80.8% | 83.6% / 78.7% | -12.72 / -10.64 |
| `coding` | 52 | 23.1% / 22.2% | 100.0% / 88.9% | 98.1% / 93.3% | 100.0% / 95.6% | +0.00 / +6.67 |

#### `test_unseen` (1,209 gold questions)

| Type | Gold Q | `rules_v2` | v2 | v2.1 | **v3** | Δv2→v3 (Recall / Answer) |
|---|---:|---:|---:|---:|---:|---:|
| `single_choice` | 596 | 16.1% / 0.5% | 96.3% / 67.0% | 96.6% / 90.1% | 96.3% / **91.1%** | +0.00 / **+24.07** |
| `multi_choice` | 99 | 14.1% / 0.0% | 99.0% / 64.5% | 99.0% / 96.8% | 100.0% / **98.4%** | +1.01 / **+33.87** |
| `true_false` | 162 | 21.0% / 0.0% | 95.1% / 65.0% | 96.3% / 93.2% | 96.9% / **94.2%** | +1.85 / **+29.12** |
| `fill_blank` | 131 | 19.9% / 7.9% | 91.6% / 86.5% | 90.1% / 86.5% | 90.1% / 88.8% | -1.52 / +2.24 |
| `short_answer` | 100 | 25.0% / 8.5% | 96.0% / 91.5% | 95.0% / 94.4% | 95.0% / 94.4% | -1.00 / +2.82 |
| `composite` | 70 | 12.9% / 8.9% | 87.1% / 73.3% | 88.6% / 77.8% | 88.6% / 80.0% | +1.43 / +6.67 |
| `coding` | 51 | 5.9% / 5.4% | 96.1% / **97.3%** | 94.1% / 81.1% | 96.1% / 86.5% | +0.00 / -10.81 |

#### `test_real_ocr` (808 gold questions)

| Type | Gold Q | `rules_v2` | v2 | v2.1 | **v3** | Δv2→v3 (Recall / Answer) |
|---|---:|---:|---:|---:|---:|---:|
| `single_choice` | 428 | 65.6% / 14.8% | 94.6% / 93.7% | 96.7% / 97.2% | 98.1% / **98.9%** | +3.50 / +5.13 |
| `multi_choice` | 71 | 71.8% / 9.4% | 93.0% / 87.5% | 95.8% / 90.6% | 97.2% / 92.2% | +4.22 / +4.69 |
| `true_false` | 89 | 64.0% / 7.0% | 92.1% / 88.7% | 94.4% / 94.4% | 94.4% / 94.4% | +2.25 / +5.64 |
| `fill_blank` | 81 | 67.9% / 20.3% | 98.8% / 98.6% | 97.5% / 97.1% | 97.5% / 97.1% | -1.24 / -1.45 |
| `short_answer` | 58 | 60.3% / 35.7% | 98.3% / 97.6% | 94.8% / 92.9% | 96.5% / 92.9% | -1.73 / -4.76 |
| `composite` | 35 | 11.4% / 6.1% | 97.1% / 97.0% | 94.3% / 90.9% | 94.3% / 90.9% | -2.85 / -6.06 |
| `coding` | 46 | 26.1% / 28.6% | 93.5% / 85.7% | 95.7% / 89.3% | 97.8% / 92.9% | +4.35 / +7.15 |

**Type-level reading.** On `test_unseen`, `single_choice` answer accuracy moves 67.0% → 90.1% → 91.1%, `fill_blank` 86.5% → 86.5% → 88.8%, and `composite` 73.3% → 77.8% → 80.0%. The type-level gains map directly onto the three targeted weaknesses: **answer position**, **escaping**, and **complex answer structure**. Two structural bottlenecks remain visible: `composite` recall stays at 83.6% on `test_seen` and 88.6% on `test_unseen`, and `coding` answer accuracy on `test_unseen` drops from v2's 97.3% to 86.5% in v3 (v2.1 was 81.1%). On `test_real_ocr`, every non-choice type is close to saturation except `composite` answer accuracy (90.9%) and `short_answer` (92.9%); the largest OCR-side improvement is `coding` (+4.35 pp recall, +7.15 pp answer accuracy).

#### `test_real_ocr`: Option-Layout Evolution

`test_real_ocr` contains two choice-option layouts from real OCR: `inline` (options on the same line as the stem or compactly grouped) and `vertical` (one option per line), plus the `all` aggregate. `opts_all` is the fraction of choice questions where every gold option text matches.

| Layout | Method | Docs | Choice gold | Options ok | **Options all** | Ans gold | Ans ok | **Answer acc** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `inline` | v2 | 29 | 135 | 104 | 77.0% | 190 | 180 | 94.7% |
| | v2.1 | 29 | 135 | 113 | 83.7% | 190 | 185 | 97.4% |
| | **v3** | 29 | 135 | 114 | **84.4%** | 190 | 185 | **97.4%** |
| `vertical` | v2 | 71 | 364 | 312 | 85.7% | 468 | 433 | 92.5% |
| | v2.1 | 71 | 364 | 316 | 86.8% | 468 | 442 | 94.4% |
| | **v3** | 71 | 364 | 321 | **88.2%** | 468 | 450 | **96.2%** |
| **`all`** | v2 | 100 | 499 | 416 | 83.4% | 658 | 613 | 93.2% |
| | v2.1 | 100 | 499 | 429 | 86.0% | 658 | 627 | 95.3% |
| | **v3** | 100 | 499 | 435 | **87.2%** | 658 | 635 | **96.5%** |

#### `test_real_ocr`: Strict JSON vs Tolerant JSON

| Method | Strict JSON | Tolerant JSON | Gap (pp) | Docs repaired by tolerant parser | Strict-fail docs |
|---|---:|---:|---:|---:|---:|
| v2 | 95.0% | 95.0% | +0.00 | 0 | 5 |
| v2.1 | 95.0% | 97.0% | +2.00 | 2 | 5 |
| **v3** | **97.0%** | **98.0%** | +1.00 | 1 | **3** |

On `test_real_ocr`, the all-layout options-all rate rises from 83.4% (v2) to 86.0% (v2.1) and 87.2% (v3); `inline` goes 77.0% → 83.7% → 84.4%, and `vertical` goes 85.7% → 86.8% → 88.2%. Full-set answer accuracy rises 93.2% → 95.3% → 96.5%. Strict JSON failures fall from 5 docs (v2) to 5 (v2.1) to **3** (v3), while the strict-tolerant gap is +0.00 pp (0 docs) → +2.00 pp (2 docs) → +1.00 pp (1 doc). OCR noise and formula escaping keep strict JSON the hardest single step; Stage 3a's 60 LaTeX-escaping documents and Stage 3b's strict-JSON reward have pushed strict failures down to single digits, and the remaining boundary documents are recoverable by the production tolerant parser.

![Real OCR and per-type evolution](../assets/fig3_real_ocr_and_per_type.png)

*Figure 3. Real-OCR option-layout evolution (`inline` / `vertical` / `all`) and the seven-type recall / answer-accuracy heatmap across `test_seen`, `test_unseen`, and `test_real_ocr`.*

<a id="sec-6-5"></a>
### 6.5 Trade-offs & JSON Failure Attribution

The v3 result is deliberately reported with its costs, not only its gains.

#### 6.5.1 Small `test_seen` Fluctuations

- **v2 → v2.1 drops on `test_seen`:** recall -1.30 pp, F1 -0.66 pp, type accuracy -0.26 pp, stem exact -0.89 pp, options all correct -1.37 pp, sub-question alignment -7.27 pp, answer accuracy -0.29 pp, strict JSON -2.00 pp, tolerant JSON -2.00 pp.
- **v2.1 → v3 drops on `test_seen`:** recall -0.24 pp, F1 -0.09 pp, stem exact -0.32 pp, options all correct -0.60 pp, answer accuracy -0.58 pp.
- **Net v2 → v3 on `test_seen`:** F1 -0.75 pp, answer accuracy -0.87 pp, strict JSON -2.00 pp (all of the JSON change occurs in v2 → v2.1; v2.1 → v3 is +0.00 pp). In exchange, v3 reaches **100.0% code completeness** (v2: 96.2%) and **99.8% precision** (v2: 99.7%).

This is the expected **generalization trade-off**: Stage 3a trades a small in-distribution dip for a large `test_unseen` answer-accuracy gain (+17.29 pp), and Stage 3b consolidates the gain without further loss on JSON validity. It reflects a shift toward position-invariant behavior rather than overfitting to the seen split, and should be discussed transparently.

#### 6.5.2 Hallucination & Negative False-Positive Rate

- **`test_unseen` hallucination rate** (fraction of gold no-answer questions answered by the model): **v2 0.00% → v2.1 0.50% → v3 0.25%**. General answer-position augmentation makes the model more willing to "look for" an answer and slightly raises hallucination on the few unanswerable questions in `test_unseen`; the RLVR reward explicitly penalizes hallucination and brings it back down to 0.25%, which is still above v2's zero-hallucination starting point. This is a real, measurable cost of the generalization gain.
- **`test_seen` hallucination rate:** 0.00% → 0.00% → 0.00%.
- **`test_real_ocr` hallucination rate:** 0.00% → 0.00% → 0.00%.
- **`test_negative` FPR:** **0.00% → 0.00% → 0.00%** (rule baseline `rules_v2`: 15.0%). Stage 3a's 120-document stratified replay (including 25 hard negatives) and Stage 3b's negative-branch reward together hold the "never mistake prose for an exam" line.

#### 6.5.3 Strict JSON Failure Migration (v2 → v2.1 → v3)

A document is a **strict JSON failure** when `strict_json_ok=False`; `repaired_by_tolerant=True` means strict parsing failed but the L2/L3 tolerant parser succeeded. Per-document status is written as a three-character string over `(v2, v2.1, v3)`, where `P` = strict pass and `F` = strict fail (e.g. `FPP` = failed in v2, repaired and held in v2.1/v3). "Fixed", "still failing", and "new failure" compare strict-pass status across adjacent stages.

| Split | v2 fail | v2.1 fail | v3 fail | v2→v2.1 fixed | v2→v2.1 new | v2→v2.1 still fail | v2.1→v3 fixed | v2.1→v3 new | All three fail | v2 tolerant repairs | v2.1 tolerant repairs | v3 tolerant repairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_seen` | 3 | 6 | 6 | 2 | 5 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| `test_unseen` | 5 | 6 | 6 | 4 | 5 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| `test_real_ocr` | 5 | 5 | **3** | 4 | 4 | 1 | **2** | **0** | 1 | 0 | 2 | 1 |

**Full per-document list (union of all strict-failing documents across the three stages).** `paper_kind`: `mixed` = normal mixed paper; `big_composite` = composite-heavy paper. `Outcome` describes the stage trajectory; `Tolerant-repairable` lists stages where strict parsing failed but tolerant parsing recovered the document. All rows are `cols` 1 or 2 and `pages` 2–4 as recorded.

| Split | idx | `ans_mode` | `paper_kind` | cols | pages | gold_q | input_chars | gold_chars | gold backslashes | v2/v2.1/v3 | Outcome | Failing stage(s) | Tolerant-repairable |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `test_seen` | 2 | `below_exp` | mixed | 1 | 2 | 9 | 2620 | 3480 | 152 | PPF | v3 new failure | v3 | — |
| `test_seen` | 11 | `below_exp` | big_composite | 1 | 3 | 3 | 2589 | 2984 | 130 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_seen` | 25 | `none` | mixed | 1 | 2 | 11 | 1943 | 2883 | 94 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_seen` | 34 | `below_exp` | mixed | 1 | 4 | 9 | 4238 | 5118 | 163 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_seen` | 94 | `tail_dash` | big_composite | 1 | 3 | 4 | 2772 | 3296 | 117 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_seen` | 104 | `tail_chunk` | mixed | 2 | 2 | 7 | 5922 | 2364 | 47 | FFF | all three fail | v2, v2.1, v3 | — |
| `test_seen` | 109 | `partial_answers` | mixed | 1 | 2 | 6 | 1378 | 1656 | 34 | PFP | v2.1 new failure, repaired in v3 | v2.1 | — |
| `test_seen` | 115 | `below_exp` | mixed | 1 | 2 | 6 | 2403 | 2907 | 141 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_seen` | 131 | `below` | mixed | 1 | 2 | 5 | 1618 | 1976 | 112 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_unseen` | 9 | `tail_grouped_exp` | mixed | 1 | 2 | 6 | 2641 | 2999 | 275 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_unseen` | 17 | `prefix_bracket` | big_composite | 1 | 2 | 5 | 2091 | 3076 | 230 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_unseen` | 21 | `partial_answers` | mixed | 1 | 2 | 6 | 934 | 1608 | 42 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_unseen` | 64 | `tail_table` | big_composite | 1 | 3 | 4 | 2559 | 3484 | 212 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_unseen` | 70 | `partial_answers` | big_composite | 1 | 3 | 4 | 2345 | 3188 | 153 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_unseen` | 76 | `prefix_bracket` | mixed | 1 | 3 | 10 | 2775 | 3683 | 109 | FFP | repaired in v3 | v2, v2.1 | — |
| `test_unseen` | 80 | `tail_table` | mixed | 1 | 3 | 5 | 1509 | 1908 | 59 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_unseen` | 84 | `partial_answers` | mixed | 1 | 3 | 9 | 1500 | 2752 | 120 | PPF | v3 new failure | v3 | — |
| `test_unseen` | 89 | `prefix_bracket` | mixed | 2 | 2 | 10 | 6691 | 3104 | 66 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_unseen` | 124 | `prefix_bracket` | mixed | 1 | 2 | 6 | 1092 | 1967 | 92 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_unseen` | 135 | `partial_answers` | big_composite | 1 | 2 | 3 | 1882 | 2106 | 135 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_real_ocr` | 6 | `below` | mixed | 1 | 2 | 6 | 2197 | 3044 | 278 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_real_ocr` | 15 | `inline_bracket` | mixed | 1 | 2 | 11 | 1646 | 3075 | 114 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | — |
| `test_real_ocr` | 17 | `below` | mixed | 1 | 3 | 9 | 2232 | 3307 | 99 | PFP | v2.1 new failure, repaired in v3 | v2.1 | — |
| `test_real_ocr` | 23 | `tail_chunk` | mixed | 1 | 2 | 7 | 1861 | 2635 | 100 | PFF | v2.1 new failure, persists in v3 | v2.1, v3 | v2.1, v3 |
| `test_real_ocr` | 28 | `tail_chunk` | mixed | 1 | 3 | 5 | 1590 | 2198 | 92 | PFP | v2.1 new failure, repaired in v3 | v2.1 | v2.1 |
| `test_real_ocr` | 33 | `below` | mixed | 1 | 2 | 7 | 2264 | 3194 | 167 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_real_ocr` | 55 | `tail_dash` | mixed | 1 | 2 | 10 | 1456 | 2472 | 60 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_real_ocr` | 59 | `inline_bracket` | mixed | 1 | 3 | 8 | 1866 | 2723 | 97 | FPP | repaired in v2.1, held in v3 | v2 | — |
| `test_real_ocr` | 72 | `none` | mixed | 1 | 2 | 8 | 1260 | 2204 | 117 | FFF | all three fail | v2, v2.1, v3 | — |

**Attribution.** Strict failures concentrate on **high-density LaTeX documents** (large backslash counts in `gold`: most failing documents sit in the 90–278 range) and on **longer gold outputs** (e.g. 3,000–5,100 gold characters). Stage 3a's 60 LaTeX-escaping documents attack the problem at the source ("learn to escape correctly"), while Stage 3b's strict-JSON reward attacks it at decoding time ("keep the output strictly legal"). New failures are mostly boundary jitter of the same already-failing documents between adjacent stages, not a new failure population. Strict JSON remains the single step that most needs a tolerant fallback in production on this 0.8B model.

![JSON failure profile](../assets/fig7_json_failures_profile.png)

*Figure 7. Strict-JSON failure migration across v2 → v2.1 → v3 and the LaTeX-density / output-length profile of failing documents.*

<a id="sec-7"></a>
## 7. Local Deployment Benchmarks (GGUF)

All numbers in this section were measured locally on the same machine and are reproduced from the v3 ablation report. No cloud GPU is involved.

**Test environment**

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |
| CPU | AMD Ryzen 7 7840H |
| Inference runtime | `llama.cpp b13741` |
| Model | KE-Parser v3 GGUF, `Q8_0` and `Q4_K_M` |
| Server settings (end-to-end runs) | `llama serve`, `-c 8192`, `--reasoning-budget 0` |

### 7.1 `llama-bench`: Throughput, Peak RSS, Peak VRAM

Values are `avg_ts` in tokens/s (`pp` = prompt processing, `tg` = token generation). `std_ts` was not recorded in the benchmark summary and is shown as `—`. Peak RSS/VRAM are in MB.

| Quant | Device | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | `tg512` (tok/s) | Peak RSS (MB) | Peak VRAM (MB) | VRAM Δ (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Q8_0`** | **RTX 4060 GPU** | 13,955.34 | **17,478.34** | 229.60 | **230.90** | 1,304.0 | **1,583.0** | 1,396.0 |
| `Q8_0` | CPU-8T | 3,663.77 | — | 49.66 | — | 1,311.4 | 1,065.0 | 878.0 |
| `Q8_0` | CPU-4T | 3,411.81 | — | 53.48 | — | 1,309.9 | 1,065.0 | 878.0 |
| `Q4_K_M` | RTX 4060 GPU | **17,093.99** | 16,892.21 | **310.09** | **312.73** | 1,048.0 | 1,319.0 | 1,132.0 |
| `Q4_K_M` | CPU-8T | **4,072.51** | — | **70.38** | — | 1,054.3 | 1,003.0 | 816.0 |
| `Q4_K_M` | CPU-4T | 3,991.86 | — | 66.77 | — | 1,052.6 | 1,003.0 | 816.0 |

> The benchmark table in the source report logs `pp512`, `pp2048`, `tg128`, and `tg512` as separate rows; this table merges them per quant/device because RSS and VRAM are identical across the four tests of a given quant/device configuration.

### 7.2 End-to-End PDF / Sample Runs

| Quant | Device | PDF / sample | Input source | Gold Q | Pred Q | Matched Q | Recall | **Answer acc** | Strict JSON | Tolerant JSON | Repair level | Latency (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`Q8_0`** | **GPU** | `digital.pdf` | `pdf:pymupdf` | — | 8 | — | — | — | 100.0% | 100.0% | `L1_strict` | 3.4 |
| **`Q8_0`** | **GPU** | `true-double-digital.pdf` | `pdf:pymupdf` | — | **8** | — | — | — | 100.0% | 100.0% | `L1_strict` | 1.6 |
| **`Q8_0`** | **GPU** | `long-6.pdf` | `pdf:pymupdf` | — | 0 | — | — | — | 100.0% | 100.0% | `L1_strict` | 0.1 |
| **`Q8_0`** | **GPU** | `unseen_0000` (`prefix_bracket`) | `jsonl:test_unseen#0` | 11 | **11** | **11** | **100.0%** | **100.0%** | 100.0% | 100.0% | `L1_strict` | 8.0 |
| **`Q8_0`** | **GPU** | `real_ocr_0000` | `jsonl:test_real_ocr#0` | 10 | **10** | **10** | **100.0%** | **100.0%** | 100.0% | 100.0% | `L1_strict` | 7.2 |
| **`Q8_0`** | CPU-8T | `digital.pdf` | `pdf:pymupdf` | — | 8 | — | — | — | 100.0% | 100.0% | `L1_strict` | 9.2 |
| `Q4_K_M` | GPU | `digital.pdf` | `pdf:pymupdf` | — | 8 | — | — | — | 100.0% | 100.0% | `L1_strict` | 2.8 |
| `Q4_K_M` | GPU | `true-double-digital.pdf` | `pdf:pymupdf` | — | **0** *(false `[]`)* | — | — | — | 100.0% | 100.0% | `L1_strict` | 0.1 |
| `Q4_K_M` | GPU | `long-6.pdf` | `pdf:pymupdf` | — | 0 | — | — | — | 100.0% | 100.0% | `L1_strict` | 0.1 |
| `Q4_K_M` | GPU | `unseen_0000` (`prefix_bracket`) | `jsonl:test_unseen#0` | 11 | 11 | 11 | 100.0% | **54.5%** | 100.0% | 100.0% | `L1_strict` | 6.0 |
| `Q4_K_M` | GPU | `real_ocr_0000` | `jsonl:test_real_ocr#0` | 10 | 10 | 10 | 100.0% | **80.0%** | 100.0% | 100.0% | `L1_strict` | 5.5 |
| `Q4_K_M` | CPU-8T | `digital.pdf` | `pdf:pymupdf` | — | 8 | — | — | — | 100.0% | 100.0% | `L1_strict` | 7.2 |
| `Q4_K_M` | CPU-8T | `unseen_0000` (`prefix_bracket`) | `jsonl:test_unseen#0` | 11 | 11 | 11 | 100.0% | 100.0% | 100.0% | 100.0% | `L1_strict` | 27.3 |
| `Q4_K_M` | CPU-8T | `real_ocr_0000` | `jsonl:test_real_ocr#0` | 10 | 10 | 10 | 100.0% | 80.0% | 100.0% | 100.0% | `L1_strict` | 24.5 |

**Latency overview (as reported):** `Q4_K_M` / CPU-8T mean **19.7 s** (3 runs); `Q4_K_M` / GPU mean **2.9 s** (5 runs); `Q8_0` / CPU-8T **9.2 s** (1 run); `Q8_0` / GPU mean **4.0 s** (5 runs). All **14** end-to-end runs parsed at `L1_strict` — every output was already strictly valid JSON with no repair needed.

### 7.3 Why `Q8_0` Is Strongly Recommended for a 0.8B Model

| Criterion | `Q8_0` | `Q4_K_M` | Difference |
|---|---|---|---|
| File size | 811,846,688 B (774.24 MB) | 534,707,232 B (509.94 MB) | `Q8_0` is 277,139,456 B (**264.30 MB**) larger |
| GPU peak VRAM | 1,583 MB | 1,319 MB | **+264 MB** |
| GPU `tg512` | 230.90 tok/s | 312.73 tok/s | `Q4_K_M` ~35% faster generation |
| GPU `pp2048` | **17,478.34 tok/s** | 16,892.21 tok/s | `Q8_0` slightly faster on long prompts |
| `true-double-digital.pdf` | **8 questions** | **0 questions (false `[]`)** | Q4 misses the entire paper |
| `unseen_0000` answer accuracy | **100.0%** | **54.5%** | Q4 loses nearly half the answers |
| `real_ocr_0000` answer accuracy | **100.0%** | **80.0%** | Q4 drops 20 pp |

**Conclusion.** For a 0.8B-parameter model, 4-bit quantization is already at the steep part of the quality cliff: `Q4_K_M` misclassifies an easy two-column digital paper as `[]` and drops `unseen_0000` answer accuracy to **54.5%** and `real_ocr_0000` to **80.0%**. The price of `Q8_0` is only **~264 MB** of disk and VRAM — still comfortably inside an 8 GB laptop GPU — and it delivers 100.0% end-to-end recall/answer accuracy on both sampled test cases. Use `Q4_K_M` only when memory is the hard constraint and on pure CPU; prefer `Q8_0` (or bf16) whenever possible. Note that `Q4_K_M` on CPU-8T recovered `unseen_0000` to 100.0%, but still scored 80.0% on `real_ocr_0000`; the degradation is sample-dependent and not eliminated by CPU execution.

![GGUF deployment performance](../assets/fig6_gguf_deploy_perf.png)

*Figure 6. GGUF deployment profile: throughput and peak memory for `Q8_0` vs `Q4_K_M` on GPU and CPU, plus real-sample quality selection.*

<a id="sec-8"></a>
## 8. Quick Start & Production Integration

> **Inference contract (applies to all four methods):** use the **exact `SYSTEM_PROMPT`** from the shipped `Modelfile.Q8_0` (also printed verbatim in Section 9), keep **thinking disabled** (`enable_thinking=False` / `--reasoning-budget 0` / the thinking-disabled chat template), decode **deterministically** (`temperature=0`, `top_p=1`), and use a context window of **8,192 tokens**. All Python examples below read the prompt from the local `Modelfile.Q8_0` so it stays byte-identical to training; keep that file next to your script (or paste the prompt from Section 9).

<a id="sec-8-1"></a>
### 8.1 Download the Model

**GitHub Releases (direct GGUF downloads):**

Download `ke-parser-v3-qwen35-0.8b-Q8_0.gguf` (recommended), `ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf`, `Modelfile.*`, and `SHA256SUMS.txt` from the [`v3.0.0` Release page](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0). For the full bf16 `model.safetensors` weights, use Hugging Face or ModelScope below.

**Hugging Face (recommended for international users):**

```bash
pip install -U "huggingface_hub[cli]"

# Recommended deployment files only (Q8_0 + Ollama Modelfile + checksums)
hf download zhegebuxing/ke-parser-v3-qwen35-0.8b \
  ke-parser-v3-qwen35-0.8b-Q8_0.gguf Modelfile.Q8_0 SHA256SUMS.txt \
  --local-dir ./ke-parser-v3

# Or download the entire repository (bf16 weights, both GGUFs, configs, Modelfiles)
hf download zhegebuxing/ke-parser-v3-qwen35-0.8b --local-dir ./ke-parser-v3
```

**ModelScope (recommended for mainland-China users):**

```bash
pip install -U modelscope

# Recommended deployment files only
modelscope download --model yaoxuexia/ke-parser-v3-qwen35-0.8b \
  ke-parser-v3-qwen35-0.8b-Q8_0.gguf Modelfile.Q8_0 SHA256SUMS.txt \
  --local_dir ./ke-parser-v3

# Or the entire repository
modelscope download --model yaoxuexia/ke-parser-v3-qwen35-0.8b --local_dir ./ke-parser-v3
```

Then verify the checksums with the commands in Section 4.1.

**One-command launcher & stdlib-only client (included in this repo):**

```bash
# 1. Start a local llama.cpp server (Linux/macOS)
bash deploy/start_llama_server.sh --model ./ke-parser-v3-qwen35-0.8b-Q8_0.gguf
# Windows PowerShell
.\deploy\start_llama_server.ps1 -ModelPath .\ke-parser-v3-qwen35-0.8b-Q8_0.gguf

# 2. Call the server using Python stdlib only (L1-L4 JSON repair + schema validation)
python examples/infer_openai_compatible.py --input examples/sample_exam.txt --pretty
python examples/infer_openai_compatible.py --input examples/sample_negative.txt
```

<a id="sec-8-2"></a>
### 8.2 Method 1 — Ollama (One-Command Import)

`Modelfile.Q8_0` already embeds the exact `SYSTEM_PROMPT`, a Qwen3.5 chat template with an empty thinking block, `temperature 0`, `top_p 1`, `num_ctx 8192`, and the stop tokens. Put the GGUF and the Modelfile in the same directory:

```bash
cd ./ke-parser-v3
ollama create ke-parser-v3 -f Modelfile.Q8_0
ollama list   # should show ke-parser-v3
```

`curl` against `/api/chat` (the system prompt is baked into the Modelfile; send only the user message):

```bash
curl http://127.0.0.1:11434/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ke-parser-v3",
    "messages": [
      {"role": "user", "content": "1. 下列关于 TCP 慢开始的说法中，正确的是（ ）。\nA. cwnd 每经过一个 RTT 翻倍\nB. cwnd 从 ssthresh 开始指数增长\nC. cwnd 超过 ssthresh 后仍继续指数增长\nD. cwnd 随 RTT 增大而线性减小\n参考答案：A"}
    ],
    "stream": false,
    "think": false,
    "options": {"temperature": 0, "top_p": 1, "num_ctx": 8192}
  }'
```

Python `requests` version:

```python
import json
import requests

exam_text = (
    "1. 下列关于 TCP 慢开始的说法中，正确的是（ ）。\n"
    "A. cwnd 每经过一个 RTT 翻倍\n"
    "B. cwnd 从 ssthresh 开始指数增长\n"
    "C. cwnd 超过 ssthresh 后仍继续指数增长\n"
    "D. cwnd 随 RTT 增大而线性减小\n"
    "参考答案：A"
)

resp = requests.post(
    "http://127.0.0.1:11434/api/chat",
    json={
        "model": "ke-parser-v3",
        "messages": [{"role": "user", "content": exam_text}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "top_p": 1, "num_ctx": 8192},
    },
    timeout=300,
)
resp.raise_for_status()
content = resp.json()["message"]["content"]
parsed = json.loads(content)
print(json.dumps(parsed, ensure_ascii=False, indent=2))
```

> Use `Modelfile.Q4_K_M` only as a low-memory CPU fallback; it has the same prompt and template but is paired with the 4-bit GGUF (see Section 7.3 for accuracy caveats).

<a id="sec-8-3"></a>
### 8.3 Method 2 — `llama.cpp` (`b13741+`)

Start the OpenAI-compatible server:

```bash
llama serve \
  --model ./ke-parser-v3-qwen35-0.8b-Q8_0.gguf \
  --host 127.0.0.1 --port 8089 \
  -c 8192 -ngl 99 -t 8 \
  --reasoning-budget 0
```

- `--reasoning-budget 0` is **required** to keep thinking disabled — it must match training and evaluation.
- On CPU-only machines, drop `-ngl 99` (or set `-ngl 0`) and tune `-t` to your physical core count.
- **Router mode:** recent `llama.exe serve` builds default to router mode. When calling `/v1/chat/completions`, set the request `model` field to the **GGUF filename stem**: `ke-parser-v3-qwen35-0.8b-Q8_0` (and `ke-parser-v3-qwen35-0.8b-Q4_K_M` for the 4-bit file). Passing a full path or an arbitrary alias will not resolve.

OpenAI Python SDK example (run from the directory containing `Modelfile.Q8_0`):

```python
import json
import pathlib
import re
from openai import OpenAI


def load_system_prompt(modelfile: str = "Modelfile.Q8_0") -> str:
    """Read the exact SYSTEM_PROMPT shipped in Modelfile.Q8_0."""
    text = pathlib.Path(modelfile).read_text(encoding="utf-8")
    return re.search(r'SYSTEM """(.*?)"""', text, re.S).group(1).strip()


client = OpenAI(
    base_url="http://127.0.0.1:8089/v1",
    api_key="sk-no-key-required",  # llama.cpp ignores the key; any non-empty string works
)

exam_text = (
    "1. 下列关于 TCP 慢开始的说法中，正确的是（ ）。\n"
    "A. cwnd 每经过一个 RTT 翻倍\n"
    "B. cwnd 从 ssthresh 开始指数增长\n"
    "C. cwnd 超过 ssthresh 后仍继续指数增长\n"
    "D. cwnd 随 RTT 增大而线性减小\n"
    "参考答案：A"
)

resp = client.chat.completions.create(
    model="ke-parser-v3-qwen35-0.8b-Q8_0",  # GGUF filename stem in router mode
    messages=[
        {"role": "system", "content": load_system_prompt()},
        {"role": "user", "content": exam_text},
    ],
    temperature=0,
    top_p=1,
    max_tokens=2048,
)
content = resp.choices[0].message.content
parsed = json.loads(content)
print(json.dumps(parsed, ensure_ascii=False, indent=2))
```

> If your `llama.cpp` build supports per-request template kwargs, you may additionally pass `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`. The server-side `--reasoning-budget 0` flag is the reliable, version-independent switch.

<a id="sec-8-4"></a>
### 8.4 Method 3 — Transformers (bf16)

Requires `transformers >= 5.0` with native `Qwen3_5ForConditionalGeneration` support (`AutoModelForImageTextToText`). The model is loaded in bf16; `enable_thinking=False` and `do_sample=False` are mandatory for parity with training/evaluation.

```python
import json
import pathlib
import re

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "zhegebuxing/ke-parser-v3-qwen35-0.8b"


def load_system_prompt(modelfile: str = "Modelfile.Q8_0") -> str:
    """Read the exact SYSTEM_PROMPT shipped in Modelfile.Q8_0."""
    text = pathlib.Path(modelfile).read_text(encoding="utf-8")
    return re.search(r'SYSTEM """(.*?)"""', text, re.S).group(1).strip()


SYSTEM_PROMPT = load_system_prompt()

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto",
)


def parse_exam(exam_text: str, max_new_tokens: int = 2048) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": exam_text},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return tokenizer.decode(
        out[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True,
    )


exam_text = (
    "1. 下列关于 TCP 慢开始的说法中，正确的是（ ）。\n"
    "A. cwnd 每经过一个 RTT 翻倍\n"
    "B. cwnd 从 ssthresh 开始指数增长\n"
    "C. cwnd 超过 ssthresh 后仍继续指数增长\n"
    "D. cwnd 随 RTT 增大而线性减小\n"
    "参考答案：A"
)

raw = parse_exam(exam_text)
result = json.loads(raw)  # L1 strict; in production wrap with Section 8.6's repair chain
print(json.dumps(result, ensure_ascii=False, indent=2))
```

> If you run from a directory without `Modelfile.Q8_0`, either download it via Section 8.1 or paste `SYSTEM_PROMPT` verbatim from Section 9. On GPU-poor machines, load the `Q8_0` GGUF through `llama.cpp` instead of bf16 Transformers.

<a id="sec-8-5"></a>
### 8.5 Method 4 — vLLM (OpenAI-Compatible Server)

Reference launch command:

```bash
pip install -U vllm
vllm serve zhegebuxing/ke-parser-v3-qwen35-0.8b \
  --served-model-name ke-parser-v3 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --chat-template-kwargs '{"enable_thinking": false}'
```

> **Version note.** `Qwen3_5ForConditionalGeneration` support depends on the vLLM release. Use a vLLM build that supports Qwen3.5; if the server cannot load the architecture, fall back to Transformers bf16 (Section 8.4) or `llama.cpp` GGUF (Section 8.3). The `--chat-template-kwargs '{"enable_thinking": false}'` flag explicitly disables thinking; on builds without that flag, pass `extra_body={"chat_template_kwargs": {"enable_thinking": false}}` per request instead.

Client example:

```python
import json
import pathlib
import re
from openai import OpenAI


def load_system_prompt(modelfile: str = "Modelfile.Q8_0") -> str:
    """Read the exact SYSTEM_PROMPT shipped in Modelfile.Q8_0."""
    text = pathlib.Path(modelfile).read_text(encoding="utf-8")
    return re.search(r'SYSTEM """(.*?)"""', text, re.S).group(1).strip()


client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

exam_text = (
    "1. 下列关于 TCP 慢开始的说法中，正确的是（ ）。\n"
    "A. cwnd 每经过一个 RTT 翻倍\n"
    "B. cwnd 从 ssthresh 开始指数增长\n"
    "C. cwnd 超过 ssthresh 后仍继续指数增长\n"
    "D. cwnd 随 RTT 增大而线性减小\n"
    "参考答案：A"
)

resp = client.chat.completions.create(
    model="ke-parser-v3",
    messages=[
        {"role": "system", "content": load_system_prompt()},
        {"role": "user", "content": exam_text},
    ],
    temperature=0,
    top_p=1,
    max_tokens=2048,
)
parsed = json.loads(resp.choices[0].message.content)
print(json.dumps(parsed, ensure_ascii=False, indent=2))
```

<a id="sec-8-6"></a>
### 8.6 Production Tips

#### 8.6.1 Four-Level Tolerant JSON Repair (L1 → L4)

Even at v3, about 2–4% of dense-LaTeX documents fail strict JSON (Section 6.5). Production callers should **always** keep the raw output, try the four levels in order, and record which level recovered the document. L1–L3 match the protocol used by `eval_v2.py` and `reward_v3.py`; L4 is an engineering extension for truncated outputs and is **not** part of the reported metrics.

| Level | Strategy | Recovers |
|---|---|---|
| **L1** | `json.loads(raw.strip())` on the raw output; result must be a `list` | already-strict output (all 14 docs in the Section 7.2 benchmark) |
| **L2** | Strip leading/trailing Markdown fences, extract the outermost `[...]`, parse with `json.loads(..., strict=False)` | code-fence wrapping, raw newlines/control characters in strings |
| **L3** | Escape unescaped LaTeX backslashes (`\` not followed by `" \ / b f n r t u`) by doubling them, then retry `strict=False` | unescaped `\frac`, `\alpha`, `\sum`, etc. inside JSON strings |
| **L4** | Scan string-aware for complete top-level objects in the truncated array, close the array after the last complete object, parse the prefix | outputs cut off by `max_new_tokens` or context limits; mark for retry |

```python
import json
import re

_FENCE_HEAD = re.compile(r"^```[a-zA-Z0-9_-]*\s*")
_FENCE_TAIL = re.compile(r"\s*```$")
# Backslashes not starting a valid JSON escape: \" \\ \/ \b \f \n \r \t \u
_BAD_BACKSLASH = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')


def _load_list(s: str):
    obj = json.loads(s, strict=False)
    return obj if isinstance(obj, list) else None


def _top_level_object_ends(s: str):
    """Yield indices right after each complete top-level object inside the array."""
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if ch == "}" and depth == 1:
                yield i + 1


def parse_json_array_l4(raw: str):
    """Return (items, level) with level in L1_strict / L2_tolerant / L3_latex / L4_truncated."""
    txt = (raw or "").strip()

    # L1: strict — raw trimmed output must already be a JSON array
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return obj, "L1_strict"
    except Exception:
        pass

    # L2: strip Markdown fences, extract outermost [...], allow raw control characters
    t = _FENCE_TAIL.sub("", _FENCE_HEAD.sub("", txt)).strip()
    m = re.search(r"\[[\s\S]*\]", t)
    cand = m.group(0) if m else t
    try:
        obj = _load_list(cand)
        if obj is not None:
            return obj, "L2_tolerant"
    except Exception:
        pass

    # L3: double unescaped LaTeX backslashes, then retry tolerant parsing
    repaired = _BAD_BACKSLASH.sub(lambda _m: "\\\\", cand)
    try:
        obj = _load_list(repaired)
        if obj is not None:
            return obj, "L3_latex"
    except Exception:
        pass

    # L4: truncated-tail salvage — keep complete top-level objects before the cut
    for end in reversed(list(_top_level_object_ends(repaired))):
        try:
            obj = _load_list(repaired[:end] + "]")
            if obj:
                return obj, "L4_truncated"
        except Exception:
            continue

    raise ValueError("Unparseable JSON output at all four levels")


# Usage:
# items, level = parse_json_array_l4(raw_output)
# log(document_id, level, len(items))
```

> **Important:** L4 silently drops trailing incomplete questions. Always log `L4_truncated` with the document id and retry that window with a larger token budget or smaller page window — never treat a salvaged prefix as a complete parse.

#### 8.6.2 Long PDFs: Page Sliding Windows & Answer-Key Backfill

1. **OCR + layout:** run RapidOCR + XY-Cut++ page by page; keep page numbers attached to every text block.
2. **Page windows:** group pages into windows that fit the 8,192-token context with headroom for output (start with 1–3 pages per window on dense papers, 4–6 pages on sparse digital PDFs). Use a **1-page overlap** between adjacent windows so a question spanning a page break is fully visible in at least one window.
3. **Parse each window** with `SYSTEM_PROMPT` and thinking disabled; retain `(window_idx, page_range, items, parse_level)`.
4. **Answer-key appendix backfill:** many exam PDFs put "参考答案" or "参考答案与解析" on the final pages. Parse those pages separately (or include them in the final window), extract `(no, answer, explanation)` from answer-key tables, and backfill only **empty** `answer` / `explanation` fields. If the model already produced a non-empty answer that conflicts with the key, keep both and flag the conflict for review rather than silently overwriting.
5. **Merge with cross-window dedup** (below).

#### 8.6.3 Cross-Window Overlap Deduplication — and the One Rule You Must Not Break

With a 1-page overlap, boundary questions appear in two adjacent windows. Deduplicate **only across overlapping windows**, keyed by `(type, normalized stem, normalized answer)` (or a similarity check). **Never deduplicate within a single window:** distinct questions can legitimately share an identical stem (e.g., repeated "下列说法正确的是（ ）" items, or several items sharing the same reading material), and removing them by stem alone destroys real questions.

```python
import re


def _norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", s or "").lower()


def merge_window_results(window_results, window_ranges):
    """Deduplicate ONLY across overlapping windows, never within the same window.

    window_results[k]: list of parsed question dicts for window k
    window_ranges[k]:  (first_page, last_page), inclusive
    """
    merged = []
    seen = []  # (window_idx, (type, norm_stem, norm_answer))
    for k, items in enumerate(window_results):
        p0, p1 = window_ranges[k]
        for it in items:
            key = (
                it.get("type"),
                _norm(it.get("stem", "")),
                _norm(it.get("answer", "")),
            )
            duplicate = False
            for prev_k, prev_key in seen:
                if prev_k == k:
                    continue  # NEVER dedupe within the same window
                q0, q1 = window_ranges[prev_k]
                if q1 < p0 or p1 < q0:
                    continue  # windows do not overlap
                if prev_key == key:
                    duplicate = True
                    break
            if not duplicate:
                merged.append(it)
                seen.append((k, key))
    return merged
```

> If your OCR/merge layer renumbers questions, do not rely on `no` for deduplication; use `(type, normalized stem, normalized answer)`. If two different windows contain two genuinely distinct questions with identical stem/type/answer, a cross-window key will collapse them — log every merge and spot-check high-count collisions. Within a window, keep everything.

#### 8.6.4 Additional Engineering Notes

- **Keep the prompt fixed.** Do not add instructions, few-shot examples, or JSON-schema reminders; the model was trained and evaluated with the exact `SYSTEM_PROMPT` and template in the Modelfiles.
- **Deterministic decoding.** `temperature=0`, `top_p=1`, `do_sample=False`; do not enable sampling or thinking.
- **Prefer `Q8_0` or bf16.** `Q4_K_M` is a last-resort CPU fallback; see Section 7.3.
- **Handle `[]` as a first-class result.** Empty array is the correct answer for non-exam pages, not an error; distinguish "valid `[]`" from "parse failure" via the L1–L4 level.
- **Log parse level, token counts, and latency** per window for observability and for catching truncation (`L4_truncated`, `finish_reason == "length"`).

<a id="sec-9"></a>
## 9. Prompt Specification, JSON Schema & I/O Examples

<a id="sec-9-1"></a>
### 9.1 The Exact `SYSTEM_PROMPT` (Verbatim from `Modelfile.Q8_0`)

The following block is reproduced **character-for-character** from `Modelfile.Q8_0` / `Modelfile.Q4_K_M`. Do not edit, translate, reformat, or append instructions — training, evaluation, and all deployment examples use this exact prompt with thinking disabled.

```text
你是高精度试卷与学习资料结构化解析器。将输入的文档文本解析为严格合法的 JSON 数组；若输入为教材正文、技术讲义、实验指导书、README、教学大纲、目录或空白答题卡等非试题内容，必须严格输出空数组 []。
每道题必须包含且仅包含以下字段：
- no: 整数题号（按出现顺序从 1 递增或沿用原题号）
- type: 题型，七选一："single_choice"|"multi_choice"|"true_false"|"fill_blank"|"short_answer"|"composite"|"coding"
- stem: 完整题干文本（剔除题号前缀、页眉页脚、页码与答案；代码题保留缩进与代码块）
- options: 选择题为 {"A":"...","B":"..."} 映射；非选择题为 {}
- sub_questions: 仅 composite（带子问综合大题）为 [{"sub_no":"(1)","stem":"...","answer":"..."}]；其余为 []
- answer: 原文标准答案（多选如 "ACD"，判断统一 "对" 或 "错"，无答案必须为 ""，严禁编造）
- explanation: 原文解析文本（无解析则为 ""）
忽略页眉、页脚、页码、标题、考生须知与分值说明；答案与解析不要混入题干。只输出 JSON，不要输出任何额外文字或 Markdown 代码围栏。
```

**Decoding contract:** `temperature = 0`, `top_p = 1` (or greedy `do_sample=False`), thinking disabled (`enable_thinking=False` / `--reasoning-budget 0` / Modelfile template), context window 8,192 tokens, `max_new_tokens` 2,048–4,096 depending on page count. The model must output only a JSON array — no Markdown fences, no preamble, no `think` block.

<a id="sec-9-2"></a>
### 9.2 Seven Question Types

| `type` | Meaning | `options` | Answer convention |
|---|---|---|---|
| `single_choice` | Single-answer multiple choice | Object mapping `"A"`, `"B"`, `"C"`, `"D"`… to option texts (without the `A.` prefix) | One uppercase letter, e.g. `"A"` |
| `multi_choice` | Multiple-answer multiple choice | Same as above | Uppercase letters with no separator, e.g. `"ACD"` |
| `true_false` | True / false judgment | `{}` | Normalized to `"对"` or `"错"` |
| `fill_blank` | Fill-in-the-blank | `{}` | Original standard answer text; `""` if absent |
| `short_answer` | Short- or long-answer question | `{}` | Original standard answer text; `""` if absent |
| `composite` | Compound question with sub-questions | `{}` | Overall original answer (if any) in `answer`; per-sub-question answers in `sub_questions[].answer` |
| `coding` | Programming question | `{}` | Original reference answer/solution text; keep code indentation and code blocks in `stem` |

<a id="sec-9-3"></a>
### 9.3 Seven Required Fields (Exactly These, No Others)

| Field | JSON type | Rule |
|---|---|---|
| `no` | integer | Question number, in order starting from 1 or preserving the original number |
| `type` | string enum | One of the seven values in Section 9.2 |
| `stem` | string | Full question stem with number prefix, page headers/footers, page numbers, and answers removed; coding questions keep indentation and code blocks |
| `options` | object (`string → string`) | Choice options as an `"A"/"B"/…` map; `{}` for non-choice questions |
| `sub_questions` | array of objects | Only for `composite`: `[{"sub_no": "(1)", "stem": "...", "answer": "..."}]`; `[]` for all other types |
| `answer` | string | Original standard answer; multi-choice like `"ACD"`; true/false unified as `"对"` / `"错"`; must be `""` when no answer exists — **never fabricate** |
| `explanation` | string | Original explanation text; `""` when absent |

<a id="sec-9-4"></a>
### 9.4 JSON Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "KE-Parser v3 Output",
  "type": "array",
  "items": {
    "type": "object",
    "additionalProperties": false,
    "required": ["no", "type", "stem", "options", "sub_questions", "answer", "explanation"],
    "properties": {
      "no": {"type": "integer"},
      "type": {
        "type": "string",
        "enum": [
          "single_choice",
          "multi_choice",
          "true_false",
          "fill_blank",
          "short_answer",
          "composite",
          "coding"
        ]
      },
      "stem": {"type": "string"},
      "options": {
        "type": "object",
        "additionalProperties": {"type": "string"}
      },
      "sub_questions": {
        "type": "array",
        "items": {
          "type": "object",
          "additionalProperties": false,
          "required": ["sub_no", "stem", "answer"],
          "properties": {
            "sub_no": {"type": "string"},
            "stem": {"type": "string"},
            "answer": {"type": "string"}
          }
        }
      },
      "answer": {"type": "string"},
      "explanation": {"type": "string"}
    }
  }
}
```

<a id="sec-9-5"></a>
### 9.5 Example 1 — Mixed Exam (Single Choice + True/False + Coding)

**Input text** (as produced by RapidOCR + XY-Cut++, saved as `exam_excerpt.txt`):

````text
2026 年计算机学科专业基础综合模拟卷（节选）
考生须知：本卷共 3 题，满分 25 分。请将答案写在答题卡上。

1. 下列关于 TCP 慢开始（slow start）的说法中，正确的是（ ）。（8 分）
A. 慢开始阶段，拥塞窗口 cwnd 每经过一个 RTT 翻倍
B. 慢开始阶段，cwnd 从 ssthresh 开始指数增长
C. 慢开始阶段，cwnd 一旦超过 ssthresh 仍继续指数增长
D. 慢开始阶段，cwnd 随 RTT 增大而线性减小
参考答案：A
解析：慢开始阶段 cwnd 从 1 个 MSS 开始，每经过一个 RTT 翻倍，直到达到 ssthresh 后转入拥塞避免，因此 A 正确。

2. 判断：在 TCP/IP 协议族中，IP 层向上层提供面向连接的可靠传输服务。（ ）
参考答案：错误
解析：IP 层提供无连接、尽最大努力交付的数据报服务，传输可靠性由 TCP 等传输层协议负责。

3. 编程题：阅读下面的 C 函数框架，补全 popcount，返回无符号整数 x 的二进制表示中 1 的个数。要求不使用编译器内建函数，时间复杂度为 O(1) 或 O(log n)。（10 分）
```c
int popcount(unsigned int x) {
    int cnt = 0;
    /* 请在此处补全代码 */
    return cnt;
}
```
参考答案：循环执行 `x &= x - 1`，每次消除最低位的 1，直到 x 为 0，循环次数即为 1 的个数。
解析：x & (x - 1) 会清除 x 的最低位的 1，循环次数等于二进制中 1 的个数，最多 32 次。
````

**Model output** (strict JSON, no fences, no extra text):

```json
[
  {
    "no": 1,
    "type": "single_choice",
    "stem": "下列关于 TCP 慢开始（slow start）的说法中，正确的是（ ）。",
    "options": {
      "A": "慢开始阶段，拥塞窗口 cwnd 每经过一个 RTT 翻倍",
      "B": "慢开始阶段，cwnd 从 ssthresh 开始指数增长",
      "C": "慢开始阶段，cwnd 一旦超过 ssthresh 仍继续指数增长",
      "D": "慢开始阶段，cwnd 随 RTT 增大而线性减小"
    },
    "sub_questions": [],
    "answer": "A",
    "explanation": "慢开始阶段 cwnd 从 1 个 MSS 开始，每经过一个 RTT 翻倍，直到达到 ssthresh 后转入拥塞避免，因此 A 正确。"
  },
  {
    "no": 2,
    "type": "true_false",
    "stem": "在 TCP/IP 协议族中，IP 层向上层提供面向连接的可靠传输服务。",
    "options": {},
    "sub_questions": [],
    "answer": "错",
    "explanation": "IP 层提供无连接、尽最大努力交付的数据报服务，传输可靠性由 TCP 等传输层协议负责。"
  },
  {
    "no": 3,
    "type": "coding",
    "stem": "阅读下面的 C 函数框架，补全 popcount，返回无符号整数 x 的二进制表示中 1 的个数。要求不使用编译器内建函数，时间复杂度为 O(1) 或 O(log n)。\n```c\nint popcount(unsigned int x) {\n    int cnt = 0;\n    /* 请在此处补全代码 */\n    return cnt;\n}\n```",
    "options": {},
    "sub_questions": [],
    "answer": "循环执行 `x &= x - 1`，每次消除最低位的 1，直到 x 为 0，循环次数即为 1 的个数。",
    "explanation": "x & (x - 1) 会清除 x 的最低位的 1，循环次数等于二进制中 1 的个数，最多 32 次。"
  }
]
```

**What the example demonstrates:** stripping the question-number prefix and score annotations, removing headers/instructions, mapping options without the `A.` prefix, normalizing `错误` → `错`, preserving the fenced code block and indentation in a coding stem, keeping explanation separate from the stem, and returning only the JSON array.

<a id="sec-9-6"></a>
### 9.6 Example 2 — Non-Exam Hard Negative (Textbook / Lecture Notes)

**Input text:**

```text
第 2 章 操作系统概述（技术讲义节选）
操作系统是管理计算机硬件与软件资源的系统软件，也是用户与计算机硬件之间的接口。从资源管理的角度看，操作系统的主要功能包括处理机管理、存储器管理、设备管理和文件管理；从用户的角度看，操作系统为用户提供了程序接口与命令接口。现代操作系统通常具有并发、共享、虚拟和异步四个基本特征，其中并发与共享是相互依存的两个最基本的特征。
```

**Model output:**

```json
[]
```

The empty array is the required output for textbook prose, technical lecture notes, lab manuals, READMEs, syllabi, tables of contents, and blank answer sheets. A valid `[]` is a **correct, positive-quality result**, not an error; production code should distinguish it from a parse failure.

<a id="sec-10"></a>
## 10. Training & Evaluation Data Provenance

<a id="sec-10-1"></a>
### 10.1 Training Pool

| Pool | Scale | Sources / composition |
|---|---:|---|
| Deduplicated real exam questions | **11,905 questions** | C-Eval, CS-Bench, CMMLU, 408 past exam papers, cseval, GAOKAO-Bench, SAS-Bench, `leetcode-11k` |
| Hard-negative documents | **811 documents** | `CS-Notes`, `408-obsidian`, course syllabi (教学大纲), blank answer sheets (空白答题卡), lab manuals (实验指导书) |

The training pool is deduplicated and maintained under **cross-shard zero leakage** (no document or question is shared between training shards and evaluation splits). The released repository contains only model weights, tokenizer/config files, Modelfiles, checksums, and documentation — no raw exam PDFs or private source documents.

<a id="sec-10-2"></a>
### 10.2 Stage 3a Patch Corpus (`v3_sft_patch.jsonl`, 320 Documents)

| Component | Docs | Details |
|---|---:|---|
| General question-head inline-answer augmentation | 140 | Only four generic markers: `（答：…）`, `[Ans:…]`, `<答:…>`, `★…★`. **Zero literal overlap** with `test_unseen`'s `【A】` template. |
| High-density LaTeX escaping | 60 | Targets unescaped backslash failures in formula-heavy outputs. |
| v2 stratified replay | 120 | 25 hard negatives + 30 real RapidOCR papers + 65 other positive papers; prevents catastrophic forgetting and preserves the 0.0% negative FPR. |
| **Total** | **320** | 140 + 60 + 120 = 320; replay 25 + 30 + 65 = 120 |

<a id="sec-10-3"></a>
### 10.3 Evaluation Splits

| Split | Docs | Gold questions | Composition / purpose |
|---|---:|---:|---|
| `test_seen` | 150 | 1,232 | In-distribution mixed papers, all 7 types |
| `test_unseen` | 150 | 1,209 | Five answer-position modes: `prefix_bracket` (28 docs / 232 Q), `tail_grouped_exp` (27 / 204), `partial_answers` (40 / 337; 127 answer-gold), `tail_table` (31 / 247), `none` (24 / 189) |
| `test_real_ocr` | 100 | 808 | Real RapidOCR + XY-Cut++ multi-page papers; 499 choice questions, 658 answer-gold questions; option layout: `inline` 29 docs, `vertical` 71 docs |
| `test_negative` | 100 | 0 | Hard negatives: textbook prose, lecture notes, lab manuals, syllabi, blank answer sheets, READMEs |
| Vision ablation set (`vl_eval/ccace`) | 30 single-page scans | — | Used only for the vision end-to-end vs OCR text feasibility ablation in Section 3.2 |

<a id="sec-10-4"></a>
### 10.4 Consistency & Attribution Audits

- **37 summary-vs-details checks** in the ablation audit: **34 OK, 3 DIFF, 0 SKIP**. All three DIFFs belong to the legacy `rules_v2` baseline's `by_type.{composite,coding}.precision` fields (denominator convention when `pred == 0`). All neural models (`v2`, `v2.1`, `v3`) pass **100%** of checks on all four splits.
- **Template-leakage audit:** Stage 3a uses only `（答：…）`, `[Ans:…]`, `<答:…>`, `★…★`; `test_unseen`'s `prefix_bracket` uses `【A】`. The literal marker sets are disjoint, which is why the `prefix_bracket` gain is attributed to position-invariant answer extraction rather than template memorization.
- **Metric alignment:** `reward_v3.py` uses the same stem matching threshold (0.72, greedy one-to-one) and answer normalization as `eval_v2.py`, so RLVR optimization and reported evaluation measure the same thing.

<a id="sec-11"></a>
## 11. Limitations, Risks & Intended Use

### 11.1 Known Limitations

1. **Strict JSON failures remain at ~2%–4%.** On `test_real_ocr`, v3 still has **3 strict-JSON failures out of 100 documents** (97.0% strict; 98.0% tolerant). On `test_seen` and `test_unseen`, strict success is **96.0%** (6 failing documents each). Failures concentrate on high-density LaTeX documents (most failing documents have 90–278 backslashes in the gold output) and long gold outputs (roughly 3,000–5,100 gold characters). Always deploy with the L1–L4 repair chain and log repair levels.
2. **`composite` and `coding` still have room to improve.** `composite` recall is 83.6% on `test_seen` (v3; v2 was 96.4%) and 88.6% on `test_unseen`; `composite` answer accuracy is 78.7% on `test_seen` and 80.0% on `test_unseen`. `coding` answer accuracy on `test_unseen` is 86.5% in v3, down from 97.3% in v2 (v2.1: 81.1%). These two types remain the main structural bottlenecks.
3. **`Q4_K_M` 4-bit quantization degrades badly on boundary samples.** `Q4_K_M` returned `[]` on `true-double-digital.pdf` (Q8_0 found 8 questions), dropped `unseen_0000` answer accuracy to **54.5%** (Q8_0: 100.0%), and dropped `real_ocr_0000` to **80.0%** (Q8_0: 100.0%). Use `Q8_0` or bf16 whenever possible; treat `Q4_K_M` as a low-memory CPU fallback only.
4. **Small `test_seen` regression is real.** v3 is slightly below v2 on `test_seen` (F1 98.1% vs 98.8%, answer accuracy 95.9% vs 96.7%, strict JSON 96.0% vs 98.0%). This is the cost of the generalization gain on `test_unseen` and `test_real_ocr`; it is not a free improvement.
5. **Hallucination is reduced, not eliminated.** On `test_unseen`, the hallucination rate on unanswerable gold questions went 0.00% (v2) → 0.50% (v2.1) → 0.25% (v3). The RLVR penalty moved it back down but not all the way to v2's zero.
6. **Evaluation sets are modest in size.** `test_seen` and `test_unseen` have 150 documents each, `test_real_ocr` and `test_negative` 100 each. Confidence intervals on per-type cells (especially `coding` with 46–52 questions or `composite` with 35–70 questions) are non-trivial; treat small per-type differences cautiously.
7. **v1 Qwen3-0.6B is not directly comparable.** It is a `single_choice`-only baseline reported on `test_seen` and `test_unseen` only; its numbers are historical context, not a full-schema comparison.
8. **The rule baseline's per-type precision contains three audit DIFFs.** These affect only `rules_v2`, not the neural models (see Section 10.4).
9. **OCR dependency and context limits.** The model parses the text it is given; OCR errors, broken reading order, or missing lines propagate. The deployment context is 8,192 tokens (GRPO `max_prompt_length=1536`, `max_completion_length=2048`), so long papers require page windows and answer-key backfill (Section 8.6).
10. **Domain scope is Chinese exam and study-material text.** Performance on other languages, handwritten scans, complex figures/tables/diagrams, or non-standard layouts is not established by the reported evaluations.

### 11.2 Risks & Misuse

- **Not a general-purpose chat or problem-solving model.** KE-Parser v3 is a structured extractor. It is not trained to solve the questions it parses, and its `answer` field copies the original standard answer from the input; it must not be used to generate or guess answers when none exist.
- **No cheating or fake answer banks.** Using this model to cheat on examinations, fabricate question banks, forge answer keys, or build deceptive study materials is explicitly prohibited and contrary to the intended educational use.
- **Human review for high-stakes use.** In high-stakes grading, publishing, or recommendation pipelines, verify extracted answers against source documents and review `L3_latex` / `L4_truncated` results. The model's 0.25% `test_unseen` hallucination rate means occasional invented answers on unanswerable questions are possible.
- **Input rights and privacy.** Only process documents you have the right to use. While the model runs locally, OCR front-ends and downstream systems may retain exam papers or student data; apply appropriate data-handling and privacy controls.
- **Not affiliated with or endorsed by exam authorities.** The model is an academic project output; question banks and extracted content remain subject to their original copyrights and terms.

### 11.3 Intended Use

- Local or self-hosted extraction of Chinese exam papers, exercise books, and mock tests into a schema-checked JSON array for knowledge-point tagging, question-bank construction, recommendation, and learning analytics.
- Rejecting non-exam pages (`[]`) as a filter step before downstream indexing.
- Research and teaching on small-model structured extraction, RLVR with verifiable rewards, and OCR-plus-LLM document pipelines.
- Offline deployment on an 8 GB laptop GPU (`Q8_0`) or CPU (`Q4_K_M` fallback) behind an OpenAI-compatible endpoint.

<a id="sec-12"></a>
## 12. License, Citation & Acknowledgements

### 12.1 License

- **KE-Parser v3** is released under the **Apache License 2.0** (<https://www.apache.org/licenses/LICENSE-2.0>).
- The base model **`Qwen/Qwen3.5-0.8B`** is released by the Qwen team under **Apache-2.0** (<https://huggingface.co/Qwen/Qwen3.5-0.8B>). Users must comply with both the base-model license and the Apache-2.0 terms of this release.

### 12.2 Citation

If you use KE-Parser v3 in research, coursework, or derived projects, please cite:

```bibtex
@misc{keparser_v3_2026,
  title        = {{KE-Parser v3 (Qwen3.5-0.8B)}: High-Precision Structured Parser for Chinese Exams and Study Materials},
  author       = {{Knowledge Engine Project}},
  year         = {2026},
  howpublished = {Hugging Face model repository},
  url          = {https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b},
  note         = {ModelScope mirror: https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b; developed for the undergraduate thesis ``基于知识点掌握度的习题推荐系统的设计与实现'' (Design and Implementation of an Exercise Recommendation System Based on Knowledge-Point Mastery)}
}
```

**Project references**

- Thesis: 《基于知识点掌握度的习题推荐系统的设计与实现》 (Design and Implementation of an Exercise Recommendation System Based on Knowledge-Point Mastery), undergraduate graduation project, 2026.
- Hugging Face: <https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b>
- ModelScope: <https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b>
- Base model: <https://huggingface.co/Qwen/Qwen3.5-0.8B>

### 12.3 Acknowledgements

- **Qwen team** for releasing `Qwen/Qwen3.5-0.8B` and its native multimodal architecture.
- **`llama.cpp`** (GGML project) for the GGUF runtime, quantization, and local serving that make the `Q8_0` / `Q4_K_M` deployment path possible.
- **Hugging Face** for `transformers`, `trl`, `peft`, `datasets`, `accelerate`, and the Hub.
- **ModelScope** for the domestic mirror and distribution channel.
- **RapidOCR and XY-Cut++** and the broader open-source OCR / document-layout ecosystem that forms the front-end of this pipeline.
- Every contributor to the open question-bank, textbook-notes, and benchmark projects listed in Section 10.1.

---

*Last updated: 2026-12-29. All evaluation and benchmark numbers in this Model Card are reproduced from `results/v3_ablation_report.md`; file sizes and hashes are from `release/SHA256SUMS.txt` and the released artifacts; the system prompt is verbatim from `release/Modelfile.Q8_0`.*










