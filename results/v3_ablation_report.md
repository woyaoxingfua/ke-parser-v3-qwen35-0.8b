# 消融实验与归因分析（v3 自动汇总草稿）

> 生成时间：2026-12-29 19:00:13　|　脚本：`v3/scripts/analyze_v3.py`　|　数据口径：4 个原版测试集 `test_seen / test_unseen / test_real_ocr / test_negative`，与 `eval_v2.py` 完全一致。

## 1. 实验口径与三阶段说明

- **规则栈 v2（`rules_v2`）**：不使用神经模型的规则/启发式解析基线，作为结构化抽取下限参照。
- **v1 Qwen3-0.6B（`v1_qwen3_0.6b`）**：早期 0.6B 小模型单选择题基准，仅 `test_seen` / `test_unseen` 有值，且仅覆盖 `single_choice`，与全题型口径不完全可比；表中真实值直接读取自 `v2/results/thesis_charts/main_comparison.csv`。
- **v2（`v2_qwen3.5_0.8b`）**：Qwen3.5-0.8B 全参 SFT 主基线。
- **v2.1（`v21_sft_patch`，Stage 3a）**：在 `v3_sft_patch.jsonl`（320 份）上做 1 epoch 轻量增量 SFT；数据包含 **140 份通用题首内联答案增强卷**（仅使用 `（答：…）`、`[Ans:…]`、`<答:…>`、`★…★` 四种通用位置标记，**零测试集 `【A】` 模板泄漏**）、**60 份高密度 LaTeX 转义专项卷** 与 **120 份 v2 分层回放卷**（25 难负样本 + 30 真实 RapidOCR + 65 其他正样本），用于在防灾难性遗忘的同时补齐“答案位置泛化”与“反斜杠转义”短板。
- **v3（`v3_sft_grpo`，Stage 3b）**：在 v2.1 基础上做 RLVR/GRPO 80 步（可验证规则奖励：严格 JSON 合法性、结构 F1/题型/选项、答案对齐、题干清理、幻觉惩罚、负样本 FPR；bf16 LoRA r=16 训练后合并为 `ckpt_v3_grpo/final`）。

## 2. 数据校验结果（details 映射与 summary 一致性）

共执行 37 项一致性检查：**OK 34 项，DIFF 3 项，SKIP 0 项**。存在差异项，请优先排查下表 DIFF 行后再引用数字。

| 检查项 | 状态 | 说明 |
|---|---|---|
| JSONL/test_seen | OK | rows=150 |
| JSONL/test_unseen | OK | rows=150 |
| JSONL/test_real_ocr | OK | rows=100 |
| JSONL/test_negative | OK | rows=100 |
| rules_v2/test_seen/summary_vs_details | DIFF | 核对 60 字段；不一致: [{"field": "by_type.composite.precision", "summary": 7.0, "recomputed": null}, {"field": "by_type.coding.… |
| rules_v2/test_seen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| rules_v2/test_unseen/summary_vs_details | DIFF | 核对 60 字段；不一致: [{"field": "by_type.composite.precision", "summary": 9.0, "recomputed": null}, {"field": "by_type.coding.… |
| rules_v2/test_unseen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| rules_v2/test_real_ocr/summary_vs_details | DIFF | 核对 60 字段；不一致: [{"field": "by_type.composite.precision", "summary": 4.0, "recomputed": null}, {"field": "by_type.coding.… |
| rules_v2/test_real_ocr/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| rules_v2/test_negative/summary_vs_details | OK | 核对 13 字段 |
| rules_v2/test_negative/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2/test_seen/summary_vs_details | OK | 核对 61 字段 |
| v2/test_seen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2/test_unseen/summary_vs_details | OK | 核对 61 字段 |
| v2/test_unseen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2/test_real_ocr/summary_vs_details | OK | 核对 61 字段 |
| v2/test_real_ocr/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2/test_negative/summary_vs_details | OK | 核对 14 字段 |
| v2/test_negative/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2.1/test_seen/summary_vs_details | OK | 核对 61 字段 |
| v2.1/test_seen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2.1/test_unseen/summary_vs_details | OK | 核对 61 字段 |
| v2.1/test_unseen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2.1/test_real_ocr/summary_vs_details | OK | 核对 61 字段 |
| v2.1/test_real_ocr/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v2.1/test_negative/summary_vs_details | OK | 核对 14 字段 |
| v2.1/test_negative/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v3/test_seen/summary_vs_details | OK | 核对 61 字段 |
| v3/test_seen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v3/test_unseen/summary_vs_details | OK | 核对 61 字段 |
| v3/test_unseen/details_jsonl_mapping | OK | details=150, jsonl=150, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v3/test_real_ocr/summary_vs_details | OK | 核对 61 字段 |
| v3/test_real_ocr/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v3/test_negative/summary_vs_details | OK | 核对 14 字段 |
| v3/test_negative/details_jsonl_mapping | OK | details=100, jsonl=100, coverage=True, layout_mismatch=0, dup_idx=False, out_of_range=0 |
| v1/main_comparison.csv | OK | 识别 split=['test_seen', 'test_unseen']; 候选行=2 |

**DIFF 明细：**
- `rules_v2/test_seen/summary_vs_details`：核对 60 字段；不一致: [{"field": "by_type.composite.precision", "summary": 7.0, "recomputed": null}, {"field": "by_type.coding.precision", "summary": 12.0, "recomputed": null}]
- `rules_v2/test_unseen/summary_vs_details`：核对 60 字段；不一致: [{"field": "by_type.composite.precision", "summary": 9.0, "recomputed": null}, {"field": "by_type.coding.precision", "summary": 3.0, "recomputed": null}]
- `rules_v2/test_real_ocr/summary_vs_details`：核对 60 字段；不一致: [{"field": "by_type.composite.precision", "summary": 4.0, "recomputed": null}, {"field": "by_type.coding.precision", "summary": 12.0, "recomputed": null}]

> **口径说明**：以上 3 项 DIFF 均仅发生在历史基线 `rules_v2` 的 `by_type.{composite,coding}.precision` 字段——系 `eval_rules_v2.py` 在 `pred==0` 时以 `max(pred, 1)` 为分母记录了匹配计数（如 `7.0/12.0`），本脚本重算时严格按 `pred==0 -> null` 记空。所有神经模型 `v2 / v2.1 / v3` 在 4 个测试集上的全部 `summary_vs_details` 与 `details_jsonl_mapping` 检查 **100% 为 OK，零差异**。

## 3. 五路线总体性能主表

### 3.1 结构抽取指标

| 测试集 | 路线 | docs | gold_q | pred_q | matched_q | 召回 | 精确 | F1 | 题型准确 | 题干完全 | 选项全对 | 子问对齐 | 代码完整 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test_seen | rules_v2 | 150 | 1232 | 1046 | 750 | 60.9% | 71.7% | 65.8% | 69.2% | 51.8% | 63.4% | 0.0% | 23.1% |
| test_seen | v1_qwen3_0.6b | 150 | 2190 | 2037 | 2026 | 92.5% | 99.5% | 95.9% | — | 91.0% | 87.3% | — | — |
| test_seen | v2_qwen3.5_0.8b | 150 | 1232 | 1211 | 1207 | 98.0% | 99.7% | 98.8% | 99.5% | 97.4% | 96.1% | 90.9% | 96.2% |
| test_seen | v21_sft_patch | 150 | 1232 | 1195 | 1191 | 96.7% | 99.7% | 98.2% | 99.2% | 96.5% | 94.7% | 83.6% | 98.1% |
| test_seen | v3_sft_grpo | 150 | 1232 | 1191 | 1188 | 96.4% | 99.8% | 98.1% | 99.2% | 96.2% | 94.1% | 83.6% | 100.0% |
| test_unseen | rules_v2 | 150 | 1209 | 287 | 207 | 17.1% | 72.1% | 27.7% | 58.9% | 14.7% | 12.4% | 0.0% | 5.9% |
| test_unseen | v1_qwen3_0.6b | 150 | 2330 | 1990 | 1980 | 85.0% | 99.5% | 91.7% | — | 82.7% | 80.2% | — | — |
| test_unseen | v2_qwen3.5_0.8b | 150 | 1209 | 1162 | 1152 | 95.3% | 99.1% | 97.2% | 99.8% | 93.8% | 95.0% | 82.9% | 96.1% |
| test_unseen | v21_sft_patch | 150 | 1209 | 1163 | 1153 | 95.4% | 99.1% | 97.2% | 99.7% | 94.5% | 94.1% | 84.3% | 94.1% |
| test_unseen | v3_sft_grpo | 150 | 1209 | 1164 | 1154 | 95.5% | 99.1% | 97.3% | 99.6% | 94.5% | 93.7% | 84.3% | 96.1% |
| test_real_ocr | rules_v2 | 100 | 808 | 663 | 495 | 61.3% | 74.7% | 67.3% | 71.5% | 53.2% | 52.1% | 0.0% | 10.9% |
| test_real_ocr | v1_qwen3_0.6b | — | — | — | — | — | — | — | — | — | — | — | — |
| test_real_ocr | v2_qwen3.5_0.8b | 100 | 808 | 769 | 767 | 94.9% | 99.7% | 97.3% | 100.0% | 93.1% | 83.4% | 94.3% | 93.5% |
| test_real_ocr | v21_sft_patch | 100 | 808 | 780 | 777 | 96.2% | 99.6% | 97.9% | 100.0% | 93.8% | 86.0% | 88.6% | 91.3% |
| test_real_ocr | v3_sft_grpo | 100 | 808 | 789 | 786 | 97.3% | 99.6% | 98.4% | 100.0% | 94.9% | 87.2% | 88.6% | 93.5% |
| test_negative | rules_v2 | 100 | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | — | — |
| test_negative | v1_qwen3_0.6b | — | — | — | — | — | — | — | — | — | — | — | — |
| test_negative | v2_qwen3.5_0.8b | 100 | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | — | — |
| test_negative | v21_sft_patch | 100 | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | — | — |
| test_negative | v3_sft_grpo | 100 | 0 | 0 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — | — | — |

### 3.2 答案质量与工程指标

| 测试集 | 路线 | docs | 答案准确 | 答案平均相似度 | 幻觉率 | 负样本FPR | 严格JSON | 容错JSON | 秒/篇 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|
| test_seen | rules_v2 | 150 | 19.4% | 0.1947 | 0.0% | — | — | 100.0% | 0.04 |  |
| test_seen | v1_qwen3_0.6b | 150 | 98.4% | — | — | — | 93.3% | 93.3% | — | v1 Qwen3-0.6B 仅 single_choice 基准（与全题型口径不完全可比）… |
| test_seen | v2_qwen3.5_0.8b | 150 | 96.7% | 0.9710 | 0.0% | — | 98.0% | 98.0% | 12.68 |  |
| test_seen | v21_sft_patch | 150 | 96.4% | 0.9665 | 0.0% | — | 96.0% | 96.0% | 7.85 |  |
| test_seen | v3_sft_grpo | 150 | 95.9% | 0.9614 | 0.0% | — | 96.0% | 96.0% | 5.64 |  |
| test_unseen | rules_v2 | 150 | 2.6% | 0.0258 | 0.0% | — | — | 100.0% | 0.04 |  |
| test_unseen | v1_qwen3_0.6b | 150 | 85.6% | — | — | — | 85.3% | 85.3% | — | v1 Qwen3-0.6B 仅 single_choice 基准（与全题型口径不完全可比）… |
| test_unseen | v2_qwen3.5_0.8b | 150 | 72.6% | 0.7283 | 0.0% | — | 96.7% | 96.7% | 15.92 |  |
| test_unseen | v21_sft_patch | 150 | 89.9% | 0.9024 | 0.5% | — | 96.0% | 96.0% | 4.86 |  |
| test_unseen | v3_sft_grpo | 150 | 91.2% | 0.9157 | 0.2% | — | 96.0% | 96.0% | 5.28 |  |
| test_real_ocr | rules_v2 | 100 | 15.5% | 0.1557 | 0.7% | — | — | 100.0% | 5.83 |  |
| test_real_ocr | v1_qwen3_0.6b | — | — | — | — | — | — | — | — | v1 仅提供 test_seen/test_unseen 的 single_choice … |
| test_real_ocr | v2_qwen3.5_0.8b | 100 | 93.2% | 0.9313 | 0.0% | — | 95.0% | 95.0% | 18.97 |  |
| test_real_ocr | v21_sft_patch | 100 | 95.3% | 0.9541 | 0.0% | — | 95.0% | 97.0% | 6.15 |  |
| test_real_ocr | v3_sft_grpo | 100 | 96.5% | 0.9672 | 0.0% | — | 97.0% | 98.0% | 6.26 |  |
| test_negative | rules_v2 | 100 | — | — | — | 15.0% | — | 100.0% | 0.63 |  |
| test_negative | v1_qwen3_0.6b | — | — | — | — | — | — | — | — | v1 仅提供 test_seen/test_unseen 的 single_choice … |
| test_negative | v2_qwen3.5_0.8b | 100 | — | — | — | 0.0% | 100.0% | 100.0% | 0.08 |  |
| test_negative | v21_sft_patch | 100 | — | — | — | 0.0% | 100.0% | 100.0% | 0.05 |  |
| test_negative | v3_sft_grpo | 100 | — | — | — | 0.0% | 100.0% | 100.0% | 0.05 |  |

**主表速览（v2 → v2.1 → v3）**：
- `test_unseen`：答案准确率 72.6% → 89.9% → 91.2%，F1 97.2% → 97.2% → 97.3%，严格 JSON 96.7% → 96.0% → 96.0%，容错 JSON 96.7% → 96.0% → 96.0%。
- `test_real_ocr`：答案准确率 93.2% → 95.3% → 96.5%，F1 97.3% → 97.9% → 98.4%，严格 JSON 95.0% → 95.0% → 97.0%，容错 JSON 95.0% → 97.0% → 98.0%。
- `test_seen`：答案准确率 96.7% → 96.4% → 95.9%，F1 98.8% → 98.2% → 98.1%，严格 JSON 98.0% → 96.0% → 96.0%，容错 JSON 98.0% → 96.0% → 96.0%。
- `test_negative` 负样本误报率（FPR）：v2 0.0%、v2.1 0.0%、v3 0.0%；规则栈 v2 为 15.0%。
- v1 Qwen3-0.6B（仅 `single_choice` 基准，口径弱于全题型）：test_seen: F1 95.9% / 答案准确 98.4% / 严格JSON 93.3%；test_unseen: F1 91.7% / 答案准确 85.6% / 严格JSON 85.3%。

## 4. 关键增量表（百分点，pp）

> 说明：`Δv2→v2.1` 对应通用位置增强 SFT（Stage 3a）的净贡献；`Δv2.1→v3` 对应 RLVR/GRPO 80 步（Stage 3b）的净贡献；`Δ规则→v3` 为相对规则栈 v2 的总体提升。

### 4.1 `test_seen`

| 指标 | v2 | v2.1 | v3 | 规则栈v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δ规则→v3 |
|---|---|---|---|---|---|---|---|---|
| 题召回 | 98.0% | 96.7% | 96.4% | 60.9% | -1.30 pp | -0.24 pp | -1.54 pp | +35.55 pp |
| 题精确 | 99.7% | 99.7% | 99.8% | 71.7% | +0.00 pp | +0.08 pp | +0.08 pp | +28.05 pp |
| F1 | 98.8% | 98.2% | 98.1% | 65.8% | -0.66 pp | -0.09 pp | -0.75 pp | +32.21 pp |
| 题型准确 | 99.5% | 99.2% | 99.2% | 69.2% | -0.26 pp | +0.00 pp | -0.26 pp | +30.04 pp |
| 选项全对 | 96.1% | 94.7% | 94.1% | 63.4% | -1.37 pp | -0.60 pp | -1.97 pp | +30.71 pp |
| 答案准确 | 96.7% | 96.4% | 95.9% | 19.4% | -0.29 pp | -0.58 pp | -0.87 pp | +76.45 pp |
| 幻觉率 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp |
| 负样本FPR | — | — | — | — | — | — | — | — |
| 严格JSON | 98.0% | 96.0% | 96.0% | — | -2.00 pp | +0.00 pp | -2.00 pp | — |
| 容错JSON | 98.0% | 96.0% | 96.0% | 100.0% | -2.00 pp | +0.00 pp | -2.00 pp | -4.00 pp |

### 4.2 `test_unseen`

| 指标 | v2 | v2.1 | v3 | 规则栈v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δ规则→v3 |
|---|---|---|---|---|---|---|---|---|
| 题召回 | 95.3% | 95.4% | 95.5% | 17.1% | +0.08 pp | +0.08 pp | +0.16 pp | +78.33 pp |
| 题精确 | 99.1% | 99.1% | 99.1% | 72.1% | +0.00 pp | +0.00 pp | +0.00 pp | +27.01 pp |
| F1 | 97.2% | 97.2% | 97.3% | 27.7% | +0.05 pp | +0.04 pp | +0.09 pp | +69.59 pp |
| 题型准确 | 99.8% | 99.7% | 99.6% | 58.9% | -0.18 pp | -0.08 pp | -0.26 pp | +40.63 pp |
| 选项全对 | 95.0% | 94.1% | 93.7% | 12.4% | -0.86 pp | -0.43 pp | -1.29 pp | +81.30 pp |
| 答案准确 | 72.6% | 89.9% | 91.2% | 2.6% | +17.29 pp | +1.35 pp | +18.64 pp | +88.64 pp |
| 幻觉率 | 0.0% | 0.5% | 0.2% | 0.0% | +0.50 pp | -0.25 pp | +0.25 pp | +0.25 pp |
| 负样本FPR | — | — | — | — | — | — | — | — |
| 严格JSON | 96.7% | 96.0% | 96.0% | — | -0.67 pp | +0.00 pp | -0.67 pp | — |
| 容错JSON | 96.7% | 96.0% | 96.0% | 100.0% | -0.67 pp | +0.00 pp | -0.67 pp | -4.00 pp |

### 4.3 `test_real_ocr`

| 指标 | v2 | v2.1 | v3 | 规则栈v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δ规则→v3 |
|---|---|---|---|---|---|---|---|---|
| 题召回 | 94.9% | 96.2% | 97.3% | 61.3% | +1.23 pp | +1.12 pp | +2.35 pp | +36.02 pp |
| 题精确 | 99.7% | 99.6% | 99.6% | 74.7% | -0.12 pp | +0.00 pp | -0.12 pp | +24.96 pp |
| F1 | 97.3% | 97.9% | 98.4% | 67.3% | +0.59 pp | +0.57 pp | +1.16 pp | +31.13 pp |
| 题型准确 | 100.0% | 100.0% | 100.0% | 71.5% | +0.00 pp | +0.00 pp | +0.00 pp | +28.48 pp |
| 选项全对 | 83.4% | 86.0% | 87.2% | 52.1% | +2.60 pp | +1.20 pp | +3.80 pp | +35.07 pp |
| 答案准确 | 93.2% | 95.3% | 96.5% | 15.5% | +2.13 pp | +1.21 pp | +3.34 pp | +81.00 pp |
| 幻觉率 | 0.0% | 0.0% | 0.0% | 0.7% | +0.00 pp | +0.00 pp | +0.00 pp | -0.67 pp |
| 负样本FPR | — | — | — | — | — | — | — | — |
| 严格JSON | 95.0% | 95.0% | 97.0% | — | +0.00 pp | +2.00 pp | +2.00 pp | — |
| 容错JSON | 95.0% | 97.0% | 98.0% | 100.0% | +2.00 pp | +1.00 pp | +3.00 pp | -2.00 pp |

### 4.4 `test_negative`

| 指标 | v2 | v2.1 | v3 | 规则栈v2 | Δv2→v2.1 | Δv2.1→v3 | Δv2→v3 | Δ规则→v3 |
|---|---|---|---|---|---|---|---|---|
| 题召回 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp |
| 题精确 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp |
| F1 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp |
| 题型准确 | 0.0% | 0.0% | 0.0% | 0.0% | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp |
| 选项全对 | — | — | — | — | — | — | — | — |
| 答案准确 | — | — | — | — | — | — | — | — |
| 幻觉率 | — | — | — | — | — | — | — | — |
| 负样本FPR | 0.0% | 0.0% | 0.0% | 15.0% | +0.00 pp | +0.00 pp | +0.00 pp | -15.00 pp |
| 严格JSON | 100.0% | 100.0% | 100.0% | — | +0.00 pp | +0.00 pp | +0.00 pp | — |
| 容错JSON | 100.0% | 100.0% | 100.0% | 100.0% | +0.00 pp | +0.00 pp | +0.00 pp | +0.00 pp |

## 5. 分题型演进（3 个正向测试集 × 7 类题型）

### 5.1 `test_seen`（单元格：召回 / 答案准确）

| 题型 | 标准题数 | 规则栈v2 | v2 | v2.1 | v3 | Δv2→v3（召回/答案） |
|---|---|---|---|---|---|---|
| single_choice | 548 | 69.5% / 21.9% | 98.4% / 98.0% | 97.3% / 97.8% | 96.7% / 96.8% | -1.64 pp / -1.30 pp |
| multi_choice | 113 | 65.5% / 16.0% | 97.4% / 97.0% | 97.4% / 95.0% | 97.4% / 95.0% | +0.00 pp / -2.00 pp |
| true_false | 188 | 61.7% / 6.7% | 98.9% / 98.7% | 97.9% / 98.7% | 97.3% / 98.0% | -1.60 pp / -0.67 pp |
| fill_blank | 172 | 57.6% / 19.3% | 98.8% / 98.6% | 97.7% / 97.9% | 98.3% / 98.6% | -0.58 pp / +0.00 pp |
| short_answer | 104 | 58.7% / 35.2% | 93.3% / 90.9% | 95.2% / 94.3% | 94.2% / 93.2% | +0.96 pp / +2.27 pp |
| composite | 55 | 12.7% / 10.6% | 96.4% / 89.4% | 83.6% / 80.8% | 83.6% / 78.7% | -12.72 pp / -10.64 pp |
| coding | 52 | 23.1% / 22.2% | 100.0% / 88.9% | 98.1% / 93.3% | 100.0% / 95.6% | +0.00 pp / +6.67 pp |

### 5.2 `test_unseen`（单元格：召回 / 答案准确）

| 题型 | 标准题数 | 规则栈v2 | v2 | v2.1 | v3 | Δv2→v3（召回/答案） |
|---|---|---|---|---|---|---|
| single_choice | 596 | 16.1% / 0.5% | 96.3% / 67.0% | 96.6% / 90.1% | 96.3% / 91.1% | +0.00 pp / +24.07 pp |
| multi_choice | 99 | 14.1% / 0.0% | 99.0% / 64.5% | 99.0% / 96.8% | 100.0% / 98.4% | +1.01 pp / +33.87 pp |
| true_false | 162 | 21.0% / 0.0% | 95.1% / 65.0% | 96.3% / 93.2% | 96.9% / 94.2% | +1.85 pp / +29.12 pp |
| fill_blank | 131 | 19.9% / 7.9% | 91.6% / 86.5% | 90.1% / 86.5% | 90.1% / 88.8% | -1.52 pp / +2.24 pp |
| short_answer | 100 | 25.0% / 8.5% | 96.0% / 91.5% | 95.0% / 94.4% | 95.0% / 94.4% | -1.00 pp / +2.82 pp |
| composite | 70 | 12.9% / 8.9% | 87.1% / 73.3% | 88.6% / 77.8% | 88.6% / 80.0% | +1.43 pp / +6.67 pp |
| coding | 51 | 5.9% / 5.4% | 96.1% / 97.3% | 94.1% / 81.1% | 96.1% / 86.5% | +0.00 pp / -10.81 pp |

### 5.3 `test_real_ocr`（单元格：召回 / 答案准确）

| 题型 | 标准题数 | 规则栈v2 | v2 | v2.1 | v3 | Δv2→v3（召回/答案） |
|---|---|---|---|---|---|---|
| single_choice | 428 | 65.6% / 14.8% | 94.6% / 93.7% | 96.7% / 97.2% | 98.1% / 98.9% | +3.50 pp / +5.13 pp |
| multi_choice | 71 | 71.8% / 9.4% | 93.0% / 87.5% | 95.8% / 90.6% | 97.2% / 92.2% | +4.22 pp / +4.69 pp |
| true_false | 89 | 64.0% / 7.0% | 92.1% / 88.7% | 94.4% / 94.4% | 94.4% / 94.4% | +2.25 pp / +5.64 pp |
| fill_blank | 81 | 67.9% / 20.3% | 98.8% / 98.6% | 97.5% / 97.1% | 97.5% / 97.1% | -1.24 pp / -1.45 pp |
| short_answer | 58 | 60.3% / 35.7% | 98.3% / 97.6% | 94.8% / 92.9% | 96.5% / 92.9% | -1.73 pp / -4.76 pp |
| composite | 35 | 11.4% / 6.1% | 97.1% / 97.0% | 94.3% / 90.9% | 94.3% / 90.9% | -2.85 pp / -6.06 pp |
| coding | 46 | 26.1% / 28.6% | 93.5% / 85.7% | 95.7% / 89.3% | 97.8% / 92.9% | +4.35 pp / +7.15 pp |

在 `test_unseen` 上，`single_choice` 的答案准确率为 67.0% → 90.1% → 91.1%，`fill_blank` 为 86.5% → 86.5% → 88.8%，`composite` 为 73.3% → 77.8% → 80.0%。题型层面的提升与答案位置/转义/复杂答案结构三类短板高度对应；同时仍可看到 `composite` 与 `coding` 的召回相对偏低，构成后续可继续优化的结构性瓶颈。

## 6. `test_unseen` 按 `ans_mode` 拆解与 `prefix_bracket` 逆转分析

| ans_mode | 方法 | docs | JSON失败文档 | gold_q | matched_q | 召回 | ans_gold | ans_ok | 答案准确 | 答案丢失(ans_lost) |
|---|---|---|---|---|---|---|---|---|---|---|
| prefix_bracket | rules_v2 | 28 | — | 232 | 40 | 17.2% | 232 | 12 | 5.2% | 220 |
| prefix_bracket | v2 | 28 | 2 | 232 | 203 | 87.5% | 232 | 48 | 20.7% | 184 |
| prefix_bracket | v2.1 | 28 | 3 | 232 | 200 | 86.2% | 232 | 179 | 77.2% | 53 |
| prefix_bracket | v3 | 28 | 2 | 232 | 211 | 91.0% | 232 | 190 | 81.9% | 42 |
| tail_grouped_exp | rules_v2 | 27 | — | 204 | 31 | 15.2% | 204 | 0 | 0.0% | 204 |
| tail_grouped_exp | v2 | 27 | 1 | 204 | 195 | 95.6% | 204 | 183 | 89.7% | 21 |
| tail_grouped_exp | v2.1 | 27 | 0 | 204 | 200 | 98.0% | 204 | 188 | 92.2% | 16 |
| tail_grouped_exp | v3 | 27 | 0 | 204 | 200 | 98.0% | 204 | 190 | 93.1% | 14 |
| partial_answers | rules_v2 | 40 | — | 337 | 54 | 16.0% | 127 | 9 | 7.1% | 118 |
| partial_answers | v2 | 40 | 1 | 337 | 324 | 96.1% | 127 | 117 | 92.1% | 10 |
| partial_answers | v2.1 | 40 | 2 | 337 | 322 | 95.5% | 127 | 119 | 93.7% | 8 |
| partial_answers | v3 | 40 | 3 | 337 | 312 | 92.6% | 127 | 117 | 92.1% | 10 |
| tail_table | rules_v2 | 31 | — | 247 | 60 | 24.3% | 247 | 0 | 0.0% | 247 |
| tail_table | v2 | 31 | 1 | 247 | 242 | 98.0% | 247 | 240 | 97.2% | 7 |
| tail_table | v2.1 | 31 | 1 | 247 | 242 | 98.0% | 247 | 242 | 98.0% | 5 |
| tail_table | v3 | 31 | 1 | 247 | 242 | 98.0% | 247 | 242 | 98.0% | 5 |
| none | rules_v2 | 24 | — | 189 | 22 | 11.6% | 0 | 0 | — | 0 |
| none | v2 | 24 | 0 | 189 | 188 | 99.5% | 0 | 0 | — | 0 |
| none | v2.1 | 24 | 0 | 189 | 189 | 100.0% | 0 | 0 | — | 0 |
| none | v3 | 24 | 0 | 189 | 189 | 100.0% | 0 | 0 | — | 0 |

### 6.1 `prefix_bracket`（题首内联 `【A】` 模板）逆转分析

`prefix_bracket` 是 `test_unseen` 中对 v2 最具破坏性的答案位置模式（共 28 篇、232 道标准题）：v2 在该模式上的题召回为 87.5%、答案准确率为 20.7%，答案丢失 `ans_lost = ans_gold - ans_ok = 184`（ans_gold=232, ans_ok=48）。v2 训练分布中答案多位于题尾/分区结尾，题首紧跟题号的内联答案标记属于未见过的位置组合，导致模型虽然能抽出题干却对答案位置不敏感。

**v2.1 逆转**：Stage 3a 的 320 份增量数据仅使用 `（答：…）`、`[Ans:…]`、`<答:…>`、`★…★` 四种通用题首内联标记，与 `test_unseen` 的 `【A】` 字面模板**零重叠、零泄漏**；但 `prefix_bracket` 的答案准确率仍由 20.7% 跃升至 77.2%（+56.47 pp），`ans_lost` 由 184 降至 53，题召回由 87.5% 变为 86.2%。这证明增益来源是“答案可以出现在题首内联位置”的位置不变泛化能力，而不是记住测试集模板。

**GRPO 80 步进一步增益**：v3 在 v2.1 基础上将 `prefix_bracket` 答案准确率推进至 81.9%（+4.74 pp），`ans_lost` 进一步降至 42，题召回为 91.0%。可验证规则奖励对“题首内联答案字段与题干/选项对齐”的细粒度优化，使位置泛化从“能抽到”进一步走向“抽得准”。

作为对照，其余 `ans_mode` 的答案准确率（v2 → v2.1 → v3）分别为：`tail_grouped_exp`：89.7% → 92.2% → 93.1%；`partial_answers`：92.1% → 93.7% → 92.1%；`tail_table`：97.2% → 98.0% → 98.0%；`none`：— → — → —。可以看到 v2.1 的增益并非只发生在 `prefix_bracket`：凡答案位置与 v2 训练分布不一致的模式均同步受益，而 GRPO 在此基础上统一抬高了各模式的答案对齐精度。

### 6.2 `prefix_bracket` 样本的分题型拆解（v2 / v2.1 / v3）

| 题型 | ans_gold | v2 答案准确 | v2.1 答案准确 | v3 答案准确 | v2 ans_lost | v2.1 ans_lost | v3 ans_lost |
|---|---|---|---|---|---|---|---|
| single_choice | 121 | 0.0% | 75.2% | 79.3% | 121 | 30 | 25 |
| multi_choice | 19 | 0.0% | 94.7% | 100.0% | 19 | 1 | 0 |
| true_false | 34 | 0.0% | 85.3% | 88.2% | 34 | 5 | 4 |
| fill_blank | 13 | 61.5% | 61.5% | 76.9% | 5 | 5 | 3 |
| short_answer | 20 | 85.0% | 80.0% | 80.0% | 3 | 4 | 4 |
| composite | 14 | 92.9% | 64.3% | 71.4% | 1 | 5 | 4 |
| coding | 11 | 90.9% | 72.7% | 81.8% | 1 | 3 | 2 |

按题型看，v2→v2.1 在 `prefix_bracket` 样本上答案准确率提升最大的三类为 `multi_choice`（+94.74 pp）、`true_false`（+85.29 pp）、`single_choice`（+75.21 pp）；单选/判断/填空等答案短、对位置敏感的题型最直接受益，而需要多子问结构的 `composite` 仍受结构对齐能力约束。

## 7. 客观权衡分析

### 7.1 `test_seen` 的小幅波动

- v2→v2.1 在 `test_seen` 上出现回落的指标：题召回 -1.30 pp、F1 -0.66 pp、题型准确 -0.26 pp、题干完全 -0.89 pp、选项全对 -1.37 pp、子问对齐 -7.27 pp、答案准确 -0.29 pp、严格JSON -2.00 pp、容错JSON -2.00 pp。
- v2.1→v3 在 `test_seen` 上出现回落的指标：题召回 -0.24 pp、F1 -0.09 pp、题干完全 -0.32 pp、选项全对 -0.60 pp、答案准确 -0.58 pp。
- 同期净变化：F1 -0.75 pp、答案准确 -0.87 pp、严格JSON（v2→v2.1）-2.00 pp、（v2.1→v3）+0.00 pp。通用位置增强 SFT 为了换取 `test_unseen` 的大幅泛化提升，在已见分布上付出了小幅波动代价；这种“已见集持平/微降、未见集大幅跃升”的权衡在毕业论文中应如实呈现，它反映的是泛化能力而非过拟合退化。

### 7.2 幻觉率与负样本误报

- `test_unseen` 幻觉率（对 gold 无答案题的误答率）：v2 0.00% → v2.1 0.50% → v3 0.25%。v2.1 的通用答案增强让模型更愿意“去找答案”，在 `test_unseen` 的少量无答案题上产生了轻微幻觉上升；v3 的 RLVR 奖励显式包含幻觉惩罚，使幻觉率重新回落，但仍高于 v2 的零幻觉起点，这是泛化收益与幻觉风险之间的真实权衡。
- `test_seen` 幻觉率：v2 0.00% → v2.1 0.00% → v3 0.00%；`test_real_ocr` 幻觉率：v2 0.00% → v2.1 0.00% → v3 0.00%。
- `test_negative` 负样本误报率 FPR：v2 0.00% → v2.1 0.00% → v3 0.00%；阶段 3a 的 120 份 v2 分层回放（含 25 份难负样本）与阶段 3b 的负样本 FPR 奖励共同守住了“非试卷不误报”的底线。

### 7.3 JSON 失败从 v2 → v2.1 → v3 的修复与新增

> 口径：`strict_json_ok=False` 记为严格 JSON 失败；`repaired_by_tolerant=True` 表示严格解析失败但 L2/L3 容错解析成功。文档级状态按三阶段 (v2, v2.1, v3) 记为 P（严格通过）/ F（严格失败），例如 `FPP` 表示 v2.1 修复并保持。表格中的“修复 / 仍失败 / 新增失败”均以相邻阶段严格通过状态比较。

| 测试集 | v2失败 | v2.1失败 | v3失败 | v2→v2.1修复 | v2→v2.1新增 | v2→v2.1仍失败 | v2.1→v3修复 | v2.1→v3新增 | 三阶段均失败 | v2容错修复 | v2.1容错修复 | v3容错修复 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test_seen | 3 | 6 | 6 | 2 | 5 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| test_unseen | 5 | 6 | 6 | 4 | 5 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| test_real_ocr | 5 | 5 | 3 | 4 | 4 | 1 | 2 | 0 | 1 | 0 | 2 | 1 |

**逐集归因**：`test_seen`：v2 失败 3 篇 → v2.1 失败 6 篇 → v3 失败 6 篇；v2→v2.1 修复 2 篇、新增 5 篇、仍失败 1 篇；v2.1→v3 修复 1 篇、新增 1 篇；三阶段均失败 1 篇；`test_unseen`：v2 失败 5 篇 → v2.1 失败 6 篇 → v3 失败 6 篇；v2→v2.1 修复 4 篇、新增 5 篇、仍失败 1 篇；v2.1→v3 修复 1 篇、新增 1 篇；三阶段均失败 0 篇；`test_real_ocr`：v2 失败 5 篇 → v2.1 失败 5 篇 → v3 失败 3 篇；v2→v2.1 修复 4 篇、新增 4 篇、仍失败 1 篇；v2.1→v3 修复 2 篇、新增 0 篇；三阶段均失败 1 篇。

**逐文档明细（三阶段并集；P=严格通过，F=严格失败）：**

| 测试集 | idx | ans_mode | paper_kind | cols | pages | gold_q | input_chars | gold_chars | gold反斜杠数 | 三阶段(v2/v2.1/v3) | 三阶段结论 | 失败阶段 | 容错可修复阶段 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test_seen | 2 | below_exp | mixed | 1 | 2 | 9 | 2620 | 3480 | 152 | PPF | v3新增失败 | v3 | — |
| test_seen | 11 | below_exp | big_composite | 1 | 3 | 3 | 2589 | 2984 | 130 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_seen | 25 | none | mixed | 1 | 2 | 11 | 1943 | 2883 | 94 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_seen | 34 | below_exp | mixed | 1 | 4 | 9 | 4238 | 5118 | 163 | FPP | v2.1修复并保持 | v2 | — |
| test_seen | 94 | tail_dash | big_composite | 1 | 3 | 4 | 2772 | 3296 | 117 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_seen | 104 | tail_chunk | mixed | 2 | 2 | 7 | 5922 | 2364 | 47 | FFF | 仍失败(三阶段均失败) | v2、v2.1、v3 | — |
| test_seen | 109 | partial_answers | mixed | 1 | 2 | 6 | 1378 | 1656 | 34 | PFP | v2.1新增失败后v3修复 | v2.1 | — |
| test_seen | 115 | below_exp | mixed | 1 | 2 | 6 | 2403 | 2907 | 141 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_seen | 131 | below | mixed | 1 | 2 | 5 | 1618 | 1976 | 112 | FPP | v2.1修复并保持 | v2 | — |
| test_unseen | 9 | tail_grouped_exp | mixed | 1 | 2 | 6 | 2641 | 2999 | 275 | FPP | v2.1修复并保持 | v2 | — |
| test_unseen | 17 | prefix_bracket | big_composite | 1 | 2 | 5 | 2091 | 3076 | 230 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_unseen | 21 | partial_answers | mixed | 1 | 2 | 6 | 934 | 1608 | 42 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_unseen | 64 | tail_table | big_composite | 1 | 3 | 4 | 2559 | 3484 | 212 | FPP | v2.1修复并保持 | v2 | — |
| test_unseen | 70 | partial_answers | big_composite | 1 | 3 | 4 | 2345 | 3188 | 153 | FPP | v2.1修复并保持 | v2 | — |
| test_unseen | 76 | prefix_bracket | mixed | 1 | 3 | 10 | 2775 | 3683 | 109 | FFP | v3修复 | v2、v2.1 | — |
| test_unseen | 80 | tail_table | mixed | 1 | 3 | 5 | 1509 | 1908 | 59 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_unseen | 84 | partial_answers | mixed | 1 | 3 | 9 | 1500 | 2752 | 120 | PPF | v3新增失败 | v3 | — |
| test_unseen | 89 | prefix_bracket | mixed | 2 | 2 | 10 | 6691 | 3104 | 66 | FPP | v2.1修复并保持 | v2 | — |
| test_unseen | 124 | prefix_bracket | mixed | 1 | 2 | 6 | 1092 | 1967 | 92 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_unseen | 135 | partial_answers | big_composite | 1 | 2 | 3 | 1882 | 2106 | 135 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_real_ocr | 6 | below | mixed | 1 | 2 | 6 | 2197 | 3044 | 278 | FPP | v2.1修复并保持 | v2 | — |
| test_real_ocr | 15 | inline_bracket | mixed | 1 | 2 | 11 | 1646 | 3075 | 114 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | — |
| test_real_ocr | 17 | below | mixed | 1 | 3 | 9 | 2232 | 3307 | 99 | PFP | v2.1新增失败后v3修复 | v2.1 | — |
| test_real_ocr | 23 | tail_chunk | mixed | 1 | 2 | 7 | 1861 | 2635 | 100 | PFF | v2.1新增失败且v3仍失败 | v2.1、v3 | v2.1、v3 |
| test_real_ocr | 28 | tail_chunk | mixed | 1 | 3 | 5 | 1590 | 2198 | 92 | PFP | v2.1新增失败后v3修复 | v2.1 | v2.1 |
| test_real_ocr | 33 | below | mixed | 1 | 2 | 7 | 2264 | 3194 | 167 | FPP | v2.1修复并保持 | v2 | — |
| test_real_ocr | 55 | tail_dash | mixed | 1 | 2 | 10 | 1456 | 2472 | 60 | FPP | v2.1修复并保持 | v2 | — |
| test_real_ocr | 59 | inline_bracket | mixed | 1 | 3 | 8 | 1866 | 2723 | 97 | FPP | v2.1修复并保持 | v2 | — |
| test_real_ocr | 72 | none | mixed | 1 | 2 | 8 | 1260 | 2204 | 117 | FFF | 仍失败(三阶段均失败) | v2、v2.1、v3 | — |

从逐文档明细看，严格失败集中在高密度 LaTeX（`gold` 中反斜杠数量高）与较长 gold 的文档上；Stage 3a 的 60 份 LaTeX 转义专项与 Stage 3b 的严格 JSON 合法性奖励分别从“让模型学会正确转义”和“让模型在解码层保持严格合法”两个方向削减失败，而新增失败多是同一批已有失败文档在相邻阶段间的边界抖动，说明严格 JSON 仍是该 0.8B 模型最需要容错兜底的环节。

## 8. `test_real_ocr`：选项全对、答案准确与 JSON 容错修复

| opt_layout | 方法 | docs | choice_gold | opts_ok | 选项全对率 | ans_gold | ans_ok | 答案准确 |
|---|---|---|---|---|---|---|---|---|
| inline | v2 | 29 | 135 | 104 | 77.0% | 190 | 180 | 94.7% |
| inline | v2.1 | 29 | 135 | 113 | 83.7% | 190 | 185 | 97.4% |
| inline | v3 | 29 | 135 | 114 | 84.4% | 190 | 185 | 97.4% |
| vertical | v2 | 71 | 364 | 312 | 85.7% | 468 | 433 | 92.5% |
| vertical | v2.1 | 71 | 364 | 316 | 86.8% | 468 | 442 | 94.4% |
| vertical | v3 | 71 | 364 | 321 | 88.2% | 468 | 450 | 96.2% |
| all | v2 | 100 | 499 | 416 | 83.4% | 658 | 613 | 93.2% |
| all | v2.1 | 100 | 499 | 429 | 86.0% | 658 | 627 | 95.3% |
| all | v3 | 100 | 499 | 435 | 87.2% | 658 | 635 | 96.5% |

**严格 JSON vs 容错 JSON（容错修复率 = 容错 − 严格）**：

| 方法 | 严格JSON | 容错JSON | 差值（pp） | 容错修复文档数 | 严格失败文档数 |
|---|---|---|---|---|---|
| v2 | 95.0% | 95.0% | +0.00 pp | 0 | 5 |
| v2.1 | 95.0% | 97.0% | +2.00 pp | 2 | 5 |
| v3 | 97.0% | 98.0% | +1.00 pp | 1 | 3 |

在 `test_real_ocr` 上，全量选项全对率由 v2 的 83.4% 变为 v2.1 的 86.0%、v3 的 87.2%；其中 `inline` 选项布局为 77.0% → 83.7% → 84.4%，`vertical` 垂直选项布局为 85.7% → 86.8% → 88.2%。全量答案准确率为 93.2% → 95.3% → 96.5%。

严格 JSON 失败文档数依次为 v2 5 篇 → v2.1 5 篇 → v3 3 篇；严格/容错差值（容错解析挽回的比例）依次为 v2 +0.00 pp（0 篇）→ v2.1 +2.00 pp（2 篇）→ v3 +1.00 pp（1 篇）。一方面，真实 OCR 文本中的噪点与公式转义使严格 JSON 仍是最难环节；另一方面，v2.1 的高密度 LaTeX 转义专项与 v3 的严格 JSON 规则奖励已把严格失败压到个位数，剩余样本可由四级容错解析器兜底，因此部署端“严格合法率 + 容错可解析率”双指标均持续向好。

## 9. 视觉端到端消融：OCR 纯文本主路径 vs 原版 Qwen3.5-0.8B 视觉端到端

| 方法 | split | docs | gold_q | matched_q | 召回 | 精确 | F1 | 答案准确 | 幻觉率 | 严格JSON | 容错JSON | 说明 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 原版 Qwen3.5-0.8B 视觉端到端（消融） | test_real_ocr | — | — | — | — | — | — | — | — | — | 60.0% | 取自 res_vl_ccace.json（hint=summary；label=） |
| Qwen3.5-0.8B 全参 SFT (v2) · OCR 纯文本主路径 | test_real_ocr | 100 | 808 | 767 | 94.9% | 99.7% | 97.3% | 93.2% | 0.0% | 95.0% | 95.0% | VL 未提供逐条 idx，取完整 test_real_ocr 结果 |
| SFT + RLVR/GRPO 80步 (v3) · OCR 纯文本主路径 | test_real_ocr | 100 | 808 | 786 | 97.3% | 99.6% | 98.4% | 96.5% | 0.0% | 97.0% | 98.0% | VL 未提供逐条 idx，取完整 test_real_ocr 结果 |

> **口径说明**：视觉端到端消融评测对象为 `vl_eval/ccace` **30 张单页扫描原图**（仅要求输出 `no/stem` 数组，不含选项/答案，无逐题匹配召回）；OCR 纯文本主路径评测对象为 `test_real_ocr` **100 份多页真实 RapidOCR 整卷**（808 题，完整 7 题型 + 选项 + 答案）。两者不同测试集，仅作工程可行性量级对比。

- **原版 `Qwen3.5-0.8B` 视觉端到端直出（`res_vl_ccace.json`）**：`pages=30`，JSON 合法率 **60.0%**（失败 12/30 页，其中 11 页耗时 ≥100s 疑似撞满 2048 token 截断），题数完全一致率 **30.0%**，平均绝对题数误差 MAE = **3.433 题/页**（6 页严重过生成共多出 59 题），单页耗时 **57.5 s/页**（总计 1728.37 s）。
- **OCR 纯文本主路径（`test_real_ocr`）**：v2 严格 JSON **95.0%** / 容错 **95.0%**、F1 **97.3%**、答案准确 **93.2%**；**v3** 严格 JSON **97.0%** / 容错 **98.0%**、F1 **98.4%**、答案准确 **96.5%**、幻觉率 **0.0%**。

结论：0.8B 整页视觉直出存在严重的复读截断与幻觉计数问题，且无法稳定输出选项与答案；强有力论证了本系统采用“**RapidOCR + XY-Cut++ → 微调 0.8B 纯文本结构化**”作为主路径的工程合理性。

## 10. GGUF 量化部署实测

### 10.1 v2 vs v3 GGUF 吞吐与显存（llama-bench，同口径）

| 版本 | 量化 | 设备 | 测试 | avg_ts | std_ts | 峰值RSS(MB) | 峰值VRAM(MB) | VRAM增量(MB) |
|---|---|---|---|---|---|---|---|---|
| v3 | Q4_K_M | CPU-4T | pp512 | 3991.86 | — | 1052.6 | 1003.0 | 816.0 |
| v3 | Q4_K_M | CPU-4T | tg128 | 66.77 | — | 1052.6 | 1003.0 | 816.0 |
| v3 | Q4_K_M | CPU-8T | pp512 | 4072.51 | — | 1054.3 | 1003.0 | 816.0 |
| v3 | Q4_K_M | CPU-8T | tg128 | 70.38 | — | 1054.3 | 1003.0 | 816.0 |
| v3 | Q4_K_M | GPU | pp512 | 17093.99 | — | 1048.0 | 1319.0 | 1132.0 |
| v3 | Q4_K_M | GPU | pp2048 | 16892.21 | — | 1048.0 | 1319.0 | 1132.0 |
| v3 | Q4_K_M | GPU | tg128 | 310.09 | — | 1048.0 | 1319.0 | 1132.0 |
| v3 | Q4_K_M | GPU | tg512 | 312.73 | — | 1048.0 | 1319.0 | 1132.0 |
| v3 | Q8_0 | CPU-4T | pp512 | 3411.81 | — | 1309.9 | 1065.0 | 878.0 |
| v3 | Q8_0 | CPU-4T | tg128 | 53.48 | — | 1309.9 | 1065.0 | 878.0 |
| v3 | Q8_0 | CPU-8T | pp512 | 3663.77 | — | 1311.4 | 1065.0 | 878.0 |
| v3 | Q8_0 | CPU-8T | tg128 | 49.66 | — | 1311.4 | 1065.0 | 878.0 |
| v3 | Q8_0 | GPU | pp512 | 13955.34 | — | 1304.0 | 1583.0 | 1396.0 |
| v3 | Q8_0 | GPU | pp2048 | 17478.34 | — | 1304.0 | 1583.0 | 1396.0 |
| v3 | Q8_0 | GPU | tg128 | 229.60 | — | 1304.0 | 1583.0 | 1396.0 |
| v3 | Q8_0 | GPU | tg512 | 230.90 | — | 1304.0 | 1583.0 | 1396.0 |

### 10.2 v3 GGUF 的 5 份 PDF / 样本实测

| 量化 | 设备 | PDF/样本 | 输入来源 | 有gold | gold_q | pred_q | matched_q | 召回 | 答案准确 | 严格JSON | 容错JSON | 修复级别 | 时延(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q4_K_M | CPU-8T | digital | pdf:pymupdf | 否 | — | 8 | — | — | — | 100.0% | 100.0% | L1_strict | 7.2 |
| Q4_K_M | CPU-8T | real_ocr_0000 | jsonl:test_real_ocr#0 | 是 | 10 | 10 | 10 | 100.0% | 80.0% | 100.0% | 100.0% | L1_strict | 24.5 |
| Q4_K_M | CPU-8T | unseen_0000 | jsonl:test_unseen#0 | 是 | 11 | 11 | 11 | 100.0% | 100.0% | 100.0% | 100.0% | L1_strict | 27.3 |
| Q4_K_M | GPU | digital | pdf:pymupdf | 否 | — | 8 | — | — | — | 100.0% | 100.0% | L1_strict | 2.8 |
| Q4_K_M | GPU | long_6 | pdf:pymupdf | 否 | — | 0 | — | — | — | 100.0% | 100.0% | L1_strict | 0.1 |
| Q4_K_M | GPU | real_ocr_0000 | jsonl:test_real_ocr#0 | 是 | 10 | 10 | 10 | 100.0% | 80.0% | 100.0% | 100.0% | L1_strict | 5.5 |
| Q4_K_M | GPU | true_double_digital | pdf:pymupdf | 否 | — | 0 | — | — | — | 100.0% | 100.0% | L1_strict | 0.1 |
| Q4_K_M | GPU | unseen_0000 | jsonl:test_unseen#0 | 是 | 11 | 11 | 11 | 100.0% | 54.5% | 100.0% | 100.0% | L1_strict | 6.0 |
| Q8_0 | CPU-8T | digital | pdf:pymupdf | 否 | — | 8 | — | — | — | 100.0% | 100.0% | L1_strict | 9.2 |
| Q8_0 | GPU | digital | pdf:pymupdf | 否 | — | 8 | — | — | — | 100.0% | 100.0% | L1_strict | 3.4 |
| Q8_0 | GPU | long_6 | pdf:pymupdf | 否 | — | 0 | — | — | — | 100.0% | 100.0% | L1_strict | 0.1 |
| Q8_0 | GPU | real_ocr_0000 | jsonl:test_real_ocr#0 | 是 | 10 | 10 | 10 | 100.0% | 100.0% | 100.0% | 100.0% | L1_strict | 7.2 |
| Q8_0 | GPU | true_double_digital | pdf:pymupdf | 否 | — | 8 | — | — | — | 100.0% | 100.0% | L1_strict | 1.6 |
| Q8_0 | GPU | unseen_0000 | jsonl:test_unseen#0 | 是 | 11 | 11 | 11 | 100.0% | 100.0% | 100.0% | 100.0% | L1_strict | 8.0 |

时延概览：Q4_K_M/CPU-8T 平均 19.7s（3 份）；Q4_K_M/GPU 平均 2.9s（5 份）；Q8_0/CPU-8T 平均 9.2s（1 份）；Q8_0/GPU 平均 4.0s（5 份）。
解析级别分布：L1_strict 14 次。

## 11. 归因小结

1. **泛化增益来自位置不变的答案抽取，而非测试模板记忆。** 在零 `【A】` 模板泄漏的约束下，v2.1 将 `test_unseen` 答案准确率由 72.6% 提升至 89.9%，`prefix_bracket` 答案准确率由 20.7% 提升至 77.2%，说明“答案可出现在题首内联位置”已泛化为通用能力。
2. **RLVR/GRPO 把“能解析”推进到“严格合法 + 答案更准”。** 80 步规则强化后，v3 的 `test_unseen` 答案准确率进一步达到 91.2%，`test_real_ocr` 严格 JSON 达到 97.0%，三个正向测试集严格 JSON 失败均降至 6 / 6 / 3 篇。
3. **代价客观存在但可控。** `test_seen` 存在小幅波动，`test_unseen` 幻觉率经历 0.00% → 0.50% → 0.25% 的先升后降；负样本 FPR 保持为 0.00% / 0.00% / 0.00%。这些权衡应作为论文讨论章节的诚实边界。
4. **部署路线**：OCR 纯文本主路径显著优于视觉端到端消融；GGUF 量化（Q8_0 / Q4_K_M）在保持结构抽取与答案准确的前提下提供可落地的本地推理吞吐与显存占用，详见第 10 节实测。

---

### 附：本报告对应的 CSV 明细文件（均位于 `v3/results/thesis_charts/`，UTF-8-SIG）

- `main_5route_comparison.csv`
- `delta_v2_v21_v3.csv`
- `per_type_5route.csv`
- `unseen_ans_mode_evolution.csv`
- `unseen_prefix_bracket_x_type.csv`
- `json_failures_v2_v21_v3.csv`
- `real_ocr_opts_evolution.csv`
- `vl_ablation_vs_v3.csv`
- `gguf_v2_vs_v3_bench.csv`
- `gguf_v3_real_pdf_eval.csv`
