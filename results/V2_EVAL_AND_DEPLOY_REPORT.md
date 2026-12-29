# Knowledge Engine 解析小模型 v2 评测、归因与本地量化部署对比报告

> **论文题目**：《基于知识点掌握度的习题推荐系统的设计与实现》  
> **报告生成时间**：2026-12-29  
> **目标基座**：`Qwen/Qwen3.5-0.8B`（原生多模态 early-fusion，3:1 Gated DeltaNet + Full Attention，262K 上下文，248,320 词表）  
> **结果包校验**：`ke_v2_results.zip`（1,357,710,853 bytes，SHA256 `069b650a411dc6e8bde48046e5af8f36db25c64c67bc0017e23081d4162db1fe`，`testzip()` 零损坏）  
> **训练环境**：Colab Pro A100-SXM4-40GB，bf16 全参数 SFT（3 epochs / 450 steps / 44 分钟，`--bs 1 --ga 16`，`lr=2e-5`）  
> **验证损失**：Epoch 1 = `0.01545` → Epoch 2 = **`0.01507`（最优，已自动回载）** → Epoch 3 = `0.0155`  
> **本地部署环境**：RTX 4060 Laptop GPU（8188 MiB，CUDA 13.5）+ Windows CPU，`llama.cpp b13741`

---

## 一、实验设置、数据防泄漏与测试集总览

### 1.1 训练数据与防泄漏校验
- **全局去重题池**：**11,905 道真题**（8 个来源：C-Eval 8 科、CS-Bench 408 四科、CMMLU、408 2009–2026 真题、cseval 网络安全、GAOKAO-Bench、SAS-Bench、`leetcode-11k`）+ **811 篇难负样本**（`CS-Notes`、`408-obsidian`、`knowledge-engine` 文档、教学大纲、空白答题卡、实验手册）。
- **清洗与校验**：彻底清除裸 `\t` 与非法控制字符（6 个分片复检 `user_tab=0 / user_ctrl=0 / gold_raw_tab=0 / gold_raw_ctrl=0`）；渲染截断与 gold 字节级对齐；`validate_v2.py` 检查 **`TOTAL ERRORS: 0`**，全部 9 对跨分片重叠均为 `0`。
- **一致性核对**：`analyze_v2.py` 已对 4 个测试集的 `details[k]["idx"] -> rows[idx]` 索引映射、`layout` 一致性、`summary` 汇总与 `by_type` 重算全部完成交叉校验，**全部 OK**。

### 1.2 数据集与 4 个测试集构成

| 分片 | 文档数 | 负样本 | OCR 构成（数字 / 合成噪点 / 真实 RapidOCR） | 说明 |
|---|---:|---:|---|---|
| `train.jsonl` | 2,400 | 450 | 1,902 / 221 / **277** | 7 类题型全覆盖（15,772 题，647 份跨页截断） |
| `val.jsonl` | 200 | 40 | 147 / 11 / **42** | 7 类题型全覆盖 |
| `test_seen.jsonl` | 150 | 0 | 150 / 0 / 0 | 1,232 题（训练已知版式） |
| `test_unseen.jsonl` | 150 | 0 | 150 / 0 / 0 | 1,209 题（训练未见题号/选项/答案版式） |
| `test_real_ocr.jsonl` | 100 | 0 | 0 / 0 / **100** | 808 题（100% 扫描退化 + 真实 RapidOCR + XY-Cut++） |
| `test_negative.jsonl` | 100 | 100 | 85 / 0 / **15** | 100 篇难负样本（专测误报率 FPR） |

### 1.3 结果包解压清单（`v2/results/`）
- 评测结果：`res_v2_test_seen.json`、`res_v2_test_unseen.json`、`res_v2_test_real_ocr.json`、`res_v2_test_negative.json`、`res_vl_ccace.json`
- 最优权重：`ckpt_v2/final/{config.json, model.safetensors, tokenizer.json, tokenizer_config.json, generation_config.json, chat_template.jinja}`（架构 `Qwen3_5ForConditionalGeneration`，`model_type: qwen3_5`）

---

## 二、主路径总体性能演进对比

> **口径说明**：v1 `Qwen3-0.6B` 仅在 `single_choice` 合成数据上训练与评测（无多选/判断/填空/简答/综合/编程），且匹配阈值 0.8 / 题干完全 0.97，未记录 `TypeAcc`/`CompSubOk`/`CodeOk`/`HallucRate`，亦无容错 JSON 修复；`rules_v2` 不生成 JSON，故 `StrictJSON` 不适用。本表数据严格对应 `thesis_charts/main_comparison.csv`。

| 测试集 | 方法 | 题数(金/预/中) | 召回 | 精确 | **F1** | 题型准确 | 题干一致 | 选项全对 | 子问对齐 | 代码完整 | **答案准确** | 幻觉率 | 负样本 FPR | 严格 JSON | 容错 JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`test_seen`** *(150 份)* | 规则栈 v2 | 1232 / 1046 / 750 | 60.9% | 71.7% | 65.8% | 69.2% | 51.8% | 63.4% | 0.0% | 23.1% | 19.4% | 0.0% | — | — | 100.0% |
| | Qwen3-0.6B *(v1, 仅单选)* | 2190 / 2037 / 2026 | 92.5% | 99.5% | 95.9% | — | 91.0% | 87.3% | — | — | 98.4% | — | — | 93.3% | 93.3% |
| | **Qwen3.5-0.8B (v2)** | **1232 / 1211 / 1207** | **98.0%** | **99.7%** | **98.8%** | **99.5%** | **97.4%** | **96.1%** | **90.9%** | **96.2%** | **96.7%** | **0.0%** | — | **98.0%** | **98.0%** |
| **`test_unseen`** *(150 份)* | 规则栈 v2 | 1209 / 287 / 207 | 17.1% | 72.1% | 27.7% | 58.9% | 14.7% | 12.4% | 0.0% | 5.9% | 2.6% | 0.0% | — | — | 100.0% |
| | Qwen3-0.6B *(v1, 仅单选)* | 2330 / 1990 / 1980 | 85.0% | 99.5% | 91.7% | — | 82.7% | 80.2% | — | — | 85.6% | — | — | 85.3% | 85.3% |
| | **Qwen3.5-0.8B (v2)** | **1209 / 1162 / 1152** | **95.3%** | **99.1%** | **97.2%** | **99.8%** | **93.8%** | **95.0%** | **82.9%** | **96.1%** | **72.6%** | **0.0%** | — | **96.7%** | **96.7%** |
| **`test_real_ocr`** *(100 份)* | 规则栈 v2 | 808 / 663 / 495 | 61.3% | 74.7% | 67.3% | 71.5% | 53.2% | 52.1% | 0.0% | 10.9% | 15.5% | 0.7% | — | — | 100.0% |
| | **Qwen3.5-0.8B (v2)** | **808 / 769 / 767** | **94.9%** | **99.7%** | **97.3%** | **100.0%** | **93.1%** | **83.4%** | **94.3%** | **93.5%** | **93.2%** | **0.0%** | — | **95.0%** | **95.0%** |
| **`test_negative`** *(100 份)* | 规则栈 v2 | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — | — | 15.0% (15/100) | — | 100.0% |
| | **Qwen3.5-0.8B (v2)** | **0 / 0 / 0** | — | — | — | — | — | — | — | — | — | — | **0.0% (0/100)** | **100.0%** | **100.0%** |

**核心演进结论**：
1. **相较规则栈 v2 实现代际跃升**：在 `test_unseen` 上 F1 从 **27.7% → 97.2%（+69.5 pt）**，在 `test_real_ocr` 上 F1 从 **67.3% → 97.3%（+30.0 pt）**、答案准确率从 **15.5% → 93.2%（+77.7 pt）**，难负样本 FPR 从 **15.0% 降至 0.0%**。
2. **相较 v1 `Qwen3-0.6B` 全面突破边界**：覆盖题型从 1 类扩展到 **7 类全覆盖**；`test_seen` 严格 JSON 合法率从 **93.3% → 98.0%**，`test_unseen` 从 **85.3% → 96.7%**，召回率从 **85.0% → 95.3%**，选项全对从 **80.2% → 95.0%**。
3. **零幻觉**：全部 3 个正向测试集幻觉率均为 **0.0%**，100 篇难负样本零误报。

---

## 三、分题型（7 类）表现与跨版式泛化分析

数据来源：`thesis_charts/per_type_metrics.csv`。

| 测试集 | 题型 | 金标题数 | 规则栈 v2 召回 | 规则栈 v2 答准 | **v2 0.8B 召回** | **v2 0.8B 答准** |
|---|---|---:|---:|---:|---:|---:|
| **`test_seen`** | `single_choice` | 548 | 69.5% | 21.9% | **98.4%** | **98.0%** |
| | `multi_choice` | 113 | 65.5% | 16.0% | **97.4%** | **97.0%** |
| | `true_false` | 188 | 61.7% | 6.7% | **98.9%** | **98.7%** |
| | `fill_blank` | 172 | 57.6% | 19.3% | **98.8%** | **98.6%** |
| | `short_answer` | 104 | 58.7% | 35.2% | **93.3%** | **90.9%** |
| | `composite` | 55 | 12.7% | 10.6% | **96.4%** | **89.4%** |
| | `coding` | 52 | 23.1% | 22.2% | **100.0%** | **88.9%** |
| **`test_unseen`** | `single_choice` | 596 | 16.1% | 0.5% | **96.3%** | 67.0% |
| | `multi_choice` | 99 | 14.1% | 0.0% | **99.0%** | 64.5% |
| | `true_false` | 162 | 21.0% | 0.0% | **95.1%** | 65.0% |
| | `fill_blank` | 131 | 19.9% | 7.9% | **91.6%** | **86.5%** |
| | `short_answer` | 100 | 25.0% | 8.5% | **96.0%** | **91.5%** |
| | `composite` | 70 | 12.9% | 8.9% | **87.1%** | **73.3%** |
| | `coding` | 51 | 5.9% | 5.4% | **96.1%** | **97.3%** |
| **`test_real_ocr`** | `single_choice` | 428 | 65.7% | 14.8% | **94.6%** | **93.7%** |
| | `multi_choice` | 71 | 71.8% | 9.4% | **93.0%** | **87.5%** |
| | `true_false` | 89 | 64.0% | 7.0% | **92.1%** | **88.7%** |
| | `fill_blank` | 81 | 67.9% | 20.3% | **98.8%** | **98.6%** |
| | `short_answer` | 58 | 60.3% | 35.7% | **98.3%** | **97.6%** |
| | `composite` | 35 | 11.4% | 6.1% | **97.1%** | **97.0%** |
| | `coding` | 46 | 26.1% | 28.6% | **93.5%** | **85.7%** |

**分析要点**：
- 规则栈 v2 在 `composite`（11.4%–12.9%）与 `coding`（5.9%–26.1%）上几乎丧失结构化能力，且 `multi_choice`/`true_false` 常被误归为 `short_answer`（例如 `test_seen` 上 `short_answer` 预测达 504 题而实际仅 104 题）。
- `Qwen3.5-0.8B` v2 在 `test_seen` 和 `test_real_ocr` 上所有 7 类题型召回均在 **92.1%–100.0%**，题型准确达 **99.5%–100.0%**。
- 唯一显著洼地出现在 `test_unseen` 的客观题答案准确率（`single_choice` 67.0%、`multi_choice` 64.5%、`true_false` 65.0%），将在第四章精准归因。

---

## 四、精准错题归因分析

> **方法说明**：评测输出 `res_v2_test_*.json` 的 `details` 保存了 `idx, strict_json_ok, json_ok, layout, by_type` 等完整统计与标志位，但未保存原始生成文本 `raw`。因此下述归因严格基于 `details` 与 `ds/test_*.jsonl` 对应输入/金标特征的精确交叉统计，凡涉及截断/转义原因均注明为**特征推断标签**。

### 4.1 `test_unseen` 答案准确率 72.6% 拆解（**关键发现**）

全集 `ans_ok / ans_gold = 588 / 810 (72.6%)`，共失分 **222 题**。按未见版式的答案位置 `layout.ans_mode` 拆解如下（`thesis_charts/unseen_answer_breakdown.csv`）：

| `ans_mode` | 文档数 | JSON 失败 | 金标题 | 匹配题 | `ans_gold` | `ans_ok` | **答案准确** | 失分题数 | **占总失分** | JSON 失败文档失分 | JSON 成功文档失分 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`prefix_bracket`** *(题前 `【A】`)* | 28 | 2 | 232 | 203 | 232 | 48 | **20.7%** | **184** | **82.9%** | 20 (9.0%) | **164 (73.9%)** |
| **`tail_grouped_exp`** *(分组文末解析)* | 27 | 1 | 204 | 195 | 204 | 183 | **89.7%** | 21 | 9.5% | 6 (2.7%) | 15 (6.8%) |
| `partial_answers` *(部分题有答案)* | 40 | 1 | 337 | 324 | 127 | 117 | **92.1%** | 10 | 4.5% | 4 (1.8%) | 6 (2.7%) |
| **`tail_table`** *(横向答案表)* | 31 | 1 | 247 | 242 | 247 | 240 | **97.2%** | 7 | 3.1% | 4 (1.8%) | 3 (1.4%) |
| `none` *(无答案)* | 24 | 0 | 189 | 188 | 0 | 0 | — | 0 | 0.0% | 0 (0.0%) | 0 (0.0%) |

**交叉分析（`prefix_bracket × qtype`，`thesis_charts/unseen_ans_mode_x_type.csv`）**：
- `prefix_bracket` 的样例形态为 `例1 【A】变压器投切时会产生...`（答案嵌在**题号与题干之间**，训练集中完全未出现过该位置）。
- 客观题几乎**全军覆没**（多为把 `【A】` 当作题号噪声剔除而输出空答案，但召回正常）：
  - `single_choice`: **0 / 121 (0.0%)**，占全集总失分 **54.5%**
  - `true_false`: **0 / 34 (0.0%)**，占全集总失分 **15.3%**
  - `multi_choice`: **0 / 19 (0.0%)**，占全集总失分 **8.6%**
- **以上三项合计 174 题（占全集总失分 78.4%）**；而在同一 `prefix_bracket` 模式下，非选择题仍保持较高准确率：`fill_blank` 8/13 (61.5%)、`short_answer` 17/20 (85.0%)、`composite` 13/14 (92.9%)、`coding` 10/11 (90.9%)。
- 相反，同样是训练未见的 **`tail_table`（横向答案表）准确率高达 97.2% (240/247)**，证明小模型具备很强的表格式跨页答案归位泛化能力；**`tail_grouped_exp` 亦达 89.7% (183/204)**。

> **v2.1 一针见血改进建议**：仅需在训练集补入 **3%–5% 的 `prefix_bracket`（题前括号答案）增强样本**（或在题干清洗前做轻量正则提取），即可预计将 `test_unseen` 答案准确率从 **72.6% 直接拉升至 90%+**（184 题失分中挽回绝大多数）。

### 4.2 剩余 JSON 失败样本逐条归因（4 个测试集共 13 份）

由于 v2 训练阶段已彻底清洗裸 `\t` 与控制字符，全部 4 个测试集中 **`strict_json_ok == json_ok`**（容错与严格无差值，彻底根除了 v1 中 `computer_network` 因 `\t` 导致的大面积整卷 0 题问题）。剩余 **13 份**失败样本（`test_seen` 3/150、`test_unseen` 5/150、`test_real_ocr` 5/100、`test_negative` 0/100）逐条明细如下（`thesis_charts/json_failure_breakdown.csv`）：

| 测试集 | `idx` | 题型布局 | 题号 / 选项 / `ans_mode` | 页数 / 跨页 | 金标题 | 输入字符 | 金标字符 | `\` 数 | `$` 数 | 特征推断标签 |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| `test_seen` | 34 | `mixed`, 1栏 | `{n}.` / `{k})` / `below_exp` | 4 / True | 9 | 4,238 | 5,118 | **163** | 26 | `high_latex_escape_suspect` |
| `test_seen` | 104 | `mixed`, 2栏 | `Q{n}.` / `({k})` / `tail_chunk` | 2 / False | 7 | **5,922** | 2,364 | 47 | 0 | `table_or_grouped_ans` |
| `test_seen` | 131 | `mixed`, 1栏 | `{n}、` / `{k}．` / `below` | 2 / True | 5 | 1,618 | 1,976 | **112** | 48 | `high_latex_escape_suspect` |
| `test_unseen` | 9 | `mixed`, 1栏 | `例{n}` / `[{k}]` / `tail_grouped_exp` | 2 / False | 6 | 2,641 | 2,999 | **275** | 98 | `high_latex_escape_suspect` |
| `test_unseen` | 64 | `big_composite`, 1栏 | `{n}:` / `[{k}]` / `tail_table` | 3 / True | 4 | 2,559 | 3,484 | **212** | 82 | `high_latex_escape_suspect` |
| `test_unseen` | 70 | `big_composite`, 1栏 | `（{n}）` / `[{k}]` / `partial_answers` | 3 / True | 4 | 2,345 | 3,188 | **153** | 37 | `high_latex_escape_suspect` |
| `test_unseen` | 76 | `mixed`, 1栏 | `例{n}` / `[{k}]` / `prefix_bracket` | 3 / True | 10 | 2,775 | 3,683 | **109** | 54 | `high_latex_escape_suspect` |
| `test_unseen` | 89 | `mixed`, 2栏 | `[{n}]` / `（{k}）` / `prefix_bracket` | 2 / False | 10 | **6,691** | 3,104 | 66 | 18 | `long_output_truncation_suspect` |
| `test_real_ocr` | 6 | `mixed`, 1栏 | `({n})` / `{k}、` / `below` | 2 / False | 6 | 2,197 | 3,044 | **278** | 54 | `high_latex_escape_suspect` |
| `test_real_ocr` | 33 | `mixed`, 1栏 | `{n})` / `{k}.` / `below` | 2 / False | 7 | 2,264 | 3,194 | **167** | 26 | `high_latex_escape_suspect` |
| `test_real_ocr` | 55 | `mixed`, 1栏 | `【{n}】` / `{k}.` / `tail_dash` | 2 / False | 10 | 1,456 | 2,472 | 60 | 16 | `ocr_noise_corrupt` |
| `test_real_ocr` | 59 | `mixed`, 1栏 | `第{n}题` / `{k}.` / `inline_bracket` | 3 / True | 8 | 1,866 | 2,723 | 97 | 26 | `coding_multiline` |
| `test_real_ocr` | 72 | `mixed`, 1栏 | `Q{n}.` / `{k})` / `none` | 2 / False | 8 | 1,260 | 2,204 | **117** | 12 | `high_latex_escape_suspect` |

- **特征均值对比（以 `test_unseen` 为例）**：失败文档（n=3 `seen` / n=5 `unseen`）的反斜杠数均值（107.3 / 163.0+）和输入长度（`seen` 均值 **3,926.0 vs 1,943.6**，翻倍）显著高于合法文档。
- **13 份失败中 9 份（69.2%）为 `high_latex_escape_suspect`（金标反斜杠 109–278 个）**，另有超长文档/多页代码/OCR 噪点各 1–2 份。后端已新增 L4 `truncated_tail` 截断数组末尾闭合修复以兜底长输出截断场景。

### 4.3 `test_real_ocr` 选项全对 83.4% 拆解

数据来源：`thesis_charts/real_ocr_opts_breakdown.csv`。
- **总体**：88 份含选择题文档，共 **499** 道选择题，`opts_ok = 416 (83.4%)`，失分 **83 题**。
- **失分结构精确拆分**：
  - **未匹配选择题 28 题（33.7%）**：其中 **26 题（92.9%）直接源于上述 5 份 JSON 失败文档**；
  - **已匹配但选项文本不全对 55 题（66.3%）**：主要受真实扫描退化 + RapidOCR 字符噪点（同形字/公式乱码）导致严格归一化匹配失败影响。
- **排布与长度相关性**：
  - 选项排布：**`inline`（行内横排）77.0% (104/135)** 明显低于 **`vertical`（纵向换行）85.7% (312/364)**；有选项失分文档中 `inline` 占比 36.2%，而全对文档仅 14.6%。
  - 文档长度：`input_chars` 四分位 Q1 [567–1345] 达 **91.9% (102/111)**，Q4 [2018–2730] 降至 **74.7% (106/142)**（占选项总失分 **43.4%**，Pearson `r = -0.1946`）。
  - 单选 vs 多选：纯单选文档 `84.35%`（答案准确 93.7%），含多选混合文档 `82.28%`（多选答案准确 87.5%）。

---

## 五、架构消融：OCR 纯文本主路径 vs 原生视觉端到端直出

数据来源：`thesis_charts/vl_ablation_comparison.csv`（**注**：文本主路径为 `test_real_ocr` 100 份真实 RapidOCR 多页文档，视觉端到端为 `ccace` 30 张单页扫描原图，两者不同测试集，仅作工程可行性量级对比）。

| 指标 | 主路径：`RapidOCR + XY-Cut++ → 微调 0.8B 文本` | 消融：原版 `Qwen3.5-0.8B` 视觉原图直出 | 结论 |
|---|---:|---:|---|
| 评测规模 | 100 份整卷（808 题） | 30 张单页原图（106 题） | — |
| **JSON 合法率** | **95.0%**（含完整选项/答案） | 60.0%（18/30，仅 `no/stem`） | 视觉直出 12/30 失败 |
| **题数完全一致率** | **95.0%**（整卷口径） | 30.0%（9/30，单页口径） | 差距悬殊 |
| **平均绝对题数误差 (MAE)** | **0.39 题/卷** | 3.433 题/页 | 视觉直出误差高近 9 倍 |
| **单页/单卷平均耗时** | 18.97 s/整卷 *(Colab PyTorch fallback)* | 57.5 s/单页（总 1,728.37s） | 本机 GGUF GPU 仅需 **5.6s/卷** |
| **典型失败模式** | 5 份高密度 LaTeX / OCR 噪点 | **11 页 JSON 失败且 `sec>=100s`（疑似撞满 2048 token）**、6 页严重过生成多出 **59 题**（如 4→24、1→15、7→20） | 0.8B 整页视觉无法稳定落地 |

**结论**：原版 0.8B 直接端到端读整页试卷图片存在严重的复读截断与幻觉计数问题，且无法稳定输出选项与答案；强有力论证了本毕设选择 **“RapidOCR + XY-Cut++ → 微调 0.8B 纯文本结构化”** 作为系统主路径的合理性。

---

## 六、本地 GGUF 量化部署与真实 PDF 端到端实测

使用 `llama.cpp b13741`（CUDA 13.5 匹配 RTX 4060 Laptop GPU 驱动），经不改动原权重的 `TokenizersBackend` 垫片目录调用 `convert_hf_to_gguf.py` 导出 `F16` 后量化为 `Q8_0` 和 `Q4_K_M`（中间 `f16.gguf` 已删除）。

### 6.1 `llama-bench` 吞吐与 `llama-server` 显存/内存占用

数据来源：`thesis_charts/gguf_deploy_bench.csv`。

| 模型量化 | 设备 | 文件大小 | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | `tg512` (tok/s) | 加载耗时 | 空闲 / 峰值 VRAM | 空闲 / 峰值 RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q8_0`** | **RTX 4060 GPU** | 774.2 MB | 14,263.6 | **17,722.6** | 229.0 | 229.2 | 3.06 s | 1,313 / **1,321 MB** | 1,316 / 1,763 MB |
| **`Q4_K_M`** | **RTX 4060 GPU** | **509.9 MB** | **17,080.6** | 17,119.6 | **309.8** | **310.2** | 2.56 s | 1,049 / **1,057 MB** | 1,052 / 1,445 MB |
| `Q8_0` | CPU-8T | 774.2 MB | 3,334.4 | — | 46.0 | — | 2.56 s | 367 / 379 MB *(系统显示)* | 1,437 / 1,532 MB |
| `Q8_0` | CPU-4T | 774.2 MB | 3,300.3 | — | 50.1 | — | — | — | — |
| `Q4_K_M` | CPU-8T | 509.9 MB | 4,097.4 | — | 69.3 | — | 2.56 s | 367 / 389 MB *(系统显示)* | 1,172 / 1,375 MB |
| `Q4_K_M` | CPU-4T | 509.9 MB | 3,956.0 | — | 67.2 | — | — | — | — |

> 注：CPU 模式下 `nvidia-smi` 显示的 ~367 MB 为 Windows 桌面/驱动基础占用，模型本身完全运行于 CPU 内存（RSS 仅 **1.37–1.53 GB**）。

### 6.2 真实与测试 PDF 端到端实测结果（`llama-server`, `-c 8192`, `--reasoning-budget 0`）

数据来源：`thesis_charts/gguf_real_pdf_eval.csv`。

| 量化 | 设备 | PDF 样本 | 耗时 | 提示/生成 tok | 生成速率 | 容错级别 | JSON 合法 | 检出题数 | 召回率 | 答案准确 |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|
| **`Q8_0`** | GPU | `digital.pdf` | **1.80 s** | 574 / 373 | 207.6 tok/s | `L1_strict` | 是 | **8** | — | — |
| **`Q8_0`** | GPU | `true-double-digital.pdf` | **1.55 s** | 524 / 331 | 213.8 tok/s | `L1_strict` | 是 | **8** *(双栏全中)* | — | — |
| **`Q8_0`** | GPU | `long-6.pdf` *(合成占位重复题)* | 0.09 s | 978 / 2 | 23.2 tok/s | `L1_strict` | 是 | 0 *(`[]`)* | — | — |
| **`Q8_0`** | GPU | `test_unseen/0000.pdf` *(`prefix_bracket`)* | **7.95 s** | 1883 / 1682 | 211.5 tok/s | `L1_strict` | 是 | **11/11** | **100.0%** | 27.3% *(3/11)* |
| **`Q8_0`** | GPU | `test_real_ocr/0000.pdf` *(真实 OCR 文本)* | **7.32 s** | 1694 / 1545 | 211.1 tok/s | `L1_strict` | 是 | **10/10** | **100.0%** | **100.0%** *(5/5)* |
| `Q4_K_M` | GPU | `digital.pdf` | **1.39 s** | 574 / 372 | 266.9 tok/s | `L1_strict` | 是 | **8** | — | — |
| `Q4_K_M` | GPU | `true-double-digital.pdf` | 0.05 s | 524 / 2 | 39.9 tok/s | `L1_strict` | 是 | **0 *(误判 `[]`)* ** | — | — |
| `Q4_K_M` | GPU | `long-6.pdf` *(合成占位重复题)* | 0.10 s | 978 / 2 | 21.0 tok/s | `L1_strict` | 是 | 0 *(`[]`)* | — | — |
| `Q4_K_M` | GPU | `test_unseen/0000.pdf` *(`prefix_bracket`)* | **6.05 s** | 1883 / 1681 | 278.0 tok/s | `L1_strict` | 是 | **11/11** | **100.0%** | 27.3% *(3/11)* |
| `Q4_K_M` | GPU | `test_real_ocr/0000.pdf` *(真实 OCR 文本)* | **5.63 s** | 1694 / 1583 | 281.3 tok/s | `L1_strict` | 是 | **10/10** | **100.0%** | **100.0%** *(5/5)* |
| `Q4_K_M` | CPU-8T | `digital.pdf` | 5.70 s | 574 / 372 | 65.3 tok/s | `L1_strict` | 是 | **8** | — | — |
| `Q4_K_M` | CPU-8T | `test_unseen/0000.pdf` | 26.81 s | 1883 / 1681 | 62.7 tok/s | `L1_strict` | 是 | **11/11** | **100.0%** | 27.3% *(3/11)* |
| `Q8_0` | CPU-8T | `digital.pdf` | 7.79 s | 574 / 373 | 47.9 tok/s | `L1_strict` | 是 | **8** | — | — |

**工程实测洞察与选型建议**：
1. **`Q8_0` vs `Q4_K_M` 关键质量差异**：在 `true-double-digital.pdf`（双栏极简占位题“左栏题1？/左甲/左乙”）上，**`Q8_0` 稳健检出全部 8/8 题**，而 **`Q4_K_M` 误判为空数组 `[]`（0 题）**！说明对于 0.8B 量级小模型，4-bit 量化在短极简边界样本上已开始出现负样本过敏感退化。
2. **关于 `long-6.pdf` 输出 `[]` 的客观说明**：该文件为后端测试用的合成重复占位卷（连续 6 页“长卷第 N 题？A. 正确项 B. 错误项 答案：A”），两个量化版均触发了训练得到的非真题/负样本防幻觉拦截，实际工程中可通过薄接口的规则栈对照复核或在真实试卷中验证（真实分布卷 `test_real_ocr/0000.pdf` 与 `test_unseen/0000.pdf` 均 100% 检出）。
3. **量化验证与归因自洽**：`test_unseen/0000.pdf` 恰好是第四章定位到的 `prefix_bracket` 样本（`例1 【A】...`），GGUF 本地推理精确复现了 `recall=100.0%、ans_acc=27.3% (3/11)`（3 道主观题全对、8 道客观题漏答案），与 A100 bf16 评测完全一致；`test_real_ocr/0000.pdf` 复现 **`recall=100.0%、ans_acc=100.0%`**。
4. **最终选型建议**：
   - **开发机 / 有独显环境（≥2GB 可用显存）**：优先推荐 **`Q8_0`**（仅占 **1.32 GB 显存**、**211 tok/s**、整卷 **7.3–8.0 s**，且边界精度更稳）；
   - **低配纯 CPU / 2C2G 云服务器离线兜底**：选用 **`Q4_K_M`**（体积 **509.9 MB**、内存 RSS **1.37 GB**、8 线程 **63–65 tok/s**，短卷 **5.7 s**、整卷 **26.8 s** 可离线可用）。

---

## 七、`knowledge-engine` 后端薄接口集成方案

已按最小侵入、默认关闭（`local_parser_backend="none"`）、零破坏性原则完成后端落地，共改动 4 个文件并通过全部回归测试：

1. **新增 `backend/app/ingestion/local_parser.py`**：
   - **训练契约一致**：原样内置 v2 的 `SYSTEM_PROMPT`（7 题型 + 负样本输出 `[]`）。
   - **长 PDF 按页滑窗**（`build_page_windows`）：按 `page_no` 贪心打包至 `max_chars=3200`，相邻窗口默认重叠 `overlap_pages=1` 页（至少前进 1 页防死循环）；超大单页按行切分并带最多 8 行重叠。
   - **文末答案页自动回填**（`detect_answer_tail_text`）：扫描文档后 40% 页（至少最后 2 页）识别“参考答案 / 标准答案 / 答案与解析 / 答案速查 / Answer Key”，多窗时将紧凑答案片段附加至窗口末尾，解决长卷前窗看不到集中答案页的问题。
   - **四级容错 JSON 修复**（`parse_json_array_tolerant`）：
     `L1 strict` → `L2 strict_false`（剥离 Markdown 围栏、容忍裸 `\t`）→ `L3 latex_escape`（修复未转义 LaTeX 反斜杠）→ `L4 truncated_tail`（扫描字符串/转义状态，截取最后一个完整顶层 `{...}` 并补齐 `]` 抢救长输出截断）。
   - **重叠去重与合并**（`merge_window_questions`）：题干归一化后相似度 ≥ 0.85 去重，冲突按字段完整度打分择优；`composite` 子问兼容并入 `stem`/`answer`；统一输出 `ExtractedQuestion(source="local_v2_parser")`。
   - **双后端薄调用与优雅降级**：支持 `llama_server`（OpenAI 兼容 `/v1/chat/completions`，显式传 `chat_template_kwargs={"enable_thinking": False}`、`temperature=0.0`）与 `ollama`（`think: False`）。严格区分 **`[]`（负样本拦截成功，不回退规则栈）** 与 **`None`（服务异常/全部失败，无缝回退规则栈并记录 warning）**。
2. **修改 `backend/app/core/config.py`**：新增 7 项 `local_parser_*` 配置（`backend="none"`, `base_url="http://127.0.0.1:8089"`, `model="ke-parser-v2"`, `window_chars=3200`, `overlap_pages=1`, `max_tokens=4096`, `timeout_seconds=90.0`）。
3. **修改 `backend/app/ingestion/pipeline.py`**：新增 `_extract_exam_questions`，统一挂载至 OCR 路径、纯数字页路径与混合 PDF 路径 3 处切题入口；默认关闭时行为零变化。
4. **新增 `backend/tests/test_local_parser.py`**：覆盖四级容错修复、滑窗与超大单页切分、文末答案页回填、重叠去重择优、`composite`/`coding` 转换、请求体校验、负样本不回退、异常降级与默认关闭行为。
5. **测试验证**：`pytest tests/test_local_parser.py tests/test_v5_pipeline.py tests/test_ocr_funnel.py tests/test_extraction_benchmark.py` → **`57 passed in 2.09s`**。

---

## 八、毕业论文图表数据 CSV 索引

所有 CSV 均以 **UTF-8-SIG** 编码保存于 `<KE_LAB_ROOT>\v2\results\thesis_charts\`，可直接导入 Excel / Python matplotlib / Origin 绘图：

| 文件名 | 内容与论文对应图表建议 |
|---|---|
| `main_comparison.csv` | 规则栈 v2 vs v1 Qwen3-0.6B vs v2 Qwen3.5-0.8B 总体对比柱状图数据 |
| `per_type_metrics.csv` | 7 类题型在 `seen` / `unseen` / `real_ocr` 的召回与答案准确分组对比图 |
| `unseen_answer_breakdown.csv` | `test_unseen` 按 `ans_mode` 拆解与 `prefix_bracket` 占总失分 82.9% 帕累托图 |
| `unseen_ans_mode_x_type.csv` | `test_unseen` `ans_mode × qtype` 热力图交叉表 |
| `seen_and_ocr_ans_mode.csv` | `test_seen` 与 `test_real_ocr` 各答案模式对比（附规则栈 v2 对照） |
| `json_failure_breakdown.csv` | 4 个测试集共 13 份 JSON 失败样本逐条特征与推断标签明细表 |
| `real_ocr_opts_breakdown.csv` | `test_real_ocr` 选项全对率按排布/栏数/长度分桶/题型的归因数据 |
| `vl_ablation_comparison.csv` | OCR 纯文本主路径 vs 0.8B 原生视觉端到端消融对比数据 |
| `gguf_deploy_bench.csv` | `Q8_0` / `Q4_K_M` 在 RTX 4060 GPU 与 CPU 4T/8T 的吞吐与显存/RSS 对比 |
| `gguf_real_pdf_eval.csv` | 13 次真实/测试 PDF 端到端 GGUF 推理延迟、token 速率与准确率明细 |

*(完整归因 JSON 同步保存于 `v2/results/v2_error_attribution.json`，GGUF 实测原始 JSON 保存于 `v2/results/gguf_bench_results.json`。)*
