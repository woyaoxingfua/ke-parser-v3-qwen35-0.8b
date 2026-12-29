# 训练路线与复现指南（Training & RLVR）

[← 返回项目首页](../README.md) | [完整模型卡（中文）](MODEL_CARD_ZH.md) | [English Model Card](MODEL_CARD_EN.md)

**KE-Parser v3** 基于 `Qwen/Qwen3.5-0.8B`（`AutoModelForImageTextToText`，冻结视觉塔、仅训练文本侧参数）采用**三阶段渐进式训练**：

```mermaid
flowchart LR
    Base["Qwen/Qwen3.5-0.8B\n(冻结视觉塔)"] --> S1["Stage 1–2 (v2)\n全参 SFT · 7 题型 + 811 难负样本"]
    S1 --> S3a["Stage 3a (v2.1)\n320 份通用位置增强 + LaTeX + 回放"]
    S3a --> S3b["Stage 3b (v3)\n80 步 bf16 LoRA RLVR/GRPO"]
    S3b --> Merge["merge_and_unload()\n导出 bf16 + 量化 Q8_0 / Q4_K_M"]
```

---

## 1. Stage 1–2（`v2`）：全参 SFT 基线

- **训练池规模**：去重真实试题 **11,905 道**（C-Eval、CS-Bench、CMMLU、408 真题、cseval、GAOKAO-Bench、SAS-Bench、`leetcode-11k`）+ **811 篇**难负样本（`CS-Notes`、`408-obsidian`、教学大纲、空白答题卡、实验指导书），跨切分零泄漏。
- **核心策略**：显式关闭 thinking（`apply_chat_template(..., enable_thinking=False)`），冻结视觉塔参数以保护原生视觉表征并降低显存开销。
- **对应脚本与笔记本**：[`scripts/v2/train_qwen35_v2.py`](../scripts/v2/train_qwen35_v2.py)、[`notebooks/train_colab_v2.ipynb`](../notebooks/train_colab_v2.ipynb)。

## 2. Stage 3a（`v2.1`）：通用答案位置增强增量 SFT

针对 `v2` 在未见题首答案位置模式 `prefix_bracket` 上准确率骤降至 **20.7%** 的短板，构造 **320 份**精准补丁集 `v3_sft_patch.jsonl`：

| 组成 | 篇数 | 设计目的 |
|---|---:|---|
| 通用题首内联答案增强 | 140 | 仅使用 4 种通用标记：`（答：…）`、`[Ans:…]`、`<答:…>`、`★…★`，与测试集 `【A】` 模板**字面零重叠** |
| 高密度 LaTeX 转义专项 | 60 | 针对公式密集文档中的反斜杠漏转义失败 |
| `v2` 分层回放 | 120 | 25 篇难负样本 + 30 篇真实 RapidOCR 试卷 + 65 篇其他正向试卷，防止灾难性遗忘与负样本误报反弹 |

- **超参数**（`scripts/v3/train_v3_sft_patch.py`）：`epochs=1.0`，`lr=8e-6`，`batch_size=1`，`grad_accum=16`，`max_len=8192`，`warmup_ratio=0.05`，`bf16`。
- **效果**：`test_unseen` 答案准确率 **72.6% → 89.9%**（`prefix_bracket` **20.7% → 77.2%**）；负样本 FPR 保持 **0.0%**。

## 3. Stage 3b（`v3`）：可验证规则奖励 RLVR / GRPO

在 Stage 3a 权重上挂载 **bf16 LoRA**（`r=16, alpha=32, dropout=0.05`，自动探测全部线性层，含 Gated DeltaNet 投影层），使用 `trl.GRPOTrainer` 运行 **80 步**强化对齐：

| 参数 | 取值 | 说明 |
|---|---|---|
| 训练环境 | Colab Pro `A100-SXM4-40GB` | 需设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| 学习率 / KL 系数 | `lr=5e-6`, `beta=0.04` | 稳定微调、避免分布崩塌 |
| 采样与批次 | `num_generations=4`, `bs=4`, `ga=4`, `temperature=0.7` | 同题组内比较奖励 |
| 序列长度 | `max_prompt_length=1536`, `max_completion_length=2048` | 覆盖整页/分窗解析输出 |
| 导出方式 | `merge_and_unload()` | 合并 LoRA 后输出完整 bf16 `final/` 权重与 `chat_template.jinja` |

- **对应脚本与笔记本**：[`scripts/v3/train_v3_grpo.py`](../scripts/v3/train_v3_grpo.py)、[`notebooks/train_colab_v3_grpo.ipynb`](../notebooks/train_colab_v3_grpo.ipynb)。

## 4. `reward_v3.py` 多目标可验证规则奖励

[`scripts/v3/reward_v3.py`](../scripts/v3/reward_v3.py) 与评测脚本 `eval_v2.py` 严格对齐（题干相似度阈值 `0.72` 贪心一对一匹配 + 同口径答案归一化）：

- **正向有答案样本**：

  $$R = 0.25 \cdot r_{\text{json}} + 0.35 \cdot r_{\text{struct}} + 0.30 \cdot r_{\text{ans}} + 0.10 \cdot r_{\text{clean}} - 1.2 \cdot r_{\text{halluc}}$$

- **负样本（难负文档，期望严格 `[]`）**：
  - 严格 `[]`：`+1.0`
  - 容错解析为 `[]`：`+0.3`
  - 解析失败 / 截断：`-1.2`
  - 幻觉生成出题目：`-1.5`

> 本地可零 GPU 运行奖励函数单元测试（10 项全通）：
> ```bash
> python scripts/v3/test_reward_v3.py
> ```

## 5. 数据复现说明

因原数据来源各自受原开源/学术协议约束，本仓库不直接重新打包分发第三方题库 JSONL。请参考 [`data/README.md`](../data/README.md) 了解完整数据构成及 `fetch_sources.py` → `gen_v2.py` → `gen_v3_data.py` 的复现流程。
