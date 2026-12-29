# Changelog

本项目记录 **KE-Parser** 从基线原型到 `v3.0.0` 正式开源发布的演进历史。

## [v3.0.0] - 2026-12-29

### Highlights
- **Stage 3b — 可验证规则 RLVR/GRPO（80 步）**：基于 Stage 3a 权重挂载 bf16 LoRA（`r=16, alpha=32`），以 `scripts/v3/reward_v3.py` 作为唯一可验证奖励函数（JSON 严格性、结构匹配、答案准确、题干去泄漏、幻觉与负样本重罚），训练完成后合并权重导出。
- **`test_real_ocr` 全面刷新最优**：F1 **98.4%**（+1.16 pp vs v2）、答案准确率 **96.5%**（+3.34 pp vs v2）、选项全对 **87.2%**（+3.80 pp vs v2）、严格 JSON **97.0%**（容错 **98.0%**）、幻觉率 **0.0%**。
- **`test_unseen` 大幅泛化**：答案准确率由 v2 **72.6%** → v2.1 **89.9%** → v3 **91.2%**（**+18.64 pp**）；未见题首模式 `prefix_bracket` 由 **20.7%** → **77.2%** → **81.9%**（零 `【A】` 模板泄漏）。
- **难负样本保持 0.0% 误报**：`test_negative` 100 篇非试题文档 FPR **0.0%**，严格 JSON **100.0%**。
- **GGUF 量化与本机部署实测**：发布 `Q8_0`（774.24 MB，首选）与 `Q4_K_M`（509.94 MB，纯 CPU 兜底）；RTX 4060 Laptop 8 GB 下 `Q8_0` 峰值显存 1,583 MB、`pp2048` 17,478.3 tok/s、`tg512` 230.9 tok/s。
- **开源工程仓正式上线**：
  - 发布至 [GitHub Releases `v3.0.0`](https://github.com/woyaoxingfua/ke-parser-v3-qwen35-0.8b/releases/tag/v3.0.0)、[Hugging Face](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) 与 [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b)。
  - 重构精炼双语工程主页 `README.md` / `README_en.md`，拆出 `docs/` 专题文档，保留完整模型卡于 `docs/MODEL_CARD_{ZH,EN}.md`。
  - 新增纯标准库 `examples/infer_openai_compatible.py`（修复 `L4_truncated` 被对象内部 `sub_questions: []` 过早截断的边界缺陷）、`deploy/start_llama_server.{sh,ps1}`、单元测试、Issue 模板与 GitHub Actions CI。

---

## [v2.1] - Stage 3a（内部消融版本）

- 在 `v2` 全参 SFT 权重上做 **1 epoch** 轻量增量 SFT（`v3_sft_patch.jsonl` 320 份 = 140 通用题首内联标记 + 60 高密度 LaTeX 转义 + 120 v2 分层回放，仅用 `（答：…）`/`[Ans:…]`/`<答:…>`/`★…★`，与测试集 `【A】` 字面零重叠）。
- `test_unseen` 答案准确率 **72.6% → 89.9%**（**+17.29 pp**）；`prefix_bracket` **20.7% → 77.2%**；`test_real_ocr` 答案准确率 **93.2% → 95.3%**。
- 幻觉率在 `test_unseen` 出现轻微抬头（`0.00% → 0.50%`），随后由 Stage 3b GRPO 压回至 `0.25%`。

---

## [v2] - Stage 1–2（全参 SFT 基线）

- 基座升级为 **`Qwen/Qwen3.5-0.8B`**，冻结视觉塔，完成 7 类题型全参 SFT。
- 新增 811 篇难负样本训练与 100 篇 `test_negative` 评测，误报率由规则栈 `rules_v2` 的 **15.0%** 降至 **0.0%**。
- 完成原版 `Qwen3.5-0.8B` 视觉端到端（30 张单页扫描原图）vs OCR 纯文本可行性消融。

---

## [v1] - 早期原型（历史基线）

- 基座 **`Qwen3-0.6B`**，仅覆盖 `single_choice` 合成数据验证（未覆盖其余 6 类题型及负样本）。
- 在历史单选口径上 `test_seen` F1 **95.9%** / `test_unseen` F1 **91.7%**，验证了小参数纯文本结构化路线的可行性。
