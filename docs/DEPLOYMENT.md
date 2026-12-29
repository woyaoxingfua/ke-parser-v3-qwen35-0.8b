# 本地部署与量化选型指南（Deployment & Quantization）

[← 返回项目首页](../README.md) | [完整模型卡（中文）](MODEL_CARD_ZH.md) | [GGUF 原始基准 JSON](../results/gguf_bench_results.json)

## 1. 量化选型结论：首选 `Q8_0` GGUF

本机实测环境：**RTX 4060 Laptop 8 GB** / **Ryzen 7 7840H**（`llama.cpp b13741`）。完整数据见 [`results/thesis_charts/gguf_v2_vs_v3_bench.csv`](../results/thesis_charts/gguf_v2_vs_v3_bench.csv) 与 [`gguf_v3_real_pdf_eval.csv`](../results/thesis_charts/gguf_v3_real_pdf_eval.csv)。

| 量化 / 设备 | 文件大小 | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | `tg512` (tok/s) | 峰值 VRAM | 峰值 RSS | 推荐度 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Q8_0` · GPU (`ngl=99`)** | **774.24 MB** | 13,955.3 | **17,478.3** | 229.6 | **230.9** | **1,583 MB** | 1,304 MB | **首选推荐** |
| `Q8_0` · CPU-8T | 774.24 MB | 3,663.8 | — | 49.7 | — | 1,065 MB | 1,311 MB | 无独显推荐 |
| `Q4_K_M` · GPU (`ngl=99`) | 509.94 MB | 17,094.0 | 16,892.2 | 310.1 | 312.7 | 1,319 MB | 1,048 MB | **不建议主部署** |
| `Q4_K_M` · CPU-8T | 509.94 MB | 4,072.5 | — | 70.4 | — | 1,003 MB | 1,054 MB | 仅极低内存兜底 |

### 为什么不推荐 `Q4_K_M` 作为主部署？

在真实端到端 PDF 与抽样基准（全部 `L1_strict`）上，`Q4_K_M` 仅省下 **~264 MB** 体积/显存，但出现明显 4-bit 量化退化：

| 测试样本（GPU） | **`Q8_0` GGUF** | `Q4_K_M` GGUF |
|---|---:|---:|
| `true-double-digital.pdf`（双栏真实 PDF） | **检出 8 题**（1.58 s） | **误判 `[]`（0 题）** |
| `unseen_0000`（`prefix_bracket` 样本） | **Ans Acc 100.0%**（7.98 s） | **Ans Acc 54.6%** |
| `real_ocr_0000`（真实 OCR 整卷） | **Ans Acc 100.0%**（7.20 s） | **Ans Acc 80.0%** |
| `digital.pdf` / `long-6.pdf` | 8 题 / 0 题 | 8 题 / 0 题 |

![GGUF 部署性能与精度选型](../assets/fig6_gguf_deploy_perf.png)

---

## 2. 统一推理契约（所有引擎通用）

1. **原样 `SYSTEM_PROMPT`**：必须使用 [`deploy/Modelfile.Q8_0`](../deploy/Modelfile.Q8_0) 中的 610 字系统提示词；
2. **显式关闭 thinking**：`enable_thinking=False`（`llama.cpp` 传 `--reasoning-budget 0` 或使用内置模板）；
3. **确定性解码**：`temperature=0`、`top_p=1`；
4. **上下文长度**：`8192` token。

---

## 3. 四种部署方式

### 方式 A：`llama.cpp`（推荐，本仓库提供一键脚本）

```bash
# Linux / macOS
bash deploy/start_llama_server.sh --model ./ke-parser-v3-qwen35-0.8b-Q8_0.gguf

# Windows PowerShell
.\deploy\start_llama_server.ps1 -ModelPath .\ke-parser-v3-qwen35-0.8b-Q8_0.gguf
```

启动后即可直接用仓库自带的**纯标准库**脚本调用（含 `L1–L4` 容错与 Schema 校验）：

```bash
python examples/infer_openai_compatible.py --input examples/sample_exam.txt --pretty
python examples/infer_openai_compatible.py --input examples/sample_negative.txt
```

### 方式 B：Ollama（一条命令导入）

```bash
cp deploy/Modelfile.Q8_0 ./ke-parser-v3/
cd ./ke-parser-v3
ollama create ke-parser-v3 -f Modelfile.Q8_0
ollama list
```

### 方式 C：Transformers（bf16 `model.safetensors`）

请从 [Hugging Face](https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b) 或 [ModelScope](https://www.modelscope.cn/models/yaoxuexia/ke-parser-v3-qwen35-0.8b) 下载完整权重，使用 `transformers>=5.0` 的 `AutoModelForImageTextToText` 加载，调用 `apply_chat_template(..., enable_thinking=False)`（完整代码见 [`docs/MODEL_CARD_ZH.md`](MODEL_CARD_ZH.md) 第 8.4 节）。

### 方式 D：vLLM（OpenAI 兼容高并发服务）

适用于多卡/服务器批处理部署，启动时开启 OpenAI 兼容端点并使用 `examples/infer_openai_compatible.py --base-url http://<host>:<port>/v1` 调用。

---

## 4. 生产集成最佳实践

- **务必启用 L1–L4 四级 JSON 容错链**（已内置于 [`examples/infer_openai_compatible.py`](../examples/infer_openai_compatible.py)）：严格解析 → 剥离代码围栏 → 修复非法 LaTeX 反斜杠 → 截断数组抢救（注意仅对顶层对象扫描，避免被对象内部 `"sub_questions": []` 过早截断）。
- **区分合法 `[]` 与解析失败**：非试题页返回 `[]` 是正确的拒识信号，不应触发报错重试。
- **长卷分窗与跨窗去重**：超过单窗预算的多页 PDF 建议按页重叠切窗（如步长 2、重叠 1 页），仅在**共享重叠页的跨窗口之间**按归一化题干去重，避免误删同一窗口内题干相同、选项/题号不同的题目。

## 5. 下载后 SHA256 校验

```bash
# Linux / macOS
sha256sum -c deploy/SHA256SUMS.txt

# Windows PowerShell
Get-FileHash .\ke-parser-v3-qwen35-0.8b-Q8_0.gguf -Algorithm SHA256
```

清单文件见 [`deploy/SHA256SUMS.txt`](../deploy/SHA256SUMS.txt)。
