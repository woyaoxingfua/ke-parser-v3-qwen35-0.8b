# Contributing Guide / 贡献指南

感谢你关注 **KE-Parser v3**！无论是提交脱敏后的解析坏例、改进文档、优化跨平台部署脚本，还是补充单元测试，都非常欢迎。

## 1. 最欢迎的贡献类型

1. **解析坏例（Badcase）反馈**：使用 [`Badcase Report` 模板](.github/ISSUE_TEMPLATE/badcase_report.yml) 提交**脱敏后的最小合成文本片段**、模型输出与期望输出。
2. **文档与示例完善**：修正错别字、补充新推理引擎（如 LM Studio / SGLang）接入示例。
3. **跨平台部署与容错改进**：增强 `deploy/start_llama_server.{sh,ps1}`、`examples/infer_openai_compatible.py` 的兼容性和 `L1–L4` 修复准确率。
4. **单元测试**：为 `tests/` 或 `scripts/v3/test_reward_v3.py` 补充边界用例。

## 2. 本地验证命令（与 CI 一致）

提交 Pull Request 前，请在仓库根目录跑通以下零 GPU 检查：

```bash
# 1. Python 语法检查
python -m py_compile examples/*.py tests/*.py scripts/v2/*.py scripts/v3/*.py

# 2. Shell 启动脚本语法检查
bash -n deploy/start_llama_server.sh

# 3. 奖励函数单元测试（10 项）
python scripts/v3/test_reward_v3.py

# 4. 推理容错解析与 Schema 校验单元测试
python -m unittest discover -s tests -v
```

## 3. 提交规范与合规红线

- **严禁提交**任何大体积模型权重（`*.gguf`、`*.safetensors`、`*.bin`、`*.pt`）进入 Git 历史。
- **严禁提交** API Key、Access Token、私钥或开发机个人绝对路径。
- **严禁提交**含有隐私信息或版权受限的真实试卷全文、扫描 PDF 或截图——所有示例与测试数据必须为脱敏/合成内容。
- 涉及 `examples/infer_openai_compatible.py` 的 `SYSTEM_PROMPT` 改动须保持与 `deploy/Modelfile.Q8_0` 逐字一致，否则会破坏训练/推理契约且 CI 会失败。
- 请保持单次 PR 聚焦于一个主题，附带简洁的修改说明与测试结果。
