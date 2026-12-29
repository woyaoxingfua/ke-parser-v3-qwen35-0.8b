"""KE-Parser v3 推理示例与四级 JSON 容错解析单元测试（仅依赖 Python 标准库）。"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
DEPLOY_DIR = REPO_ROOT / "deploy"

if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

import infer_openai_compatible as mod  # noqa: E402


def _make_sample_item(**overrides):
    item = {
        "no": 1,
        "type": "single_choice",
        "stem": "示例题干？",
        "options": {"A": "选项A", "B": "选项B"},
        "sub_questions": [],
        "answer": "A",
        "explanation": "示例解析",
    }
    item.update(overrides)
    return item


class TestPromptContract(unittest.TestCase):
    """确保推理脚本加载的提示词与 Fallback 提示词同 Modelfile.Q8_0 逐字一致。"""

    def test_system_prompt_matches_modelfile_verbatim(self):
        mf_text = (DEPLOY_DIR / "Modelfile.Q8_0").read_text(encoding="utf-8")
        match = re.search(r'SYSTEM\s+"""(.*?)"""', mf_text, re.S)
        self.assertIsNotNone(match, "Modelfile.Q8_0 中未找到 SYSTEM 块")
        expected = match.group(1).strip()

        loaded, source = mod.load_system_prompt()
        self.assertEqual(source, "modelfile")
        self.assertEqual(loaded.strip(), expected)
        self.assertEqual(mod.FALLBACK_SYSTEM_PROMPT.strip(), expected)


class TestJsonRepairLevels(unittest.TestCase):
    """覆盖 L1_strict / L2_fence / L3_latex / L4_truncated 全部分支及异常边界。"""

    def test_l1_strict_valid_array(self):
        raw = json.dumps([_make_sample_item()], ensure_ascii=False)
        items, level = mod.parse_json_array_l4(raw)
        self.assertEqual(level, "L1_strict")
        self.assertEqual(len(items), 1)
        self.assertEqual(mod.validate_items(items), [])

    def test_l1_strict_negative_empty_array(self):
        items, level = mod.parse_json_array_l4("[]")
        self.assertEqual(level, "L1_strict")
        self.assertEqual(items, [])
        self.assertEqual(mod.validate_items(items), [])

    def test_l2_fence_and_surrounding_prose(self):
        body = json.dumps([_make_sample_item()], ensure_ascii=False)
        raw = f"以下是解析结果：\n```json\n{body}\n```\n完成。"
        items, level = mod.parse_json_array_l4(raw)
        self.assertEqual(level, "L2_fence")
        self.assertEqual(len(items), 1)
        self.assertEqual(mod.validate_items(items), [])

    def test_l3_latex_unescaped_backslashes(self):
        body = json.dumps([_make_sample_item()], ensure_ascii=False)
        raw = body.replace("示例题干？", r"求 \alpha + \sum_{i=1}^n x_i")
        items, level = mod.parse_json_array_l4(raw)
        self.assertEqual(level, "L3_latex")
        self.assertEqual(len(items), 1)
        self.assertIn("alpha", items[0]["stem"])
        self.assertEqual(mod.validate_items(items), [])

    def test_l4_truncated_with_inner_empty_list(self):
        # 关键回归：对象内部含 "sub_questions": [] 时，L4 必须从首个 '[' 保留至末尾
        body = json.dumps([_make_sample_item()], ensure_ascii=False)
        raw = body[:-1] + ', {"no": 2, "type": "fill_blank", "stem": "被截断'
        items, level = mod.parse_json_array_l4(raw)
        self.assertEqual(level, "L4_truncated")
        self.assertEqual(len(items), 1)
        self.assertEqual(mod.validate_items(items), [])

    def test_l4_truncated_with_unescaped_latex(self):
        body = json.dumps([_make_sample_item()], ensure_ascii=False)
        raw = (
            body.replace("示例题干？", r"计算 \beta")[:-1]
            + ', {"no": 2, "stem": "半截'
        )
        items, level = mod.parse_json_array_l4(raw)
        self.assertEqual(level, "L4_truncated")
        self.assertEqual(len(items), 1)
        self.assertEqual(mod.validate_items(items), [])

    def test_unparseable_raises_value_error(self):
        with self.assertRaises(ValueError):
            mod.parse_json_array_l4("这不是 JSON 输出")


class TestSchemaAndExamples(unittest.TestCase):
    """校验 validate_items 报错逻辑及仓库内置示例 JSON / Schema。"""

    def test_validate_items_catches_invalid_records(self):
        missing = _make_sample_item()
        del missing["explanation"]
        self.assertTrue(any("explanation" in e for e in mod.validate_items([missing])))

        bad_type = _make_sample_item(type="essay")
        self.assertTrue(any("type" in e for e in mod.validate_items([bad_type])))

        bad_opts = _make_sample_item(options=["A", "B"])
        self.assertTrue(any("options" in e for e in mod.validate_items([bad_opts])))

    def test_schema_matches_constants(self):
        schema = json.loads((EXAMPLES_DIR / "schema.json").read_text(encoding="utf-8"))
        item_schema = schema["items"]
        self.assertEqual(set(item_schema["required"]), set(mod.REQUIRED_KEYS))
        self.assertEqual(
            set(item_schema["properties"]["type"]["enum"]),
            set(mod.ALLOWED_TYPES),
        )
        self.assertEqual(
            set(item_schema["properties"]["sub_questions"]["items"]["required"]),
            set(mod.SUB_REQUIRED_KEYS),
        )

    def test_bundled_example_outputs(self):
        exam = json.loads(
            (EXAMPLES_DIR / "sample_exam_output.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(exam), 3)
        self.assertEqual(mod.validate_items(exam), [])

        neg = json.loads(
            (EXAMPLES_DIR / "sample_negative_output.json").read_text(encoding="utf-8")
        )
        self.assertEqual(neg, [])
        self.assertEqual(mod.validate_items(neg), [])


if __name__ == "__main__":
    unittest.main()
