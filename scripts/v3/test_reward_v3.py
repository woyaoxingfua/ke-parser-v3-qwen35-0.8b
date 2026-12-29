"""reward_v3.py 单元测试。直接运行: python test_reward_v3.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from reward_v3 import (  # noqa: E402
    ke_rlvr_reward_func,
    parse_json_array_for_reward,
    score_single_completion,
)

FAILURES = 0


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _make_gold() -> list[dict]:
    """4 题混合题型 gold（2 道选择题 + 判断题 + 填空题）。"""
    return [
        {
            "type": "single_choice",
            "stem": "下列关于函数单调性的说法中正确的是哪一个选项",
            "options": {
                "A": "在定义域内单调递增",
                "B": "在定义域内单调递减",
                "C": "恒为常数函数",
                "D": "无法确定单调性",
            },
            "answer": "A",
        },
        {
            "type": "multi_choice",
            "stem": "下列各数中属于无理数的有哪些选项",
            "options": {"A": "√2", "B": "0.5", "C": "π", "D": "1/3"},
            "answer": "AC",
        },
        {
            "type": "true_false",
            "stem": "两个全等三角形的面积一定相等",
            "options": {},
            "answer": "对",
        },
        {
            "type": "fill_blank",
            "stem": "计算二分之一加四分之一的最终结果",
            "options": {},
            "answer": "3/4",
        },
    ]


# ----------------------------------------------------------------------
# 1. 正样本完美输出
# ----------------------------------------------------------------------
def test_01_perfect_positive():
    gold = _make_gold()
    gold_json = _dumps(gold)
    out = score_single_completion(gold_json, gold_json, is_negative=False)
    assert out["score"] == 1.0, out
    assert out["level"] == "strict", out
    assert out["is_negative"] is False, out
    assert out["r_json"] == 1.0 and out["r_clean"] == 1.0, out
    assert out["p_halluc"] == 0.0, out
    assert out["f1"] == 1.0, out
    assert out["type_acc"] == 1.0, out
    assert out["opts_acc"] == 1.0, out
    assert out["ans_acc"] == 1.0, out


# ----------------------------------------------------------------------
# 2. Markdown 围栏 / <think> 惩罚
# ----------------------------------------------------------------------
def test_02_fence_or_think_penalized():
    gold = _make_gold()
    gold_json = _dumps(gold)

    fenced = "```json\n" + gold_json + "\n```"
    out_f = score_single_completion(fenced, gold_json, is_negative=False)
    assert out_f["level"] == "tolerant", out_f
    assert out_f["r_clean"] == 0.0, out_f
    assert out_f["score"] < 0.80, out_f
    assert out_f["f1"] == 1.0, out_f

    thought = "<think\n我先分析题目结构再作答。\n</think\n" + gold_json
    out_t = score_single_completion(thought, gold_json, is_negative=False)
    assert out_t["level"] == "tolerant", out_t
    assert out_t["r_clean"] == 0.0, out_t
    assert out_t["score"] < 0.80, out_t
    assert out_t["f1"] == 1.0, out_t


# ----------------------------------------------------------------------
# 3. 未转义 LaTeX 反斜杠：strict 失败、tolerant 成功
# ----------------------------------------------------------------------
def test_03_unescaped_latex_backslash():
    # 注："\frac" 里的 "\f" 是合法 JSON 转义（form feed），严格解析并不会失败；
    #     这里用 "\sqrt" 真正触发 strict 失败、tolerant 修复成功。
    gold = [
        {
            "type": "fill_blank",
            "stem": "化简二次根式并写出最终结果",
            "options": {},
            "answer": r"\sqrt{2}",
        }
    ]
    gold_json = _dumps(gold)
    bad_json = gold_json.replace("\\\\sqrt", "\\sqrt")
    assert bad_json != gold_json, "测试构造失败：未替换出单反斜杠"

    assert parse_json_array_for_reward(gold_json)[1] == "strict"

    strict_failed = False
    try:
        json.loads(bad_json)
    except Exception:
        strict_failed = True
    assert strict_failed, "bad_json 应导致严格 JSON 解析失败"

    arr, lvl = parse_json_array_for_reward(bad_json)
    assert lvl == "tolerant" and len(arr) == 1, (lvl, arr)

    good_sc = score_single_completion(gold_json, gold_json, is_negative=False)
    bad_sc = score_single_completion(bad_json, gold_json, is_negative=False)
    assert good_sc["score"] == 1.0, good_sc
    assert bad_sc["level"] == "tolerant", bad_sc
    assert good_sc["score"] - bad_sc["score"] >= 0.18, (good_sc, bad_sc)


# ----------------------------------------------------------------------
# 4. JSON 截断彻底损坏
# ----------------------------------------------------------------------
def test_04_truncated_json():
    gold_json = _dumps(_make_gold())
    truncated = gold_json[: max(1, len(gold_json) // 2)]
    arr, lvl = parse_json_array_for_reward(truncated)
    assert lvl == "failed" and arr == [], (lvl, arr)

    out = score_single_completion(truncated, gold_json, is_negative=False)
    assert out["score"] == -1.2, out
    assert out["level"] == "failed", out


# ----------------------------------------------------------------------
# 5. 题干残留题首答案标记 -> r_clean == 0.0
# ----------------------------------------------------------------------
def test_05_residual_answer_marker():
    gold = [
        {
            "type": "single_choice",
            "stem": "下列关于函数单调性的说法中正确的是哪一个选项",
            "options": {"A": "递增", "B": "递减", "C": "常数", "D": "不确定"},
            "answer": "A",
        },
        {
            "type": "single_choice",
            "stem": "下列各组数中互为相反数的一组是哪一个选项",
            "options": {"A": "2和-2", "B": "2和1/2", "C": "-2和-1/2", "D": "2和4"},
            "answer": "A",
        },
    ]
    gold_json = _dumps(gold)
    for prefix in ("（答：A）", "[Ans:A]"):
        pred = json.loads(gold_json)
        for q in pred:
            q["stem"] = prefix + q["stem"]
        out = score_single_completion(_dumps(pred), gold_json, is_negative=False)
        assert out["r_clean"] == 0.0, (prefix, out)
        assert out["score"] < 1.0, (prefix, out)


# ----------------------------------------------------------------------
# 6. 正样本漏答 50%
# ----------------------------------------------------------------------
def test_06_missing_half():
    gold = _make_gold()
    gold_json = _dumps(gold)
    half = gold[: len(gold) // 2]

    full_sc = score_single_completion(gold_json, gold_json, is_negative=False)
    half_sc = score_single_completion(_dumps(half), gold_json, is_negative=False)
    assert full_sc["score"] == 1.0, full_sc
    assert half_sc["f1"] < 1.0, half_sc
    assert half_sc["score"] < full_sc["score"] - 0.15, (half_sc, full_sc)


# ----------------------------------------------------------------------
# 7. 无答案题编造答案（幻觉）扣分
# ----------------------------------------------------------------------
def test_07_no_answer_hallucination():
    gold = [
        {"type": "fill_blank", "stem": "计算三加五的结果是多少", "options": {}, "answer": "8"},
        {"type": "short_answer", "stem": "简述牛顿第一定律的基本内容", "options": {}, "answer": ""},
    ]
    gold_json = _dumps(gold)

    honest = json.loads(gold_json)
    honest_sc = score_single_completion(_dumps(honest), gold_json, is_negative=False)

    halluc = json.loads(gold_json)
    halluc[1]["answer"] = "物体在不受外力作用时保持静止或匀速直线运动状态"
    halluc_sc = score_single_completion(_dumps(halluc), gold_json, is_negative=False)

    assert honest_sc["score"] == 1.0, honest_sc
    assert honest_sc["p_halluc"] == 0.0, honest_sc
    assert halluc_sc["p_halluc"] > 0.0, halluc_sc
    assert halluc_sc["halluc_rate"] == 1.0, halluc_sc
    assert halluc_sc["score"] < honest_sc["score"] - 0.5, (halluc_sc, honest_sc)


# ----------------------------------------------------------------------
# 8. 负样本分支
# ----------------------------------------------------------------------
def test_08_negative_cases():
    neg_gold = "[]"

    sc = score_single_completion("[]", neg_gold, is_negative=True)
    assert sc["score"] == 1.0, sc
    assert sc["level"] == "strict" and sc["is_negative"] is True, sc

    sc_ws = score_single_completion("  []\n", neg_gold, is_negative=True)
    assert sc_ws["score"] == 1.0, sc_ws

    sc_fence = score_single_completion("```json\n[]\n```", neg_gold, is_negative=True)
    assert sc_fence["score"] == 0.3, sc_fence
    assert sc_fence["level"] == "tolerant", sc_fence

    non_empty = _dumps(_make_gold()[:1])
    sc_fp = score_single_completion(non_empty, neg_gold, is_negative=True)
    assert sc_fp["score"] == -1.5, sc_fp

    broken = '[{"stem": "未闭合'
    sc_bad = score_single_completion(broken, neg_gold, is_negative=True)
    assert sc_bad["score"] == -1.2, sc_bad
    assert sc_bad["level"] == "failed", sc_bad

    # 空 gold 自动推断为负样本
    sc_auto = score_single_completion("[]", "[]")
    assert sc_auto["score"] == 1.0 and sc_auto["is_negative"] is True, sc_auto


# ----------------------------------------------------------------------
# 9. 批量调用 ke_rlvr_reward_func
# ----------------------------------------------------------------------
def test_09_batch_api():
    gold_pos = _make_gold()
    gold_pos_json = _dumps(gold_pos)

    completions = [
        gold_pos_json,  # 0: str 正样本完美 -> 1.0
        "[]",  # 1: str 负样本严格 -> 1.0
        "```json\n[]\n```",  # 2: str 负样本围栏 -> 0.3
        [
            {"role": "user", "content": "请解析这张试卷"},
            {"role": "assistant", "content": gold_pos_json},
        ],  # 3: 消息列表 正样本完美 -> 1.0
        [{"role": "assistant", "content": _dumps(gold_pos[:1])}],  # 4: 消息列表 负样本误报 -> -1.5
    ]
    gold_batch = [gold_pos_json, "[]", "[]", gold_pos_json, "[]"]
    neg_batch = [False, True, True, False, True]

    rewards = ke_rlvr_reward_func(
        completions,
        gold_json=gold_batch,
        is_negative=neg_batch,
        prompts=["p"] * 5,  # 模拟 GRPOTrainer 传入的额外列
        completion_ids=[[1, 2]] * 5,
    )
    expected = [
        score_single_completion(c, g, n)["score"]
        for c, g, n in zip(completions, gold_batch, neg_batch)
    ]
    assert rewards == expected, (rewards, expected)
    assert rewards == [1.0, 1.0, 0.3, 1.0, -1.5], rewards
    assert len(rewards) == len(completions)
    assert all(isinstance(r, float) for r in rewards)

    # 标量参数
    scalar_rewards = ke_rlvr_reward_func(["[]", "```json\n[]\n```"], gold_json="[]", is_negative=True)
    assert scalar_rewards == [1.0, 0.3], scalar_rewards

    # is_negative 省略时按 gold 自动推断
    auto_rewards = ke_rlvr_reward_func([gold_pos_json, "[]"], gold_json=[gold_pos_json, "[]"])
    assert auto_rewards == [1.0, 1.0], auto_rewards

    # 异常/None 输入不崩溃，返回 -1.2
    bad_rewards = ke_rlvr_reward_func([None], gold_json=gold_pos_json, is_negative=False)
    assert bad_rewards == [-1.2], bad_rewards


# ----------------------------------------------------------------------
# 10. v3/ds/v3_grpo_pool.jsonl 前 10 条自测
# ----------------------------------------------------------------------
def _pool_gold_str(row: dict) -> str:
    for key in ("gold_json", "gold", "gold_answer"):
        if key in row and row[key] is not None:
            v = row[key]
            if isinstance(v, (list, dict)):
                return _dumps(v)
            return str(v)
    if isinstance(row.get("messages"), list) and row["messages"]:
        last = row["messages"][-1]
        v = last.get("content", "") if isinstance(last, dict) else str(last)
        return _dumps(v) if isinstance(v, (list, dict)) else str(v)
    raise AssertionError(f"无法从行中提取 gold_json：keys={list(row.keys())}")


def test_10_pool_samples():
    pool = HERE.parent / "ds" / "v3_grpo_pool.jsonl"
    if not pool.exists():
        print(f"  (skip: {pool} 不存在)")
        return

    rows: list[dict] = []
    with pool.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= 10:
                break
    assert rows, "v3_grpo_pool.jsonl 存在但为空"

    for idx, row in enumerate(rows):
        gold_str = _pool_gold_str(row)
        neg = row.get("is_negative")
        out = score_single_completion(gold_str, gold_str, is_negative=neg)
        assert out["score"] == 1.0, f"pool row {idx} score={out}"
    print(f"  checked {len(rows)} pool rows")


TESTS = [
    ("01 正样本完美输出 -> 1.0", test_01_perfect_positive),
    ("02 围栏/think 降分 (<0.80)", test_02_fence_or_think_penalized),
    ("03 未转义 LaTeX 反斜杠 strict/tolerant 差值 >= 0.18", test_03_unescaped_latex_backslash),
    ("04 JSON 截断 -> -1.2", test_04_truncated_json),
    ("05 题干残留答案标记 -> r_clean == 0", test_05_residual_answer_marker),
    ("06 漏答 50% 明显降分", test_06_missing_half),
    ("07 无答案题编造答案幻觉扣分", test_07_no_answer_hallucination),
    ("08 负样本分支 1.0 / 0.3 / -1.5 / -1.2", test_08_negative_cases),
    ("09 批量接口 str / 消息列表兼容", test_09_batch_api),
    ("10 v3_grpo_pool 前 10 条 gold 自测 == 1.0", test_10_pool_samples),
]


def run_test(name: str, fn) -> None:
    global FAILURES
    try:
        fn()
    except AssertionError as exc:
        FAILURES += 1
        print(f"[FAIL] {name}: {exc}")
    except Exception as exc:  # pragma: no cover
        FAILURES += 1
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
    else:
        print(f"[PASS] {name}")


def main() -> None:
    for name, fn in TESTS:
        run_test(name, fn)
    print("-" * 64)
    if FAILURES:
        print(f"[FAIL] {FAILURES} test(s) failed")
        sys.exit(1)
    print("[PASS] All tests passed")


if __name__ == "__main__":
    main()
