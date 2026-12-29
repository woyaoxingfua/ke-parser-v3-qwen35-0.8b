"""v3 多目标规则奖励模块（RLVR），供 trl.GRPOTrainer 的 reward_funcs 直接调用。

纯 Python 标准库实现（不依赖 torch / v2 目录），评测口径与 v2/scripts/eval_v2.py 对齐：
  - 题干相似度阈值 0.72 贪心一对一匹配
  - single_choice / multi_choice / true_false 答案归一化与精确匹配
  - 主观题答案用 SequenceMatcher 连续相似度
  - 无答案题编造答案计为幻觉并扣分
  - JSON 解析分 strict / tolerant / failed 三级（严格 JSON 优先拿满分）
"""
from __future__ import annotations

import difflib
import json
import re
from typing import Any

__all__ = [
    "norm",
    "sim",
    "parse_json_array_for_reward",
    "score_single_completion",
    "ke_rlvr_reward_func",
]

_ANSWER_MARKER_RE = re.compile(
    r"^\s*(?:（答[:：]|[（(]答案[:：]|\[Ans:|<答[:：]|★[A-H对错]|【(?:答案|正确答案|标准答案)】)"
)
_FENCE_LINE_RE = re.compile(r"(?m)^\s*```")


def norm(s: Any) -> str:
    return re.sub(r"[\W_]+", "", str(s or "")).lower()


def sim(x: Any, y: Any) -> float:
    return difflib.SequenceMatcher(None, norm(x), norm(y)).ratio()


def _norm_ans_for_type(qtype: str, ans: Any) -> str:
    """与 eval_v2.py 完全一致的答案归一化。"""
    s = str(ans or "").strip()
    if not s:
        return ""
    if qtype == "single_choice":
        m = re.sub(r"[^A-H]", "", s.upper())
        return m[0] if m else ""
    if qtype == "multi_choice":
        return "".join(sorted(set(re.sub(r"[^A-H]", "", s.upper()))))
    if qtype == "true_false":
        low = s.lower()
        if low in ("true", "t", "对", "正确", "√", "yes", "1"):
            return "对"
        if low in ("false", "f", "错", "错误", "×", "x", "no", "0"):
            return "错"
        return s
    return s


def _has_think(text: str) -> bool:
    low = text.lower()
    return "<think" in low or "</think" in low


def _has_markdown_fence(text: str) -> bool:
    """检测输出是否被 Markdown 代码围栏包裹。

    注意：编码题题干本身可能在 JSON 字符串里包含 ```，且位于某一行中间；
    因此优先按“行首 ```”或整体首尾 ``` 判断，避免误伤严格合法 JSON。
    """
    stripped = text.strip()
    if stripped.startswith("```") or stripped.endswith("```"):
        return True
    return bool(_FENCE_LINE_RE.search(text))


def parse_json_array_for_reward(raw: Any) -> tuple[list[dict[str, Any]], str]:
    """三级 JSON 数组解析，返回 (arr, level)。

    level:
      - "strict": 原始输出（仅允许首尾空白）严格 json.loads 成功且为 list。
                  不剥离 Markdown 围栏，不容忍裸控制字符 / 未转义反斜杠。
      - "tolerant": 剥离首尾 Markdown 围栏 -> 提取 [...] -> strict=False
                    -> 修复未转义 LaTeX 反斜杠后 strict=False。
      - "failed": 彻底解析失败，返回 ([], "failed")。
    """
    txt = str(raw or "").strip()

    # ---- strict ----
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return obj, "strict"
    except Exception:
        pass

    if not txt:
        return [], "failed"

    # ---- tolerant ----
    t = txt
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t).strip()
    if not t:
        return [], "failed"

    cand = t
    m = re.search(r"\[[\s\S]*\]", t)
    if m:
        cand = m.group(0)

    try:
        obj = json.loads(cand, strict=False)
        if isinstance(obj, list):
            return obj, "tolerant"
    except Exception:
        pass

    repaired = re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", cand)
    try:
        obj = json.loads(repaired, strict=False)
        if isinstance(obj, list):
            return obj, "tolerant"
    except Exception:
        pass

    return [], "failed"


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                t = part.get("text")
                if t is None:
                    t = part.get("content")
                if t is not None:
                    parts.append(str(t))
        return "".join(parts)
    return str(content)


def _extract_completion_text(completion: Any) -> str:
    """兼容 str 与 [{"role": "assistant", "content": "..."}] 两种 completion 形态。"""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        if not completion:
            return ""
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return _content_to_text(last.get("content"))
        if isinstance(last, str):
            return last
        return _content_to_text(last)
    if isinstance(completion, dict):
        if "content" in completion:
            return _content_to_text(completion.get("content"))
        return json.dumps(completion, ensure_ascii=False)
    return "" if completion is None else str(completion)


def _to_bool(v: Any) -> bool | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes", "y", "t"):
            return True
        if s in ("false", "0", "no", "n", "f", ""):
            return False
        return True
    if hasattr(v, "item"):
        try:
            return _to_bool(v.item())
        except Exception:
            pass
    return bool(v)


def _parse_gold(gold_json: Any) -> tuple[list[Any] | None, bool]:
    if isinstance(gold_json, list):
        return gold_json, True
    if isinstance(gold_json, tuple):
        return list(gold_json), True
    if isinstance(gold_json, str):
        try:
            obj = json.loads(gold_json)
            if isinstance(obj, list):
                return obj, True
        except Exception:
            pass
        return None, False
    return None, False


def _result(
    score: float,
    level: str,
    is_negative: bool,
    *,
    f1: float = 0.0,
    type_acc: float = 0.0,
    opts_acc: float = 0.0,
    ans_acc: float = 0.0,
    halluc_rate: float = 0.0,
    r_json: float = 0.0,
    r_struct: float = 0.0,
    r_ans: float = 0.0,
    r_clean: float = 0.0,
    p_halluc: float = 0.0,
) -> dict[str, Any]:
    return {
        "score": round(float(score), 4),
        "level": level,
        "is_negative": bool(is_negative),
        "f1": float(f1),
        "type_acc": float(type_acc),
        "opts_acc": float(opts_acc),
        "ans_acc": float(ans_acc),
        "halluc_rate": float(halluc_rate),
        "r_json": float(r_json),
        "r_struct": float(r_struct),
        "r_ans": float(r_ans),
        "r_clean": float(r_clean),
        "p_halluc": float(p_halluc),
    }


def _is_clean(text: str, pred: list[dict[str, Any]], has_think: bool) -> bool:
    if has_think:
        return False
    if _has_markdown_fence(text):
        return False
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return False
    for p in pred:
        stem = p.get("stem", "") if isinstance(p, dict) else ""
        if _ANSWER_MARKER_RE.search(str(stem or "")):
            return False
    return True


def score_single_completion(
    completion: Any, gold_json: Any, is_negative: Any = False
) -> dict[str, Any]:
    """对单条 completion 计算多目标规则奖励，返回指标字典。"""
    text = _extract_completion_text(completion)
    has_think = _has_think(text)
    pred_raw, level = parse_json_array_for_reward(text)

    gold, gold_ok = _parse_gold(gold_json)

    # 解析 is_negative：显式传入优先；None 时按 gold 是否为空自动推断；
    # gold 为空数组时强制走负样本分支（与 eval_v2 的 is_negative = len(gold)==0 一致）。
    neg_flag = _to_bool(is_negative)
    if neg_flag is None:
        neg_flag = bool(gold_ok and len(gold or []) == 0)
    if gold_ok and len(gold or []) == 0:
        neg_flag = True

    # ---------------- 负样本分支 ----------------
    if neg_flag:
        r_json_neg = 1.0 if level == "strict" else (0.2 if level == "tolerant" else 0.0)
        if len(pred_raw) > 0:
            # 误报非空数组，FPR 重罚
            return _result(-1.5, level, True, r_json=r_json_neg)
        if level == "strict":
            return _result(1.0, level, True, r_json=1.0)
        if level == "tolerant":
            return _result(0.3, level, True, r_json=0.2)
        return _result(-1.2, "failed", True, r_json=0.0)

    # ---------------- 正样本分支 ----------------
    if level == "failed" or not gold_ok or not gold:
        return _result(-1.2, level, False)

    pred = [p for p in pred_raw if isinstance(p, dict)]
    r_json = 1.0 if level == "strict" else 0.2
    r_clean = 1.0 if _is_clean(text, pred, has_think) else 0.0

    used: set[int] = set()
    matched = 0
    type_ok = 0
    choice_gold = 0
    opts_ok = 0
    ans_gold = 0
    ans_ok_sum = 0.0
    noans_gold = 0
    halluc_cnt = 0

    for g in gold:
        if not isinstance(g, dict):
            g = {}
        gt = str(g.get("type", "") or "unknown")
        if gt in ("single_choice", "multi_choice"):
            choice_gold += 1

        g_ans = _norm_ans_for_type(gt, g.get("answer", ""))
        if g_ans:
            ans_gold += 1
        else:
            noans_gold += 1

        # 题干匹配：阈值 >= 0.72，贪心一对一
        best_s, best_j = 0.0, None
        for j, p in enumerate(pred):
            if j in used:
                continue
            s = sim(g.get("stem", ""), p.get("stem", ""))
            if s > best_s:
                best_s, best_j = s, j

        if best_j is not None and best_s >= 0.72:
            used.add(best_j)
            p = pred[best_j]
            matched += 1

            pt = str(p.get("type", "") or "")
            if pt == gt:
                type_ok += 1

            # 选项全对
            if gt in ("single_choice", "multi_choice"):
                go = g.get("options", {}) or {}
                po = p.get("options", {}) or {}
                if not isinstance(go, dict):
                    go = {}
                if not isinstance(po, dict):
                    po = {}
                if go and all(norm(go.get(k)) == norm(po.get(k)) for k in go):
                    opts_ok += 1

            # 答案评测 & 幻觉检测
            p_ans = _norm_ans_for_type(gt, p.get("answer", ""))
            if g_ans:
                if gt in ("single_choice", "multi_choice", "true_false"):
                    ok = int(g_ans == p_ans)
                    a_sim = 1.0 if ok else 0.0
                else:
                    a_sim = sim(g_ans, p_ans)
                    ok = int(a_sim >= 0.80)
                ans_ok_sum += a_sim
            else:
                if p_ans:
                    halluc_cnt += 1

    f1 = 2.0 * matched / max(len(gold) + len(pred_raw), 1)
    type_acc = type_ok / matched if matched > 0 else 0.0
    opts_acc = opts_ok / choice_gold if choice_gold > 0 else 0.0

    if choice_gold > 0:
        r_struct = 0.50 * f1 + 0.25 * type_acc + 0.25 * opts_acc
    else:
        r_struct = 0.75 * f1 + 0.25 * type_acc

    if ans_gold > 0:
        ans_acc = ans_ok_sum / ans_gold
        r_ans = ans_acc
    else:
        ans_acc = 0.0
        r_ans = 0.0

    halluc_rate = halluc_cnt / max(noans_gold, 1)
    p_halluc = 1.2 * halluc_rate

    if ans_gold > 0:
        score = 0.25 * r_json + 0.35 * r_struct + 0.30 * r_ans + 0.10 * r_clean - p_halluc
    else:
        score = 0.25 * r_json + 0.65 * r_struct + 0.10 * r_clean - p_halluc

    score = max(-1.5, min(1.0, score))
    return _result(
        score,
        level,
        False,
        f1=f1,
        type_acc=type_acc,
        opts_acc=opts_acc,
        ans_acc=ans_acc,
        halluc_rate=halluc_rate,
        r_json=r_json,
        r_struct=r_struct,
        r_ans=r_ans,
        r_clean=r_clean,
        p_halluc=p_halluc,
    )


def _pick_gold(v: Any, i: int, n: int) -> Any:
    """区分“批量 gold 列表”与“单个 gold 文档（list[dict]）”。"""
    if isinstance(v, (list, tuple)):
        if n > 0 and len(v) == n and not any(isinstance(x, dict) for x in v):
            return v[i]
        if n == 1 and len(v) == 1 and not isinstance(v[0], dict):
            return v[0]
    return v


def _pick_scalar(v: Any, i: int, n: int) -> Any:
    if isinstance(v, (list, tuple)):
        if n > 0 and len(v) == n:
            return v[i]
        if len(v) == 1:
            return v[0]
        if n > 0 and i < len(v):
            return v[i]
    return v


def ke_rlvr_reward_func(
    completions: Any,
    gold_json: Any = None,
    is_negative: Any = None,
    **kwargs: Any,
) -> list[float]:
    """GRPOTrainer 兼容的批量奖励函数。

    completions: list[str] 或 list[list[dict]]（对话格式）
    gold_json:   单值或与 completions 等长的列表（每项为 gold JSON 字符串）
    is_negative: 单值或与 completions 等长的列表
    其余 kwargs（prompts / completion_ids 等）自动忽略。
    """
    if completions is None:
        return []
    if isinstance(completions, (str, dict)):
        completions = [completions]
    elif not isinstance(completions, (list, tuple)):
        try:
            completions = list(completions)
        except Exception:
            completions = [completions]

    n = len(completions)

    gold_source = gold_json
    if gold_source is None:
        for key in ("gold", "gold_answer", "ground_truth"):
            if kwargs.get(key) is not None:
                gold_source = kwargs[key]
                break
    if gold_source is None:
        gold_source = "[]"

    rewards: list[float] = []
    for i, completion in enumerate(completions):
        try:
            g = _pick_gold(gold_source, i, n)
            nv = is_negative
            if nv is not None:
                nv = _pick_scalar(nv, i, n)
            out = score_single_completion(completion, g, nv)
            rewards.append(float(out["score"]))
        except Exception:
            rewards.append(-1.2)
    return rewards
