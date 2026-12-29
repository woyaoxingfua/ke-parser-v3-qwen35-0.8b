#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2 解析小模型 (Qwen/Qwen3.5-0.8B) 错题归因与毕业论文图表数据生成。

只读取已有评测 JSON / 数据分片，不修改任何输入文件。输出:
  1. v2/results/v2_error_attribution.json            完整结构化归因报告
  2. v2/results/thesis_charts/main_comparison.csv
  3. v2/results/thesis_charts/per_type_metrics.csv
  4. v2/results/thesis_charts/unseen_answer_breakdown.csv
     v2/results/thesis_charts/unseen_ans_mode_x_type.csv
  5. v2/results/thesis_charts/seen_and_ocr_ans_mode.csv
  6. v2/results/thesis_charts/json_failure_breakdown.csv
  7. v2/results/thesis_charts/real_ocr_opts_breakdown.csv
  8. v2/results/thesis_charts/vl_ablation_comparison.csv
并在终端打印中文摘要。

重要口径说明
------------
* details[k]["idx"] 是原始数据分片 ds/test_*.jsonl 的行索引 (0-indexed)，不是列表位置；
  本脚本一律用 rows[d["idx"]] 关联。
* res_v2_test_*.json 的 details 中没有保存模型原始生成字符串 raw，也没有保存 pred 列表
  (只有数量 pred)。因此 JSON 失败与答案失分的归因，全部基于 details 中的计数/标志位
  与 ds 分片里输入文本、金标 JSON 的元特征 (长度、题数、反斜杠数、$ 数、页数、题型、
  ans_mode 等) 做统计交叉分析；auto_tag 是客观规则生成的特征推断标签，不是对模型输出
  内容的直接读取。脚本中所有推断字段都带有 *_suspect 或 note 说明。
* CSV 全部使用 UTF-8-SIG 编码，指标为 0~1 比率 (除非另有单位说明)。
"""
from __future__ import annotations

import collections
import csv
import datetime
import json
import math
import pathlib
import statistics
import sys
from typing import Any

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
V2_ROOT = SCRIPT_DIR.parent
LAB_ROOT = V2_ROOT.parent
RES_DIR = V2_ROOT / "results"
CHART_DIR = RES_DIR / "thesis_charts"

SPLITS = ("test_seen", "test_unseen", "test_real_ocr", "test_negative")
POS_SPLITS = ("test_seen", "test_unseen", "test_real_ocr")
V1_SPLITS = ("test_seen", "test_unseen")
SPLIT_TO_SUFFIX = {
    "test_seen": "seen",
    "test_unseen": "unseen",
    "test_real_ocr": "real_ocr",
    "test_negative": "negative",
}
ALL_TYPES = (
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "composite",
    "coding",
)
MODE_ORDER = [
    "prefix_bracket",
    "inline_bracket",
    "inline_paren",
    "below",
    "below_exp",
    "partial_answers",
    "tail_table",
    "tail_grouped_exp",
    "tail_by_section",
    "tail_chunk",
    "tail_dash",
    "tail_dot",
    "none",
]
MODE_INDEX = {m: i for i, m in enumerate(MODE_ORDER)}
TABLE_ANS_MODES = ("tail_table", "tail_grouped_exp", "tail_by_section", "tail_chunk")
FOCUS_UNSEEN_MODES = ("prefix_bracket", "tail_table", "tail_grouped_exp")

# auto_tag 主标签优先级 (与用户给出的顺序一致)；同一标签的多标签命中另存 all_tags
AUTO_TAG_PRIORITY = [
    "long_output_truncation_suspect",
    "high_latex_escape_suspect",
    "table_or_grouped_ans",
    "coding_multiline",
    "ocr_noise_corrupt",
    "other",
]
LONG_GOLD_CHARS = 6000
LONG_INPUT_CHARS = 6500
HIGH_BACKSLASHES = 100

POS_ONLY_KEYS = (
    "recall",
    "precision",
    "f1",
    "type_acc",
    "stem_exact",
    "opts_exact",
    "comp_sub_ok",
    "code_ok",
    "ans_acc",
    "halluc_rate",
)


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def load_json(path: pathlib.Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def r4(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return round(v, 4)


def safe_div(a: float, b: float) -> float | None:
    if not b:
        return None
    return a / b


def csv_text(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, bool):
        return 1 if v else 0
    return v


def write_csv(path: pathlib.Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: csv_text(row.get(k)) for k in fieldnames})


def fmt_pct(v: Any, digits: int = 1) -> str:
    if v is None:
        return "-"
    return f"{float(v) * 100:.{digits}f}%"


def fmt_num(v: Any, digits: int = 1) -> str:
    if v is None:
        return "-"
    return f"{float(v):.{digits}f}"


def mode_sort_key(mode: Any) -> tuple[int, int, str]:
    s = str(mode)
    if s in MODE_INDEX:
        return (0, MODE_INDEX[s], "")
    return (1, 0, s)


def type_sort_key(t: Any) -> tuple[int, str]:
    s = str(t)
    if s in ALL_TYPES:
        return (ALL_TYPES.index(s), "")
    return (len(ALL_TYPES), s)


def quantile(values: list[float], q: float) -> float:
    """线性插值分位数，q in [0,1]。"""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return r4(sxy / math.sqrt(sxx * syy))


# ---------------------------------------------------------------------------
# 输入路径
# ---------------------------------------------------------------------------
def v2_result_path(split: str) -> pathlib.Path:
    return RES_DIR / f"res_v2_{split}.json"


def rules_v2_path(split: str) -> pathlib.Path:
    return V2_ROOT / f"res_rules_v2_{SPLIT_TO_SUFFIX[split]}.json"


def v1_model_path(split: str) -> pathlib.Path:
    return LAB_ROOT / f"res_model_{SPLIT_TO_SUFFIX[split]}.json"


def ds_path(split: str) -> pathlib.Path:
    return V2_ROOT / "ds" / f"{split}.jsonl"


def vl_ablation_path() -> pathlib.Path:
    return RES_DIR / "res_vl_ccace.json"


# ---------------------------------------------------------------------------
# 数据分片特征与记录构建
# ---------------------------------------------------------------------------
def extract_row_text(row: dict[str, Any]) -> tuple[str, str]:
    user_txt = ""
    gold_txt = ""
    for m in row.get("messages", []) or []:
        role = m.get("role")
        if role == "user" and not user_txt:
            user_txt = m.get("content", "") or ""
        elif role == "assistant" and not gold_txt:
            gold_txt = m.get("content", "") or ""
    return user_txt, gold_txt


def make_features(row: dict[str, Any]) -> dict[str, Any]:
    user_txt, gold_txt = extract_row_text(row)
    return {
        "input_chars": len(user_txt),
        "gold_chars": len(gold_txt),
        "gold_backslashes": gold_txt.count("\\"),
        "gold_dollars": gold_txt.count("$"),
        # gold_txt 是序列化后的 JSON 文本，字符串内换行表现为两个字符 '\\' + 'n'
        "gold_newline_escapes": gold_txt.count("\\n"),
        "has_code_fence": "```" in gold_txt,
    }


EMPTY_FEATURES = {
    "input_chars": 0,
    "gold_chars": 0,
    "gold_backslashes": 0,
    "gold_dollars": 0,
    "gold_newline_escapes": 0,
    "has_code_fence": False,
}


def build_records(
    v2_res: dict[str, Any], rules_res: dict[str, Any], rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int, int]:
    rules_by_idx: dict[int, dict[str, Any]] = {}
    for rd in rules_res.get("details", []) or []:
        if isinstance(rd.get("idx"), int):
            rules_by_idx[rd["idx"]] = rd

    recs: list[dict[str, Any]] = []
    v2_layout_mismatch = 0
    rules_layout_mismatch = 0

    for d in v2_res.get("details", []) or []:
        idx = d.get("idx")
        valid_idx = isinstance(idx, int) and 0 <= idx < len(rows)
        row = rows[idx] if valid_idx else {}
        ds_layout = ((row.get("meta") or {}).get("layout") or {}) if row else {}
        layout = d.get("layout") or ds_layout or {}
        if ds_layout and layout and layout != ds_layout:
            v2_layout_mismatch += 1
        rd = rules_by_idx.get(idx) if isinstance(idx, int) else None
        if rd is not None and row:
            r_layout = rd.get("layout") or ds_layout or {}
            if ds_layout and r_layout and r_layout != ds_layout:
                rules_layout_mismatch += 1
        feats = dict(EMPTY_FEATURES)
        if row:
            feats.update(make_features(row))
        rec: dict[str, Any] = {
            "v2": d,
            "rules": rd,
            "row": row,
            "layout": layout,
            "idx": idx,
            "json_ok": bool(d.get("json_ok", True)),
            "strict_json_ok": (bool(d["strict_json_ok"]) if "strict_json_ok" in d and d["strict_json_ok"] is not None else None),
            "gold_q": int(d.get("gold", 0) or 0),
        }
        rec.update(feats)
        recs.append(rec)
    return recs, v2_layout_mismatch, rules_layout_mismatch


# ---------------------------------------------------------------------------
# 汇总与一致性核对
# ---------------------------------------------------------------------------
def summarize_v1(details: list[dict[str, Any]]) -> dict[str, Any]:
    """v1 Qwen3-0.6B 结果文件是裸 list，字段口径与 v2 略有差异，这里单独汇总。"""
    n = len(details)
    g = sum(int(d.get("gold", 0) or 0) for d in details)
    p = sum(int(d.get("pred", 0) or 0) for d in details)
    m = sum(int(d.get("matched", 0) or 0) for d in details)
    stem = sum(int(d.get("stem_ok", 0) or 0) for d in details)
    opts = sum(int(d.get("opts_ok", 0) or 0) for d in details)
    ag = sum(int(d.get("ans_gold", 0) or 0) for d in details)
    ao = sum(int(d.get("ans_ok", 0) or 0) for d in details)
    jok = sum(1 for d in details if d.get("json_ok"))
    rec = m / g if g else 0.0
    prec = m / p if p else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
    return {
        "docs": n,
        "pos_docs": n,
        "neg_docs": 0,
        "gold_q": g,
        "pred_q": p,
        "matched_q": m,
        "recall": r4(rec),
        "precision": r4(prec),
        "f1": r4(f1),
        "type_acc": None,
        "stem_exact": r4(safe_div(stem, g)),
        "opts_exact": r4(safe_div(opts, g)),
        "comp_sub_ok": None,
        "code_ok": None,
        "ans_acc": r4(safe_div(ao, ag)),
        "halluc_rate": None,
        "neg_fpr": None,
        # v1 eval_model.py 只用严格 json.loads，没有容错修复，因此两者同值
        "strict_json": r4(safe_div(jok, n)),
        "json_valid": r4(safe_div(jok, n)),
        "json_ok_docs": jok,
    }


def summary_row_metrics(summary: dict[str, Any], has_strict: bool) -> dict[str, Any]:
    pos_docs = int(summary.get("pos_docs", 0) or 0)
    neg_docs = int(summary.get("neg_docs", 0) or 0)
    out: dict[str, Any] = {}
    for k in POS_ONLY_KEYS:
        v = summary.get(k)
        out[k] = None if (pos_docs == 0 or v is None) else r4(v)
    v = summary.get("neg_fpr")
    out["neg_fpr"] = None if (neg_docs == 0 or v is None) else r4(v)
    out["strict_json"] = r4(summary.get("strict_json_rate")) if has_strict else None
    out["json_valid"] = r4(summary.get("json_valid_rate"))
    return out


def aggregate_by_type(details: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for d in details:
        if d.get("is_negative"):
            continue
        for t, st in (d.get("by_type") or {}).items():
            a = out.setdefault(t, {"gold": 0, "pred": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0})
            a["gold"] += int(st.get("gold", 0) or 0)
            a["pred"] += int(st.get("pred", 0) or 0)
            a["matched"] += int(st.get("matched", 0) or 0)
            a["ans_gold"] += int(st.get("ans_gold", 0) or 0)
            a["ans_ok"] += int(st.get("ans_ok", 0) or 0)
    return out


def by_type_summary_matches(
    by_agg: dict[str, dict[str, int]], summary_by_type: dict[str, Any] | None
) -> bool:
    if not summary_by_type:
        return True
    for t, s in summary_by_type.items():
        a = by_agg.get(t, {})
        for k in ("gold", "pred", "matched"):
            if int(a.get(k, 0)) != int(s.get(k, 0) or 0):
                return False
    return True


def details_totals(details: list[dict[str, Any]]) -> dict[str, int]:
    pos = [d for d in details if not d.get("is_negative")]
    return {
        "gold_q": sum(int(d.get("gold", 0) or 0) for d in pos),
        "pred_q": sum(int(d.get("pred", 0) or 0) for d in pos),
        "matched_q": sum(int(d.get("matched", 0) or 0) for d in pos),
        "ans_gold": sum(int(d.get("ans_gold", 0) or 0) for d in pos),
        "ans_ok": sum(int(d.get("ans_ok", 0) or 0) for d in pos),
        "neg_fp": sum(int(d.get("neg_fp", 0) or 0) for d in details if d.get("is_negative")),
    }


def build_data_checks(
    split: str,
    v2_res: dict[str, Any],
    rules_res: dict[str, Any],
    rows: list[dict[str, Any]],
    v2_layout_mismatch: int,
    rules_layout_mismatch: int,
) -> dict[str, Any]:
    v2_details = v2_res.get("details", []) or []
    rules_details = rules_res.get("details", []) or []
    v2_summary = v2_res.get("summary", {}) or {}
    rules_summary = rules_res.get("summary", {}) or {}
    v2_tot = details_totals(v2_details)
    rules_tot = details_totals(rules_details)
    v2_agg = aggregate_by_type(v2_details)
    rules_agg = aggregate_by_type(rules_details)

    def idx_ok(ds: list[dict[str, Any]]) -> tuple[bool, bool]:
        ok_range = all(isinstance(d.get("idx"), int) and 0 <= d["idx"] < len(rows) for d in ds)
        ok_unique = len({d.get("idx") for d in ds}) == len(ds)
        return ok_range, ok_unique

    v2_range, v2_unique = idx_ok(v2_details)
    r_range, r_unique = idx_ok(rules_details)

    return {
        "split": split,
        "n_rows": len(rows),
        "n_v2_details": len(v2_details),
        "n_rules_details": len(rules_details),
        "v2_idx_all_in_range": v2_range,
        "v2_idx_unique": v2_unique,
        "rules_idx_all_in_range": r_range,
        "rules_idx_unique": r_unique,
        "v2_layout_matches_ds_meta": v2_layout_mismatch == 0,
        "v2_layout_mismatch_count": v2_layout_mismatch,
        "rules_layout_matches_ds_meta": rules_layout_mismatch == 0,
        "rules_layout_mismatch_count": rules_layout_mismatch,
        "v2_summary_docs_eq_details": int(v2_summary.get("docs", -1)) == len(v2_details),
        "v2_summary_counts_consistent": (
            int(v2_summary.get("gold_q", -1)) == v2_tot["gold_q"]
            and int(v2_summary.get("pred_q", -1)) == v2_tot["pred_q"]
            and int(v2_summary.get("matched_q", -1)) == v2_tot["matched_q"]
        ),
        "v2_by_type_matches_summary": by_type_summary_matches(v2_agg, v2_summary.get("by_type")),
        "rules_summary_docs_eq_details": int(rules_summary.get("docs", -1)) == len(rules_details),
        "rules_summary_counts_consistent": (
            int(rules_summary.get("gold_q", -1)) == rules_tot["gold_q"]
            and int(rules_summary.get("pred_q", -1)) == rules_tot["pred_q"]
            and int(rules_summary.get("matched_q", -1)) == rules_tot["matched_q"]
        ),
        "rules_by_type_matches_summary": by_type_summary_matches(rules_agg, rules_summary.get("by_type")),
        "v2_totals_from_details": v2_tot,
        "rules_totals_from_details": rules_tot,
    }


# ---------------------------------------------------------------------------
# 特征统计
# ---------------------------------------------------------------------------
FEATURE_KEYS = (
    "gold_q",
    "input_chars",
    "gold_chars",
    "gold_backslashes",
    "gold_dollars",
)


def feature_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(recs)}
    for k in FEATURE_KEYS:
        vals = [float(r[k]) for r in recs if r.get(k) is not None]
        if vals:
            out[k] = {
                "mean": round(statistics.mean(vals), 2),
                "median": round(statistics.median(vals), 2),
                "max": round(max(vals), 2),
                "min": round(min(vals), 2),
            }
        else:
            out[k] = {"mean": None, "median": None, "max": None, "min": None}
    pages_vals = []
    for r in recs:
        p = (r.get("layout") or {}).get("pages")
        if p is not None:
            pages_vals.append(float(p))
    out["pages"] = (
        {
            "mean": round(statistics.mean(pages_vals), 2),
            "median": round(statistics.median(pages_vals), 2),
            "max": round(max(pages_vals), 2),
            "min": round(min(pages_vals), 2),
        }
        if pages_vals
        else {"mean": None, "median": None, "max": None, "min": None}
    )
    return out


# ---------------------------------------------------------------------------
# JSON 失败归因 (特征推断标签)
# ---------------------------------------------------------------------------
def classify_failure_tags(rec: dict[str, Any]) -> tuple[str, list[str]]:
    """按客观元特征给 JSON 失败样本打特征推断标签；返回 (主标签, 全部命中标签)。"""
    tags: list[str] = []
    layout = rec.get("layout") or {}
    if rec["gold_chars"] >= LONG_GOLD_CHARS or rec["input_chars"] >= LONG_INPUT_CHARS:
        tags.append("long_output_truncation_suspect")
    if rec["gold_backslashes"] >= HIGH_BACKSLASHES:
        tags.append("high_latex_escape_suspect")
    ans_mode = str(layout.get("ans_mode") or "")
    if ans_mode in TABLE_ANS_MODES:
        tags.append("table_or_grouped_ans")
    types = layout.get("types") or {}
    try:
        coding_n = int(types.get("coding", 0) or 0)
    except (TypeError, ValueError):
        coding_n = 0
    if coding_n > 0 and (rec["has_code_fence"] or rec["gold_newline_escapes"] >= 5):
        tags.append("coding_multiline")
    ocr_kind = str(layout.get("ocr_kind") or "")
    if ocr_kind and ocr_kind != "digital":
        tags.append("ocr_noise_corrupt")
    if not tags:
        tags.append("other")
    return tags[0], tags


def bool_text(v: Any) -> str:
    if v is None:
        return ""
    return "true" if bool(v) else "false"


def failure_csv_row(split: str, rec: dict[str, Any], auto_tag: str, all_tags: list[str]) -> dict[str, Any]:
    layout = rec.get("layout") or {}
    d = rec["v2"]
    strict_val = d.get("strict_json_ok")
    json_val = d.get("json_ok")
    return {
        "split": split,
        "idx": rec["idx"],
        "paper_kind": layout.get("paper_kind", ""),
        "cols": layout.get("cols", ""),
        "num": layout.get("num", ""),
        "opt": layout.get("opt", ""),
        "ans_mode": layout.get("ans_mode", ""),
        "pages": layout.get("pages", ""),
        "cross_page_forced": bool_text(layout.get("cross_page_forced")),
        "ocr_kind": layout.get("ocr_kind", ""),
        "gold_q": rec["gold_q"],
        "input_chars": rec["input_chars"],
        "gold_chars": rec["gold_chars"],
        "gold_backslashes": rec["gold_backslashes"],
        "gold_dollars": rec["gold_dollars"],
        "strict_json_ok": "" if strict_val is None else (1 if strict_val else 0),
        "json_ok": "" if json_val is None else (1 if json_val else 0),
        "auto_tag": auto_tag,
        "all_tags": ";".join(all_tags),
        "failure_kind": "total_fail" if not rec["json_ok"] else "strict_repaired",
    }


def analyze_json_failures(split: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(recs)
    valid = [r for r in recs if r["json_ok"]]
    failed = [r for r in recs if not r["json_ok"]]
    strict_failed = [r for r in recs if r["strict_json_ok"] is False]
    repaired = [r for r in recs if r["json_ok"] and r["strict_json_ok"] is False]
    strict_ok = [r for r in recs if r["strict_json_ok"] is True]
    has_strict = any(r["strict_json_ok"] is not None for r in recs)

    samples = [r for r in recs if (not r["json_ok"]) or (r["strict_json_ok"] is False)]
    samples = sorted(samples, key=lambda r: (r["idx"] if isinstance(r["idx"], int) else 10**9))
    sample_rows: list[dict[str, Any]] = []
    primary_counter: collections.Counter[str] = collections.Counter()
    all_counter: collections.Counter[str] = collections.Counter()
    for r in samples:
        primary, all_tags = classify_failure_tags(r)
        primary_counter[primary] += 1
        for t in all_tags:
            all_counter[t] += 1
        sample_rows.append(failure_csv_row(split, r, primary, all_tags))

    fail_by_mode: collections.Counter[str] = collections.Counter()
    docs_by_mode: collections.Counter[str] = collections.Counter()
    for r in recs:
        mode = str((r.get("layout") or {}).get("ans_mode") or "(missing)")
        docs_by_mode[mode] += 1
        if not r["json_ok"]:
            fail_by_mode[mode] += 1

    strict_rate = safe_div(len(strict_ok), total) if has_strict else None
    json_rate = safe_div(len(valid), total)
    return {
        "split": split,
        "docs": total,
        "json_ok_docs": len(valid),
        "json_fail_docs": len(failed),
        "strict_json_ok_docs": len(strict_ok) if has_strict else None,
        "strict_fail_docs": len(strict_failed) if has_strict else None,
        "strict_fail_but_tolerant_ok_docs": len(repaired) if has_strict else None,
        "strict_json_rate": r4(strict_rate),
        "json_valid_rate": r4(json_rate),
        "strict_vs_tolerant_gap": r4(strict_rate - json_rate) if (strict_rate is not None and json_rate is not None) else None,
        "strict_vs_tolerant_gap_docs": len(repaired) if has_strict else None,
        "features_valid_tolerant": feature_summary(valid),
        "features_strict_repaired": feature_summary(repaired),
        "features_failed": feature_summary(failed),
        "features_strict_ok": feature_summary(strict_ok) if has_strict else None,
        "auto_tag_priority": list(AUTO_TAG_PRIORITY),
        "auto_tag_counts": dict(primary_counter),
        "all_tag_counts": dict(all_counter),
        "json_fail_by_ans_mode": {
            m: {"json_fail_docs": fail_by_mode.get(m, 0), "docs": docs_by_mode[m]}
            for m in sorted(docs_by_mode.keys(), key=mode_sort_key)
        },
        "samples": sample_rows,
    }


# ---------------------------------------------------------------------------
# ans_mode 拆解
# ---------------------------------------------------------------------------
def group_by_ans_mode(recs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = collections.OrderedDict()
    for r in recs:
        mode = str((r.get("layout") or {}).get("ans_mode") or "(missing)")
        groups.setdefault(mode, []).append(r)
    return groups


def _detail_ans_lost(d: dict[str, Any]) -> int:
    return int(d.get("ans_gold", 0) or 0) - int(d.get("ans_ok", 0) or 0)


def ans_mode_breakdown(recs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    total_lost = sum(_detail_ans_lost(r["v2"]) for r in recs)
    groups = group_by_ans_mode(recs)
    rows: list[dict[str, Any]] = []
    for mode, grp in groups.items():
        docs = len(grp)
        json_fail_docs = sum(1 for r in grp if not r["json_ok"])
        gold_q = sum(int(r["v2"].get("gold", 0) or 0) for r in grp)
        pred_q = sum(int(r["v2"].get("pred", 0) or 0) for r in grp)
        matched_q = sum(int(r["v2"].get("matched", 0) or 0) for r in grp)
        ans_gold = sum(int(r["v2"].get("ans_gold", 0) or 0) for r in grp)
        ans_ok = sum(int(r["v2"].get("ans_ok", 0) or 0) for r in grp)
        ans_lost = ans_gold - ans_ok
        lost_fail = sum(_detail_ans_lost(r["v2"]) for r in grp if not r["json_ok"])
        lost_ok = ans_lost - lost_fail
        rows.append(
            {
                "ans_mode": mode,
                "docs": docs,
                "json_fail_docs": json_fail_docs,
                "gold_q": gold_q,
                "pred_q": pred_q,
                "matched_q": matched_q,
                "recall": r4(safe_div(matched_q, gold_q)),
                "ans_gold": ans_gold,
                "ans_ok": ans_ok,
                "ans_acc": r4(safe_div(ans_ok, ans_gold)),
                "ans_lost": ans_lost,
                "ans_lost_json_fail_docs": lost_fail,
                "ans_lost_json_ok_docs": lost_ok,
                "share_of_total_lost": r4(safe_div(ans_lost, total_lost)),
                "share_of_total_lost_json_fail": r4(safe_div(lost_fail, total_lost)),
                "share_of_total_lost_json_ok": r4(safe_div(lost_ok, total_lost)),
            }
        )
    rows.sort(key=lambda x: mode_sort_key(x["ans_mode"]))
    return rows, total_lost


def ans_mode_type_table(recs: list[dict[str, Any]], total_lost: int) -> list[dict[str, Any]]:
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for r in recs:
        mode = str((r.get("layout") or {}).get("ans_mode") or "(missing)")
        bt = r["v2"].get("by_type", {}) or {}
        for t, st in bt.items():
            key = (mode, t)
            a = agg.setdefault(
                key,
                {
                    "ans_mode": mode,
                    "qtype": t,
                    "docs_with_type": 0,
                    "docs_with_type_json_fail": 0,
                    "gold": 0,
                    "pred": 0,
                    "matched": 0,
                    "ans_gold": 0,
                    "ans_ok": 0,
                },
            )
            g = int(st.get("gold", 0) or 0)
            if g > 0:
                a["docs_with_type"] += 1
                if not r["json_ok"]:
                    a["docs_with_type_json_fail"] += 1
            a["gold"] += g
            a["pred"] += int(st.get("pred", 0) or 0)
            a["matched"] += int(st.get("matched", 0) or 0)
            a["ans_gold"] += int(st.get("ans_gold", 0) or 0)
            a["ans_ok"] += int(st.get("ans_ok", 0) or 0)

    rows: list[dict[str, Any]] = []
    for a in agg.values():
        if a["gold"] <= 0 and a["pred"] <= 0:
            continue
        a["ans_lost"] = a["ans_gold"] - a["ans_ok"]
        a["recall"] = r4(safe_div(a["matched"], a["gold"]))
        a["ans_acc"] = r4(safe_div(a["ans_ok"], a["ans_gold"]))
        a["share_of_total_lost"] = r4(safe_div(a["ans_lost"], total_lost))
        rows.append(a)
    rows.sort(key=lambda x: (mode_sort_key(x["ans_mode"]), type_sort_key(x["qtype"])))
    return rows


# ---------------------------------------------------------------------------
# test_real_ocr 选择题选项全对 (opts_ok) 拆解
# ---------------------------------------------------------------------------
def rec_choice_stats(rec: dict[str, Any]) -> dict[str, int]:
    d = rec["v2"]
    bt = d.get("by_type", {}) or {}
    s = bt.get("single_choice", {}) or {}
    m = bt.get("multi_choice", {}) or {}
    s_gold = int(s.get("gold", 0) or 0)
    m_gold = int(m.get("gold", 0) or 0)
    s_matched = int(s.get("matched", 0) or 0)
    m_matched = int(m.get("matched", 0) or 0)
    choice_gold = int(d.get("choice_gold", 0) or 0)
    if choice_gold == 0 and (s_gold + m_gold) > 0:
        choice_gold = s_gold + m_gold
    choice_matched = min(choice_gold, s_matched + m_matched)
    opts_ok = int(d.get("opts_ok", 0) or 0)
    return {
        "choice_gold": choice_gold,
        "opts_ok": opts_ok,
        "matched_choice": choice_matched,
        "s_gold": s_gold,
        "m_gold": m_gold,
        "s_matched": s_matched,
        "m_matched": m_matched,
        "s_ans_gold": int(s.get("ans_gold", 0) or 0),
        "s_ans_ok": int(s.get("ans_ok", 0) or 0),
        "m_ans_gold": int(m.get("ans_gold", 0) or 0),
        "m_ans_ok": int(m.get("ans_ok", 0) or 0),
    }


def summarize_opts_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    docs = len(group)
    choice_docs = 0
    json_fail_docs = 0
    choice_gold = 0
    opts_ok = 0
    opts_lost_json_fail_docs = 0
    opts_lost_unmatched = 0
    opts_lost_matched_wrong = 0
    docs_full_opts = 0
    docs_with_opt_loss = 0
    s_gold = m_gold = s_matched = m_matched = 0
    s_ans_gold = s_ans_ok = m_ans_gold = m_ans_ok = 0
    ans_gold = ans_ok = 0
    for r in group:
        cs = rec_choice_stats(r)
        d = r["v2"]
        if not r["json_ok"]:
            json_fail_docs += 1
            opts_lost_json_fail_docs += cs["choice_gold"]
        choice_gold += cs["choice_gold"]
        opts_ok += cs["opts_ok"]
        s_gold += cs["s_gold"]
        m_gold += cs["m_gold"]
        s_matched += cs["s_matched"]
        m_matched += cs["m_matched"]
        s_ans_gold += cs["s_ans_gold"]
        s_ans_ok += cs["s_ans_ok"]
        m_ans_gold += cs["m_ans_gold"]
        m_ans_ok += cs["m_ans_ok"]
        ans_gold += int(d.get("ans_gold", 0) or 0)
        ans_ok += int(d.get("ans_ok", 0) or 0)
        if cs["choice_gold"] > 0:
            choice_docs += 1
            opts_lost_unmatched += max(0, cs["choice_gold"] - cs["matched_choice"])
            opts_lost_matched_wrong += max(0, cs["matched_choice"] - cs["opts_ok"])
            if cs["opts_ok"] >= cs["choice_gold"]:
                docs_full_opts += 1
            else:
                docs_with_opt_loss += 1
    opts_lost = choice_gold - opts_ok
    return {
        "docs": docs,
        "choice_docs": choice_docs,
        "json_fail_docs": json_fail_docs,
        "choice_gold": choice_gold,
        "opts_ok": opts_ok,
        "opts_exact": r4(safe_div(opts_ok, choice_gold)),
        "opts_lost": opts_lost,
        "opts_lost_unmatched": opts_lost_unmatched,
        "opts_lost_matched_opts_wrong": opts_lost_matched_wrong,
        "opts_lost_json_fail_docs": opts_lost_json_fail_docs,
        "docs_full_opts": docs_full_opts,
        "docs_with_opt_loss": docs_with_opt_loss,
        "single_gold": s_gold,
        "multi_gold": m_gold,
        "single_matched": s_matched,
        "multi_matched": m_matched,
        "single_ans_gold": s_ans_gold,
        "single_ans_ok": s_ans_ok,
        "multi_ans_gold": m_ans_gold,
        "multi_ans_ok": m_ans_ok,
        "single_ans_acc": r4(safe_div(s_ans_ok, s_ans_gold)),
        "multi_ans_acc": r4(safe_div(m_ans_ok, m_ans_gold)),
        "ans_gold": ans_gold,
        "ans_ok": ans_ok,
        "ans_acc": r4(safe_div(ans_ok, ans_gold)),
    }


OPT_BREAKDOWN_FIELDS = [
    "dim",
    "value",
    "docs",
    "choice_docs",
    "choice_gold",
    "opts_ok",
    "opts_exact",
    "opts_lost",
    "opts_lost_unmatched",
    "opts_lost_matched_opts_wrong",
    "opts_lost_json_fail_docs",
    "docs_full_opts",
    "docs_with_opt_loss",
    "json_fail_docs",
    "single_gold",
    "multi_gold",
    "single_matched",
    "multi_matched",
    "single_ans_gold",
    "single_ans_ok",
    "multi_ans_gold",
    "multi_ans_ok",
    "single_ans_acc",
    "multi_ans_acc",
    "ans_gold",
    "ans_ok",
    "ans_acc",
    "note",
]


def make_opts_row(
    dim: str, value: str, group: list[dict[str, Any]], note: str = ""
) -> dict[str, Any]:
    s = summarize_opts_group(group)
    row = {"dim": dim, "value": value, "note": note}
    row.update(s)
    return row


def opt_profile(group: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(group)

    def mean_of(key: str) -> float | None:
        vals = [float(r[key]) for r in group]
        return round(statistics.mean(vals), 2) if vals else None

    def median_of(key: str) -> float | None:
        vals = [float(r[key]) for r in group]
        return round(statistics.median(vals), 2) if vals else None

    pages_vals = []
    for r in group:
        p = (r.get("layout") or {}).get("pages")
        if p is not None:
            pages_vals.append(float(p))
    two_col = sum(1 for r in group if str((r.get("layout") or {}).get("cols")) == "2")
    inline = sum(1 for r in group if (r.get("layout") or {}).get("opt_layout") == "inline")
    vertical = sum(1 for r in group if (r.get("layout") or {}).get("opt_layout") == "vertical")
    return {
        "docs": n,
        "mean_input_chars": mean_of("input_chars"),
        "median_input_chars": median_of("input_chars"),
        "mean_gold_q": mean_of("gold_q"),
        "mean_pages": round(statistics.mean(pages_vals), 2) if pages_vals else None,
        "two_col_docs": two_col,
        "two_col_share": r4(safe_div(two_col, n)),
        "inline_opt_docs": inline,
        "inline_opt_share": r4(safe_div(inline, n)),
        "vertical_opt_docs": vertical,
        "vertical_opt_share": r4(safe_div(vertical, n)),
        "json_fail_docs": sum(1 for r in group if not r["json_ok"]),
    }


def quantile_opt_buckets(
    choice_recs: list[dict[str, Any]], key: str, total_opts_lost: int, n_buckets: int = 4
) -> list[dict[str, Any]]:
    items = sorted(choice_recs, key=lambda r: r[key])
    n = len(items)
    rows: list[dict[str, Any]] = []
    for b in range(n_buckets):
        lo = b * n // n_buckets
        hi = (b + 1) * n // n_buckets
        part = items[lo:hi]
        if not part:
            continue
        vals = [r[key] for r in part]
        s = summarize_opts_group(part)
        label = f"Q{b + 1}[{min(vals)}-{max(vals)}]"
        row = {"dim": f"{key}_bucket", "value": label, "note": f"{key} 四分位桶 (下限 {min(vals)}, 上限 {max(vals)})"}
        row.update(s)
        row["share_of_total_opts_lost"] = r4(safe_div(s["opts_lost"], total_opts_lost))
        rows.append(row)
    return rows


def qtype_only_rows(recs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for qtype in ("single_choice", "multi_choice"):
        docs = 0
        gold = pred = matched = ans_gold = ans_ok = 0
        for r in recs:
            st = (r["v2"].get("by_type") or {}).get(qtype) or {}
            g = int(st.get("gold", 0) or 0)
            if g > 0:
                docs += 1
            gold += g
            pred += int(st.get("pred", 0) or 0)
            matched += int(st.get("matched", 0) or 0)
            ans_gold += int(st.get("ans_gold", 0) or 0)
            ans_ok += int(st.get("ans_ok", 0) or 0)
        out[qtype] = {
            "docs": docs,
            "gold": gold,
            "pred": pred,
            "matched": matched,
            "recall": r4(safe_div(matched, gold)),
            "ans_gold": ans_gold,
            "ans_ok": ans_ok,
            "ans_acc": r4(safe_div(ans_ok, ans_gold)),
        }
    return out


def analyze_real_ocr_opts(recs: list[dict[str, Any]]) -> dict[str, Any]:
    choice_recs = [r for r in recs if rec_choice_stats(r)["choice_gold"] > 0]
    overall = summarize_opts_group(recs)
    total_opts_lost = overall["opts_lost"]

    dim_rows: list[dict[str, Any]] = []
    dim_rows.append(make_opts_row("all", "all", recs, "test_real_ocr 全部 100 份文档"))

    dims = ["cols", "opt_layout", "ocr_kind", "ans_mode", "paper_kind"]
    for dim in dims:
        groups: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in recs:
            groups[(r.get("layout") or {}).get(dim)].append(r)

        def val_key(v: Any) -> Any:
            if dim == "cols":
                try:
                    return (0, int(v), "")
                except (TypeError, ValueError):
                    return (1, 0, str(v))
            if dim == "ans_mode":
                return (0, mode_sort_key(v), "")
            return (0, str(v), "")

        for val in sorted(groups.keys(), key=val_key):
            dim_rows.append(make_opts_row(dim, "" if val is None else str(val), groups[val]))

    # qtype_group: 仅在纯单/纯多文档中 opts_ok 可精确归属单一题型
    only_single: list[dict[str, Any]] = []
    only_multi: list[dict[str, Any]] = []
    mixed: list[dict[str, Any]] = []
    for r in choice_recs:
        cs = rec_choice_stats(r)
        if cs["s_gold"] > 0 and cs["m_gold"] == 0:
            only_single.append(r)
        elif cs["m_gold"] > 0 and cs["s_gold"] == 0:
            only_multi.append(r)
        elif cs["s_gold"] > 0 and cs["m_gold"] > 0:
            mixed.append(r)

    qtype_group_rows: list[dict[str, Any]] = []
    specs = [
        ("single_only_docs", only_single, "仅含 single_choice 的选择题文档；opts_ok 可精确归属 single_choice"),
        ("multi_only_docs", only_multi, "仅含 multi_choice 的选择题文档；opts_ok 可精确归属 multi_choice"),
        (
            "mixed_choice_docs",
            mixed,
            "同时含 single_choice 与 multi_choice 的文档（全部含多选文档均属此类）；opts_ok 为混合口径，无法按题型精确分摊",
        ),
    ]
    for value, grp, note in specs:
        if grp:
            qtype_group_rows.append(make_opts_row("qtype_group", value, grp, note))

    # qtype: details 只保存整份聚合 opts_ok，未按题型分别保存；此维度仅给出精确的 by_type 指标
    qtype_metrics = qtype_only_rows(recs)
    qtype_rows: list[dict[str, Any]] = []
    for qtype in ("single_choice", "multi_choice"):
        m = qtype_metrics[qtype]
        row = {k: None for k in OPT_BREAKDOWN_FIELDS}
        row.update(
            {
                "dim": "qtype",
                "value": qtype,
                "docs": m["docs"],
                "choice_docs": m["docs"],
                "choice_gold": None,
                "opts_ok": None,
                "opts_exact": None,
                "opts_lost": None,
                "single_gold": m["gold"] if qtype == "single_choice" else 0,
                "multi_gold": m["gold"] if qtype == "multi_choice" else 0,
                "single_matched": m["matched"] if qtype == "single_choice" else 0,
                "multi_matched": m["matched"] if qtype == "multi_choice" else 0,
                "single_ans_gold": m["ans_gold"] if qtype == "single_choice" else 0,
                "single_ans_ok": m["ans_ok"] if qtype == "single_choice" else 0,
                "multi_ans_gold": m["ans_gold"] if qtype == "multi_choice" else 0,
                "multi_ans_ok": m["ans_ok"] if qtype == "multi_choice" else 0,
                "single_ans_acc": m["ans_acc"] if qtype == "single_choice" else None,
                "multi_ans_acc": m["ans_acc"] if qtype == "multi_choice" else None,
                "ans_gold": m["ans_gold"],
                "ans_ok": m["ans_ok"],
                "ans_acc": m["ans_acc"],
                "note": (
                    "details 只存整份 opts_ok，未按题型分存，无法精确拆分选项全对；"
                    "纯 single_choice 文档的精确选项口径见 qtype_group=single_only_docs；"
                    "此行为 by_type 答案指标"
                    if qtype == "single_choice"
                    else "所有含 multi_choice 的文档都同时含 single_choice，opts_ok 无法精确分摊；"
                    "含多选文档整体口径见 qtype_group=mixed_choice_docs；此行为 by_type 答案指标"
                ),
            }
        )
        qtype_rows.append(row)

    input_buckets = quantile_opt_buckets(choice_recs, "input_chars", total_opts_lost)
    goldq_buckets = quantile_opt_buckets(choice_recs, "gold_q", total_opts_lost)

    # 相关性
    per_doc_exact = []
    for r in choice_recs:
        cs = rec_choice_stats(r)
        per_doc_exact.append(cs["opts_ok"] / cs["choice_gold"])
    pages_list = [r.get("layout", {}).get("pages") or 0 for r in choice_recs]
    correlations = {
        "n_choice_docs": len(choice_recs),
        "pearson_input_chars_vs_opts_exact": pearson([float(r["input_chars"]) for r in choice_recs], per_doc_exact),
        "pearson_gold_q_vs_opts_exact": pearson([float(r["gold_q"]) for r in choice_recs], per_doc_exact),
        "pearson_pages_vs_opts_exact": pearson([float(p) for p in pages_list], per_doc_exact),
        "note": "按文档计算：per-doc opts_exact = opts_ok / choice_gold；仅含选择题文档参与",
    }

    full_docs = [r for r in choice_recs if rec_choice_stats(r)["opts_ok"] >= rec_choice_stats(r)["choice_gold"]]
    loss_docs = [r for r in choice_recs if rec_choice_stats(r)["opts_ok"] < rec_choice_stats(r)["choice_gold"]]
    profiles = {
        "all_choice_docs": opt_profile(choice_recs),
        "docs_full_opts": opt_profile(full_docs),
        "docs_with_opt_loss": opt_profile(loss_docs),
    }

    doc_loss_details: list[dict[str, Any]] = []
    for r in loss_docs:
        cs = rec_choice_stats(r)
        ly = r.get("layout") or {}
        doc_loss_details.append(
            {
                "idx": r["idx"],
                "gold_q": r["gold_q"],
                "input_chars": r["input_chars"],
                "cols": ly.get("cols"),
                "opt_layout": ly.get("opt_layout"),
                "paper_kind": ly.get("paper_kind"),
                "ans_mode": ly.get("ans_mode"),
                "json_ok": r["json_ok"],
                "choice_gold": cs["choice_gold"],
                "single_gold": cs["s_gold"],
                "multi_gold": cs["m_gold"],
                "choice_matched": cs["matched_choice"],
                "opts_ok": cs["opts_ok"],
                "opts_lost": cs["choice_gold"] - cs["opts_ok"],
                "unmatched_choice": max(0, cs["choice_gold"] - cs["matched_choice"]),
                "matched_opts_wrong": max(0, cs["matched_choice"] - cs["opts_ok"]),
            }
        )
    doc_loss_details.sort(key=lambda x: (-x["opts_lost"], x["idx"] if isinstance(x["idx"], int) else 10**9))

    return {
        "overall": overall,
        "dims": {
            "cols": [r for r in dim_rows if r["dim"] == "cols"],
            "opt_layout": [r for r in dim_rows if r["dim"] == "opt_layout"],
            "ocr_kind": [r for r in dim_rows if r["dim"] == "ocr_kind"],
            "ans_mode": [r for r in dim_rows if r["dim"] == "ans_mode"],
            "paper_kind": [r for r in dim_rows if r["dim"] == "paper_kind"],
        },
        "all_row": dim_rows[0],
        "qtype_group_rows": qtype_group_rows,
        "qtype_rows": qtype_rows,
        "qtype_metrics": qtype_metrics,
        "input_chars_buckets": input_buckets,
        "gold_q_buckets": goldq_buckets,
        "correlations": correlations,
        "profiles": profiles,
        "doc_loss_details": doc_loss_details,
        "breakdown_rows": dim_rows + qtype_group_rows + qtype_rows + input_buckets + goldq_buckets,
    }


# ---------------------------------------------------------------------------
# 原生视觉消融 res_vl_ccace.json
# ---------------------------------------------------------------------------
VL_LONG_RUNTIME_SEC = 100.0  # 观测：max_new_tokens=2048 时失败页耗时集中在 ~105s


def analyze_vl(vl_res: dict[str, Any]) -> dict[str, Any]:
    details = vl_res.get("details", []) or []
    summary = vl_res.get("summary", {}) or {}
    pages = len(details)

    ok_pages = [d for d in details if bool(d.get("json_ok"))]
    fail_pages = [d for d in details if not bool(d.get("json_ok"))]
    exact_pages = [d for d in details if int(d.get("exact_count", 0) or 0) == 1]
    over_pages = [d for d in details if int(d.get("pred_q", 0) or 0) > int(d.get("gold_q", 0) or 0)]
    under_pages = [d for d in details if 0 < int(d.get("pred_q", 0) or 0) < int(d.get("gold_q", 0) or 0)]
    zero_pred_pages = [d for d in details if int(d.get("pred_q", 0) or 0) == 0]
    long_pages = [d for d in details if float(d.get("sec", 0) or 0) >= VL_LONG_RUNTIME_SEC]
    fail_long = [d for d in fail_pages if float(d.get("sec", 0) or 0) >= VL_LONG_RUNTIME_SEC]
    fail_short = [d for d in fail_pages if float(d.get("sec", 0) or 0) < VL_LONG_RUNTIME_SEC]
    ok_long = [d for d in ok_pages if float(d.get("sec", 0) or 0) >= VL_LONG_RUNTIME_SEC]

    gold_total = sum(int(d.get("gold_q", 0) or 0) for d in details)
    pred_total = sum(int(d.get("pred_q", 0) or 0) for d in details)
    abs_err_total = sum(
        int(d.get("abs_err", abs(int(d.get("pred_q", 0) or 0) - int(d.get("gold_q", 0) or 0))) or 0)
        for d in details
    )
    over_excess = sum(
        max(0, int(d.get("pred_q", 0) or 0) - int(d.get("gold_q", 0) or 0)) for d in details
    )
    under_deficit = sum(
        max(0, int(d.get("gold_q", 0) or 0) - int(d.get("pred_q", 0) or 0)) for d in under_pages
    )

    pages_detail: list[dict[str, Any]] = []
    for d in details:
        g = int(d.get("gold_q", 0) or 0)
        p = int(d.get("pred_q", 0) or 0)
        pages_detail.append(
            {
                "page_id": d.get("page_id"),
                "subject": d.get("subject"),
                "gold_q": g,
                "pred_q": p,
                "abs_err": int(d.get("abs_err", abs(p - g)) or 0),
                "exact_count": int(d.get("exact_count", 0) or 0),
                "json_ok": bool(d.get("json_ok")),
                "sec": d.get("sec"),
                "over_generation": p > g,
                "under_generation": 0 < p < g,
                "zero_pred": p == 0,
                "long_runtime_ge_100s": float(d.get("sec", 0) or 0) >= VL_LONG_RUNTIME_SEC,
            }
        )

    subj_groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for d in details:
        subj_groups[str(d.get("subject", "") or "(missing)")].append(d)
    by_subject: list[dict[str, Any]] = []
    for subj in sorted(subj_groups):
        grp = subj_groups[subj]
        g_sum = sum(int(x.get("gold_q", 0) or 0) for x in grp)
        p_sum = sum(int(x.get("pred_q", 0) or 0) for x in grp)
        abs_sum = sum(int(x.get("abs_err", 0) or 0) for x in grp)
        by_subject.append(
            {
                "subject": subj,
                "pages": len(grp),
                "gold_total": g_sum,
                "pred_total": p_sum,
                "count_mae": r4(safe_div(abs_sum, len(grp))),
                "json_fail_pages": sum(1 for x in grp if not bool(x.get("json_ok"))),
                "exact_pages": sum(1 for x in grp if int(x.get("exact_count", 0) or 0) == 1),
                "over_generation_pages": sum(
                    1 for x in grp if int(x.get("pred_q", 0) or 0) > int(x.get("gold_q", 0) or 0)
                ),
                "under_generation_pages": sum(
                    1
                    for x in grp
                    if 0 < int(x.get("pred_q", 0) or 0) < int(x.get("gold_q", 0) or 0)
                ),
                "long_runtime_pages": sum(
                    1 for x in grp if float(x.get("sec", 0) or 0) >= VL_LONG_RUNTIME_SEC
                ),
                "mean_sec": r4(safe_div(sum(float(x.get("sec", 0) or 0) for x in grp), len(grp))),
            }
        )

    return {
        "summary": summary,
        "pages": pages,
        "gold_total": gold_total,
        "pred_total": pred_total,
        "abs_err_total": abs_err_total,
        "count_mae": r4(safe_div(abs_err_total, pages)),
        "summary_count_mae": summary.get("count_mae"),
        "json_ok_pages": len(ok_pages),
        "json_fail_pages": len(fail_pages),
        "json_valid_rate": r4(safe_div(len(ok_pages), pages)),
        "exact_pages": len(exact_pages),
        "exact_count_rate": r4(safe_div(len(exact_pages), pages)),
        "summary_exact_count_rate": summary.get("exact_count_rate"),
        "over_generation_pages": len(over_pages),
        "over_generation_excess_questions": over_excess,
        "under_generation_pages": len(under_pages),
        "under_generation_deficit_questions": under_deficit,
        "zero_pred_pages": len(zero_pred_pages),
        "long_runtime_pages_ge_100s": len(long_pages),
        "json_fail_long_runtime_pages": len(fail_long),
        "json_fail_short_runtime_pages": len(fail_short),
        "json_ok_long_runtime_pages": len(ok_long),
        "long_runtime_page_ids": [d.get("page_id") for d in long_pages],
        "json_fail_long_page_ids": [d.get("page_id") for d in fail_long],
        "json_fail_short_page_ids": [d.get("page_id") for d in fail_short],
        "json_ok_long_page_ids": [d.get("page_id") for d in ok_long],
        "over_generation_page_ids": [d.get("page_id") for d in over_pages],
        "under_generation_page_ids": [d.get("page_id") for d in under_pages],
        "sec_per_page_summary": summary.get("sec_per_page"),
        "total_sec_summary": summary.get("total_sec"),
        "by_subject": by_subject,
        "pages_detail": pages_detail,
        "inference_note": (
            "details 只保存 page_id/subject/gold_q/pred_q/abs_err/exact_count/json_ok/sec，"
            "没有保存 raw 文本或 token 数；'疑似复读/截断' 只能依据 sec>=100s（接近 max_new_tokens=2048 的长耗时平台）、"
            "json_ok=false、pred_q==0 以及 pred_q>gold_q 的过生成计数做特征推断，不能直接观察重复文本。"
        ),
    }


def build_vl_comparison_rows(
    vl_report: dict[str, Any],
    real_ocr_summary: dict[str, Any],
    real_ocr_recs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    text_details = [r["v2"] for r in real_ocr_recs]
    text_docs = len(text_details)
    text_exact = sum(
        1
        for d in text_details
        if int(d.get("pred", 0) or 0) == int(d.get("gold", 0) or 0)
    )
    text_mae = (
        statistics.mean(
            [abs(int(d.get("pred", 0) or 0) - int(d.get("gold", 0) or 0)) for d in text_details]
        )
        if text_details
        else None
    )
    text_gold = sum(int(d.get("gold", 0) or 0) for d in text_details)
    text_pred = sum(int(d.get("pred", 0) or 0) for d in text_details)

    def row(metric, t_val, v_val, unit, comparable, note=""):
        return {
            "metric": metric,
            "text_main_path_v2_qwen3.5_0.8b": t_val,
            "vl_end_to_end_qwen3.5_0.8b": v_val,
            "unit": unit,
            "comparable": comparable,
            "note": note,
        }

    rows = [
        row(
            "docs_or_pages",
            text_docs,
            vl_report["pages"],
            "docs / pages",
            "n/a",
            "文本主路径=test_real_ocr 100 份多页文档(808 题, 100% 真实 RapidOCR+XY-Cut++)；"
            "视觉端到端=vl_eval/ccace 30 张单页原图；两者不是同一测试集，仅作量级对比",
        ),
        row("gold_total", text_gold, vl_report["gold_total"], "questions", "n/a", ""),
        row("pred_total", text_pred, vl_report["pred_total"], "questions", "n/a", ""),
        row(
            "exact_count_rate",
            r4(safe_div(text_exact, text_docs)),
            vl_report["exact_count_rate"],
            "ratio",
            "yes",
            "文本路径: 整份文档 pred_q==gold_q 比例；视觉: 逐页 pred_q==gold_q 比例",
        ),
        row(
            "count_mae",
            r4(text_mae),
            vl_report["summary_count_mae"],
            "questions / doc or page",
            "yes",
            "平均绝对题数误差 (文本按整份文档, 视觉按单页)",
        ),
        row(
            "json_valid_rate",
            r4(real_ocr_summary.get("json_valid_rate")),
            r4(vl_report.get("json_valid_rate")),
            "ratio",
            "yes",
            "文本路径可输出多题完整 JSON；视觉只要求输出 no/stem 数组",
        ),
        row(
            "strict_json_rate",
            r4(real_ocr_summary.get("strict_json_rate")),
            None,
            "ratio",
            "no",
            "视觉评测脚本仅记录 json_ok，无 strict_json_ok 字段",
        ),
        row(
            "recall",
            r4(real_ocr_summary.get("recall")),
            None,
            "ratio",
            "no",
            "视觉端到端只评估题数，未输出选项/答案，也未做与金标题干的匹配评测",
        ),
        row("precision", r4(real_ocr_summary.get("precision")), None, "ratio", "no", ""),
        row("f1", r4(real_ocr_summary.get("f1")), None, "ratio", "no", ""),
        row(
            "opts_exact",
            r4(real_ocr_summary.get("opts_exact")),
            None,
            "ratio",
            "no",
            "视觉输出不含 options",
        ),
        row(
            "ans_acc",
            r4(real_ocr_summary.get("ans_acc")),
            None,
            "ratio",
            "no",
            "视觉输出不含 answer",
        ),
        row(
            "sec_per_doc_or_page",
            r4(real_ocr_summary.get("sec_per_doc")),
            r4(vl_report.get("sec_per_page_summary")),
            "seconds",
            "partial",
            "文本路径为每份整卷文档(8.08 题/份)耗时，视觉为每页原图耗时；硬件与生成长度不同",
        ),
        row(
            "total_sec",
            r4(real_ocr_summary.get("total_sec")),
            r4(vl_report.get("total_sec_summary")),
            "seconds",
            "partial",
            "",
        ),
        row(
            "vl_json_ok_pages",
            None,
            vl_report["json_ok_pages"],
            "pages",
            "no",
            f"占比 {fmt_pct(r4(vl_report['json_valid_rate']))}",
        ),
        row("vl_json_fail_pages", None, vl_report["json_fail_pages"], "pages", "no", ""),
        row(
            "vl_exact_pages",
            None,
            vl_report["exact_pages"],
            "pages",
            "no",
            f"占比 {fmt_pct(r4(vl_report['exact_count_rate']))}",
        ),
        row(
            "vl_long_runtime_pages_ge_100s",
            None,
            vl_report["long_runtime_pages_ge_100s"],
            "pages",
            "no",
            "sec>=100s 的页数 (疑似撞满 max_new_tokens=2048 的特征推断)",
        ),
        row(
            "vl_json_fail_long_runtime_pages",
            None,
            vl_report["json_fail_long_runtime_pages"],
            "pages",
            "no",
            "JSON 失败且 sec>=100s，疑似截断/复读导致解析失败",
        ),
        row(
            "vl_json_fail_short_runtime_pages",
            None,
            vl_report["json_fail_short_runtime_pages"],
            "pages",
            "no",
            "JSON 失败但 sec<100s，更像格式/语法错误而非长时截断",
        ),
        row(
            "vl_over_generation_pages",
            None,
            vl_report["over_generation_pages"],
            "pages",
            "no",
            "pred_q>gold_q，疑似复读/幻觉性多出题目",
        ),
        row(
            "vl_over_generation_excess_questions",
            None,
            vl_report["over_generation_excess_questions"],
            "questions",
            "no",
            "过生成页多出的题数总和",
        ),
        row(
            "vl_under_generation_pages",
            None,
            vl_report["under_generation_pages"],
            "pages",
            "no",
            "0<pred_q<gold_q，漏检",
        ),
        row(
            "vl_under_generation_deficit_questions",
            None,
            vl_report["under_generation_deficit_questions"],
            "questions",
            "no",
            "欠生成页少检的题数总和",
        ),
        row(
            "vl_zero_pred_pages",
            None,
            vl_report["zero_pred_pages"],
            "pages",
            "no",
            "pred_q==0 (JSON 解析失败时脚本置 0)",
        ),
    ]
    return rows


# ---------------------------------------------------------------------------
# 主对比 / 分题型 / seen&ocr ans_mode 表
# ---------------------------------------------------------------------------
MAIN_FIELDS = [
    "split",
    "method",
    "method_label",
    "note",
    "docs",
    "pos_docs",
    "neg_docs",
    "gold_q",
    "pred_q",
    "matched_q",
    "recall",
    "precision",
    "f1",
    "type_acc",
    "stem_exact",
    "opts_exact",
    "comp_sub_ok",
    "code_ok",
    "ans_acc",
    "halluc_rate",
    "neg_fpr",
    "strict_json",
    "json_valid",
]

PER_TYPE_FIELDS = [
    "split",
    "method",
    "qtype",
    "gold",
    "pred",
    "matched",
    "recall",
    "precision",
    "ans_gold",
    "ans_ok",
    "ans_acc",
]

RULE_NOTE = "规则栈 v2 基线 (parse_and_extract, use_llm_assist=False)；不生成 JSON，StrictJSON 不适用"
V1_NOTE = (
    "v1 Qwen3-0.6B 仅在 single_choice 合成数据上训练/评测 (无多选/判断/填空/简答/综合/编程)；"
    "匹配阈值 0.8、题干完全 0.97；未记录 TypeAcc/CompSubOk/CodeOk/HallucRate；"
    "v1 未做容错修复，JsonValid 即严格 json.loads 通过率，因此 StrictJSON 与 JsonValid 同值"
)
V2_NOTE = (
    "v2 Qwen3.5-0.8B 全题型 SFT；与 eval_v2.py 同口径；"
    "StrictJSON=严格 json.loads，JsonValid=含三级容错修复"
)
NEG_NOTE_SUFFIX = "；负样本集仅 NegFPR/JSON 有效，正向指标留空"


def build_main_rows(
    split_data: dict[str, dict[str, Any]],
    v1_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        sd = split_data[split]
        rules_s = sd["rules_res"].get("summary", {}) or {}
        v2_s = sd["v2_res"].get("summary", {}) or {}

        note = RULE_NOTE + (NEG_NOTE_SUFFIX if split == "test_negative" else "")
        row = {
            "split": split,
            "method": "rules_v2",
            "method_label": "规则栈 v2",
            "note": note,
            "docs": rules_s.get("docs"),
            "pos_docs": rules_s.get("pos_docs"),
            "neg_docs": rules_s.get("neg_docs"),
            "gold_q": rules_s.get("gold_q"),
            "pred_q": rules_s.get("pred_q"),
            "matched_q": rules_s.get("matched_q"),
        }
        row.update(summary_row_metrics(rules_s, has_strict=False))
        rows.append(row)

        if split in v1_metrics:
            vm = v1_metrics[split]
            rows.append(
                {
                    "split": split,
                    "method": "v1_qwen3_0.6b",
                    "method_label": "Qwen3-0.6B (v1, 仅 single_choice 基准)",
                    "note": V1_NOTE,
                    "docs": vm["docs"],
                    "pos_docs": vm["pos_docs"],
                    "neg_docs": vm["neg_docs"],
                    "gold_q": vm["gold_q"],
                    "pred_q": vm["pred_q"],
                    "matched_q": vm["matched_q"],
                    "recall": vm["recall"],
                    "precision": vm["precision"],
                    "f1": vm["f1"],
                    "type_acc": vm["type_acc"],
                    "stem_exact": vm["stem_exact"],
                    "opts_exact": vm["opts_exact"],
                    "comp_sub_ok": vm["comp_sub_ok"],
                    "code_ok": vm["code_ok"],
                    "ans_acc": vm["ans_acc"],
                    "halluc_rate": vm["halluc_rate"],
                    "neg_fpr": vm["neg_fpr"],
                    "strict_json": vm["strict_json"],
                    "json_valid": vm["json_valid"],
                }
            )

        note = V2_NOTE + (NEG_NOTE_SUFFIX if split == "test_negative" else "")
        row = {
            "split": split,
            "method": "v2_qwen3.5_0.8b",
            "method_label": "Qwen3.5-0.8B (v2 全题型 SFT)",
            "note": note,
            "docs": v2_s.get("docs"),
            "pos_docs": v2_s.get("pos_docs"),
            "neg_docs": v2_s.get("neg_docs"),
            "gold_q": v2_s.get("gold_q"),
            "pred_q": v2_s.get("pred_q"),
            "matched_q": v2_s.get("matched_q"),
        }
        row.update(summary_row_metrics(v2_s, has_strict=True))
        rows.append(row)
    return rows


def build_per_type_rows(split_data: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in POS_SPLITS:
        sd = split_data[split]
        v2_by = aggregate_by_type(sd["v2_res"].get("details", []) or [])
        rules_by = aggregate_by_type(sd["rules_res"].get("details", []) or [])
        for method, by in (("rules_v2", rules_by), ("v2_qwen3.5_0.8b", v2_by)):
            for t in ALL_TYPES:
                a = by.get(t, {"gold": 0, "pred": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0})
                rows.append(
                    {
                        "split": split,
                        "method": method,
                        "qtype": t,
                        "gold": a["gold"],
                        "pred": a["pred"],
                        "matched": a["matched"],
                        "recall": r4(safe_div(a["matched"], a["gold"])),
                        "precision": r4(safe_div(a["matched"], a["pred"])),
                        "ans_gold": a["ans_gold"],
                        "ans_ok": a["ans_ok"],
                        "ans_acc": r4(safe_div(a["ans_ok"], a["ans_gold"])),
                    }
                )
    return rows


def build_seen_ocr_rows(
    split_data: dict[str, dict[str, Any]], breakdowns: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for split in ("test_seen", "test_real_ocr"):
        recs = split_data[split]["recs"]
        groups = group_by_ans_mode(recs)
        rules_by_mode: dict[str, dict[str, Any]] = {}
        for mode, grp in groups.items():
            rds = [r["rules"] for r in grp if r.get("rules") is not None]
            gold = sum(int(rd.get("gold", 0) or 0) for rd in rds)
            matched = sum(int(rd.get("matched", 0) or 0) for rd in rds)
            ag = sum(int(rd.get("ans_gold", 0) or 0) for rd in rds)
            ao = sum(int(rd.get("ans_ok", 0) or 0) for rd in rds)
            rules_by_mode[mode] = {
                "gold": gold,
                "matched": matched,
                "ans_gold": ag,
                "ans_ok": ao,
                "ans_acc": r4(safe_div(ao, ag)),
            }
        for br in breakdowns[split]:
            mode = br["ans_mode"]
            rs = rules_by_mode.get(mode, {"gold": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0, "ans_acc": None})
            delta = None
            if br["ans_acc"] is not None and rs["ans_acc"] is not None:
                delta = r4(br["ans_acc"] - rs["ans_acc"])
            rows.append(
                {
                    "split": split,
                    "ans_mode": mode,
                    "docs": br["docs"],
                    "json_fail_docs": br["json_fail_docs"],
                    "gold_q": br["gold_q"],
                    "pred_q": br["pred_q"],
                    "matched_q": br["matched_q"],
                    "recall": br["recall"],
                    "ans_gold": br["ans_gold"],
                    "ans_ok": br["ans_ok"],
                    "ans_acc": br["ans_acc"],
                    "ans_lost": br["ans_lost"],
                    "ans_lost_json_fail_docs": br["ans_lost_json_fail_docs"],
                    "ans_lost_json_ok_docs": br["ans_lost_json_ok_docs"],
                    "share_of_split_lost": br["share_of_total_lost"],
                    "rules_gold_q": rs["gold"],
                    "rules_matched_q": rs["matched"],
                    "rules_ans_gold": rs["ans_gold"],
                    "rules_ans_ok": rs["ans_ok"],
                    "rules_ans_acc": rs["ans_acc"],
                    "ans_acc_delta_vs_rules": delta,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# CSV 字段与 console 摘要
# ---------------------------------------------------------------------------
UNSEEN_FIELDS = [
    "ans_mode",
    "docs",
    "json_fail_docs",
    "gold_q",
    "pred_q",
    "matched_q",
    "recall",
    "ans_gold",
    "ans_ok",
    "ans_acc",
    "ans_lost",
    "ans_lost_json_fail_docs",
    "ans_lost_json_ok_docs",
    "share_of_total_lost",
    "share_of_total_lost_json_fail",
    "share_of_total_lost_json_ok",
]
UNSEEN_X_FIELDS = [
    "ans_mode",
    "qtype",
    "docs_with_type",
    "docs_with_type_json_fail",
    "gold",
    "pred",
    "matched",
    "recall",
    "ans_gold",
    "ans_ok",
    "ans_acc",
    "ans_lost",
    "share_of_total_lost",
]
SEEN_OCR_FIELDS = [
    "split",
    "ans_mode",
    "docs",
    "json_fail_docs",
    "gold_q",
    "pred_q",
    "matched_q",
    "recall",
    "ans_gold",
    "ans_ok",
    "ans_acc",
    "ans_lost",
    "ans_lost_json_fail_docs",
    "ans_lost_json_ok_docs",
    "share_of_split_lost",
    "rules_gold_q",
    "rules_matched_q",
    "rules_ans_gold",
    "rules_ans_ok",
    "rules_ans_acc",
    "ans_acc_delta_vs_rules",
]
JSON_FAIL_FIELDS = [
    "split",
    "idx",
    "paper_kind",
    "cols",
    "num",
    "opt",
    "ans_mode",
    "pages",
    "cross_page_forced",
    "ocr_kind",
    "gold_q",
    "input_chars",
    "gold_chars",
    "gold_backslashes",
    "gold_dollars",
    "strict_json_ok",
    "json_ok",
    "auto_tag",
    "all_tags",
    "failure_kind",
]
VL_FIELDS = [
    "metric",
    "text_main_path_v2_qwen3.5_0.8b",
    "vl_end_to_end_qwen3.5_0.8b",
    "unit",
    "comparable",
    "note",
]


def _mean_field(fs: dict[str, Any], key: str, field: str = "mean") -> str:
    v = (fs.get(key) or {}).get(field)
    return fmt_num(v, 1)


def print_console_summary(
    split_data: dict[str, dict[str, Any]],
    breakdowns: dict[str, list[dict[str, Any]]],
    unseen_x_rows: list[dict[str, Any]],
    json_analyses: dict[str, dict[str, Any]],
    opts_report: dict[str, Any],
    vl_report: dict[str, Any],
    checks: list[dict[str, Any]],
) -> None:
    line = "=" * 96

    # ---- [0] 数据一致性 ----
    print(line)
    print("v2 解析模型 (Qwen/Qwen3.5-0.8B) 错题归因与论文图表数据摘要")
    print(line)
    print("\n[0] 数据一致性核对 (details[k]['idx'] -> rows[idx])")
    for c in checks:
        print(
            f"  {c['split']:<14} v2详情={c['n_v2_details']}/行={c['n_rows']} idx范围={'OK' if c['v2_idx_all_in_range'] else 'BAD'} "
            f"idx唯一={'OK' if c['v2_idx_unique'] else 'BAD'} layout一致={'OK' if c['v2_layout_matches_ds_meta'] else 'BAD'} "
            f"summary计数一致={'OK' if c['v2_summary_counts_consistent'] else 'BAD'} "
            f"by_type一致={'OK' if c['v2_by_type_matches_summary'] else 'BAD'} | "
            f"rules详情={c['n_rules_details']} idx={'OK' if c['rules_idx_all_in_range'] else 'BAD'} "
            f"layout={'OK' if c['rules_layout_matches_ds_meta'] else 'BAD'} "
            f"summary={'OK' if c['rules_summary_counts_consistent'] else 'BAD'} "
            f"by_type={'OK' if c['rules_by_type_matches_summary'] else 'BAD'}"
        )

    # ---- [1] test_unseen 按 ans_mode ----
    print("\n" + line)
    print("[1] test_unseen 答案准确率按 layout.ans_mode 拆解（总失分占比 + JSON失败/成功拆分）")
    recs = split_data["test_unseen"]["recs"]
    tot_gold = sum(int(r["v2"].get("gold", 0) or 0) for r in recs)
    tot_matched = sum(int(r["v2"].get("matched", 0) or 0) for r in recs)
    tot_ag = sum(int(r["v2"].get("ans_gold", 0) or 0) for r in recs)
    tot_ao = sum(int(r["v2"].get("ans_ok", 0) or 0) for r in recs)
    tot_lost = tot_ag - tot_ao
    print(
        f"  合计: 文档={len(recs)} gold={tot_gold} matched={tot_matched} "
        f"ans={tot_ao}/{tot_ag} ({fmt_pct(safe_div(tot_ao, tot_ag))}) 总失分={tot_lost}"
    )
    print(
        f"  {'*':<1}{'ans_mode':<19}{'文档':>5}{'JSON失败':>8}{'gold':>6}{'matched':>8}"
        f"{'ans_gold':>9}{'ans_ok':>7}{'ans_acc':>9}{'失分':>6}{'失分占比':>9}"
        f"{'JSON失败失分':>12}{'占比':>7}{'JSON成功失分':>12}{'占比':>7}"
    )
    for row in breakdowns["test_unseen"]:
        mark = "*" if row["ans_mode"] in FOCUS_UNSEEN_MODES else " "
        print(
            f"  {mark}{row['ans_mode']:<19}{row['docs']:>5}{row['json_fail_docs']:>8}"
            f"{row['gold_q']:>6}{row['matched_q']:>8}{row['ans_gold']:>9}{row['ans_ok']:>7}"
            f"{fmt_pct(row['ans_acc']):>9}{row['ans_lost']:>6}{fmt_pct(row['share_of_total_lost']):>9}"
            f"{row['ans_lost_json_fail_docs']:>12}{fmt_pct(row['share_of_total_lost_json_fail']):>7}"
            f"{row['ans_lost_json_ok_docs']:>12}{fmt_pct(row['share_of_total_lost_json_ok']):>7}"
        )
    print("  (* 为重点关注模式 prefix_bracket / tail_table / tail_grouped_exp)")
    by_mode = {r["ans_mode"]: r for r in breakdowns["test_unseen"]}
    for mode in FOCUS_UNSEEN_MODES:
        r = by_mode.get(mode)
        if not r:
            print(f"  重点模式 {mode}: 无样本")
            continue
        print(
            f"  重点模式 {mode}: 文档={r['docs']} JSON失败={r['json_fail_docs']} "
            f"ans={r['ans_ok']}/{r['ans_gold']} ({fmt_pct(r['ans_acc'])}) 失分={r['ans_lost']} "
            f"占总失分 {fmt_pct(r['share_of_total_lost'])} "
            f"[JSON失败文档 {fmt_pct(r['share_of_total_lost_json_fail'])}, JSON成功文档 {fmt_pct(r['share_of_total_lost_json_ok'])}]"
        )
    top_x = sorted(
        unseen_x_rows,
        key=lambda x: (-(x["ans_lost"] or 0), mode_sort_key(x["ans_mode"]), type_sort_key(x["qtype"])),
    )[:10]
    if top_x:
        print("  ans_mode x qtype 失分 Top10:")
        for x in top_x:
            print(
                f"    {x['ans_mode']:<18}{x['qtype']:<14} gold={x['gold']:<4} matched={x['matched']:<4} "
                f"ans={x['ans_ok']}/{x['ans_gold']} ({fmt_pct(x['ans_acc'])}) "
                f"失分={x['ans_lost']} 占比={fmt_pct(x['share_of_total_lost'])}"
            )

    # ---- [2] JSON 失败归因 ----
    print("\n" + line)
    print("[2] JSON 失败归因（严格 vs 容错、合法/失败特征均值对比、auto_tag 计数；均为特征推断）")
    for split in SPLITS:
        ja = json_analyses[split]
        print(
            f"  {split}: docs={ja['docs']} | 严格JSON {ja['strict_json_ok_docs']}/{ja['docs']} "
            f"({fmt_pct(ja['strict_json_rate'])}) | 容错JSON {ja['json_ok_docs']}/{ja['docs']} "
            f"({fmt_pct(ja['json_valid_rate'])}) | 总失败={ja['json_fail_docs']} | 严格失败={ja['strict_fail_docs']} | "
            f"严格失败但容错修复={ja['strict_fail_but_tolerant_ok_docs']} "
            f"(严格-容错差值 {fmt_pct(ja['strict_vs_tolerant_gap'])} / {ja['strict_vs_tolerant_gap_docs']} 份)"
        )
        if not ja["samples"]:
            print("    无 json_ok=False 或 strict_json_ok=False 样本")
            continue
        fv = ja["features_valid_tolerant"]
        ff = ja["features_failed"]
        print(
            f"    特征均值 合法(n={fv['n']}) vs 失败(n={ff['n']}): "
            f"题数 {_mean_field(fv, 'gold_q')} vs {_mean_field(ff, 'gold_q')} | "
            f"input_chars {_mean_field(fv, 'input_chars')} vs {_mean_field(ff, 'input_chars')} | "
            f"gold_chars {_mean_field(fv, 'gold_chars')} vs {_mean_field(ff, 'gold_chars')} | "
            f"反斜杠 {_mean_field(fv, 'gold_backslashes')} vs {_mean_field(ff, 'gold_backslashes')} | "
            f"$ {_mean_field(fv, 'gold_dollars')} vs {_mean_field(ff, 'gold_dollars')} | "
            f"页数 {_mean_field(fv, 'pages')} vs {_mean_field(ff, 'pages')}"
        )
        if ja["auto_tag_counts"]:
            print(
                "    auto_tag(主标签): "
                + ", ".join(f"{k}={v}" for k, v in sorted(ja["auto_tag_counts"].items(), key=lambda kv: -kv[1]))
            )
            print(
                "    auto_tag(多标签): "
                + ", ".join(f"{k}={v}" for k, v in sorted(ja["all_tag_counts"].items(), key=lambda kv: -kv[1]))
            )
        for s in ja["samples"]:
            print(
                f"      idx={s['idx']:<3} {s['failure_kind']:<15} paper={s['paper_kind'] or '-':<14} "
                f"cols={s['cols']} ans={s['ans_mode'] or '-':<16} pages={s['pages']} ocr={s['ocr_kind'] or '-'} "
                f"gold_q={s['gold_q']} in={s['input_chars']} gold={s['gold_chars']} bslash={s['gold_backslashes']} "
                f"$={s['gold_dollars']} strict={s['strict_json_ok']} json={s['json_ok']} "
                f"tag={s['auto_tag']} all=[{s['all_tags']}]"
            )

    # ---- [3] test_real_ocr 选项失分 ----
    print("\n" + line)
    opts = opts_report
    ov = opts["overall"]
    print(
        f"[3] test_real_ocr 选项全对 ({fmt_pct(ov['opts_exact'])}) 失分拆解: "
        f"choice_gold={ov['choice_gold']} opts_ok={ov['opts_ok']} opts_lost={ov['opts_lost']}"
    )
    print(
        f"  失分构成: 未匹配选择题={ov['opts_lost_unmatched']} ({fmt_pct(safe_div(ov['opts_lost_unmatched'], ov['opts_lost']))}) | "
        f"已匹配但选项文本不全对={ov['opts_lost_matched_opts_wrong']} ({fmt_pct(safe_div(ov['opts_lost_matched_opts_wrong'], ov['opts_lost']))}) | "
        f"其中 JSON 失败文档贡献={ov['opts_lost_json_fail_docs']} ({fmt_pct(safe_div(ov['opts_lost_json_fail_docs'], ov['opts_lost']))})"
    )
    qm = opts["qtype_metrics"]
    print(
        f"  by_type 题型答案指标: single_choice gold={qm['single_choice']['gold']} matched={qm['single_choice']['matched']} "
        f"ans={qm['single_choice']['ans_ok']}/{qm['single_choice']['ans_gold']} ({fmt_pct(qm['single_choice']['ans_acc'])}) | "
        f"multi_choice gold={qm['multi_choice']['gold']} matched={qm['multi_choice']['matched']} "
        f"multi_choice ans={qm['multi_choice']['ans_ok']}/{qm['multi_choice']['ans_gold']} ({fmt_pct(qm['multi_choice']['ans_acc'])})"
    )
    print("  单选 vs 多选 (details 未分题型保存 opts_ok，混合文档无法精确分摊；下列为可精确归属的文档分组):")
    for r in opts["qtype_group_rows"]:
        print(
            f"    {r['value']:<18} 文档={r['docs']:<3} choice_gold={r['choice_gold']:<4} opts_ok={r['opts_ok']:<4} "
            f"opts_exact={fmt_pct(r['opts_exact']):<7} 失分={r['opts_lost']:<4} "
            f"(JSON失败文档贡献 {r['opts_lost_json_fail_docs']}, 未匹配 {r['opts_lost_unmatched']}, 匹配但选项不全对 {r['opts_lost_matched_opts_wrong']})"
        )
    for dim, label in (
        ("cols", "栏数 cols"),
        ("opt_layout", "选项排布 opt_layout"),
        ("ocr_kind", "OCR 类型 ocr_kind"),
        ("ans_mode", "答案位置 ans_mode"),
        ("paper_kind", "试卷类型 paper_kind"),
    ):
        print(f"  按 {label}:")
        for r in opts["dims"][dim]:
            print(
                f"    {r['value']:<24} 文档={r['docs']:<3} 选择题文档={r['choice_docs']:<3} choice_gold={r['choice_gold']:<4} "
                f"opts_ok={r['opts_ok']:<4} opts_exact={fmt_pct(r['opts_exact']):<7} 失分={r['opts_lost']:<3} "
                f"(未匹配 {r['opts_lost_unmatched']}, 匹配但选项不全对 {r['opts_lost_matched_opts_wrong']}, JSON失败文档贡献 {r['opts_lost_json_fail_docs']})"
            )
    c = opts["correlations"]
    print(
        f"  相关性(按文档, n={c['n_choice_docs']} 含选择题文档): "
        f"r(input_chars, opts_exact)={c['pearson_input_chars_vs_opts_exact']} | "
        f"r(gold_q, opts_exact)={c['pearson_gold_q_vs_opts_exact']} | "
        f"r(pages, opts_exact)={c['pearson_pages_vs_opts_exact']}"
    )
    for key, label in (("docs_full_opts", "选项全对文档"), ("docs_with_opt_loss", "存在选项失分文档")):
        p = opts["profiles"][key]
        print(
            f"  {label}: docs={p['docs']} 平均input_chars={fmt_num(p['mean_input_chars'])} (中位 {fmt_num(p['median_input_chars'])}) "
            f"平均题数={fmt_num(p['mean_gold_q'], 2)} 平均页数={fmt_num(p['mean_pages'], 2)} "
            f"双栏占比={fmt_pct(p['two_col_share'])} inline选项占比={fmt_pct(p['inline_opt_share'])} JSON失败文档={p['json_fail_docs']}"
        )
    for title, buckets in (("input_chars 四分位桶", opts["input_chars_buckets"]), ("题数 gold_q 四分位桶", opts["gold_q_buckets"])):
        print(f"  {title}:")
        for b in buckets:
            print(
                f"    {b['value']:<18} docs={b['docs']:<3} choice_gold={b['choice_gold']:<4} opts_ok={b['opts_ok']:<4} "
                f"opts_exact={fmt_pct(b['opts_exact']):<7} 失分={b['opts_lost']:<3} 占选项总失分={fmt_pct(b.get('share_of_total_opts_lost'))}"
            )

    # ---- [4] VL 消融 ----
    print("\n" + line)
    vl = vl_report
    print("[4] res_vl_ccace.json 原生视觉端到端逐页统计（原版 Qwen3.5-0.8B, 30 页原图, max_new_tokens=2048）")
    print(
        f"  页面={vl['pages']} | gold题数={vl['gold_total']} | pred题数={vl['pred_total']} | "
        f"count_MAE={vl['count_mae']} | 题数完全一致={vl['exact_pages']}/{vl['pages']} ({fmt_pct(vl['exact_count_rate'])})"
    )
    print(
        f"  JSON 合法={vl['json_ok_pages']}/{vl['pages']} ({fmt_pct(vl['json_valid_rate'])}) | "
        f"JSON 失败={vl['json_fail_pages']}/{vl['pages']}"
    )
    print(
        f"  过生成(pred>gold)={vl['over_generation_pages']} 页, 多出 {vl['over_generation_excess_questions']} 题 | "
        f"欠生成(0<pred<gold)={vl['under_generation_pages']} 页, 少 {vl['under_generation_deficit_questions']} 题 | "
        f"零预测(pred=0)={vl['zero_pred_pages']} 页 (JSON失败时 pred_q 记 0)"
    )
    print(
        f"  长耗时(sec>={int(VL_LONG_RUNTIME_SEC)}s)={vl['long_runtime_pages_ge_100s']} 页: 其中 JSON失败={vl['json_fail_long_runtime_pages']} 页, "
        f"JSON合法={vl['json_ok_long_runtime_pages']} 页 | JSON失败且 sec<100s={vl['json_fail_short_runtime_pages']} 页"
    )
    if vl["json_fail_short_page_ids"]:
        print(f"    JSON失败但未长耗时页: {vl['json_fail_short_page_ids']} (更像格式/语法错误而非撞 token 上限)")
    if vl["json_ok_long_page_ids"]:
        print(f"    JSON合法但仍长耗时页: {vl['json_ok_long_page_ids']} (过生成/接近 token 上限)")
    print(
        f"  说明: {vl['inference_note']}"
    )
    print("  逐页异常清单 (json失败 / 过生成 / 欠生成):")
    for p in vl["pages_detail"]:
        if (not p["json_ok"]) or p["over_generation"] or p["under_generation"]:
            flags = []
            if not p["json_ok"]:
                flags.append("json_fail")
            if p["zero_pred"]:
                flags.append("zero_pred")
            if p["over_generation"]:
                flags.append(f"over(+{p['pred_q'] - p['gold_q']})")
            if p["under_generation"]:
                flags.append(f"under(-{p['gold_q'] - p['pred_q']})")
            if p["long_runtime_ge_100s"]:
                flags.append("long>=100s")
            print(
                f"    {p['page_id']:<32} {p['subject']:<10} gold={p['gold_q']:<3} pred={p['pred_q']:<3} "
                f"abs_err={p['abs_err']:<3} sec={fmt_num(p['sec'], 2):<7} {','.join(flags)}"
            )
    print("  按科目汇总:")
    for s in vl["by_subject"]:
        print(
            f"    {s['subject']:<10} pages={s['pages']:<3} gold={s['gold_total']:<3} pred={s['pred_total']:<3} "
            f"MAE={fmt_num(s['count_mae'], 2):<5} json失败={s['json_fail_pages']:<2} 完全一致={s['exact_pages']:<2} "
            f"过生成={s['over_generation_pages']:<2} 欠生成={s['under_generation_pages']:<2} 长耗时={s['long_runtime_pages']:<2} "
            f"平均sec={fmt_num(s['mean_sec'], 1)}"
        )
    print("\n" + line)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def auto_tag_rules() -> dict[str, Any]:
    return {
        "description": (
            "基于 details 标志位与 ds 分片元特征/数量差异的客观规则标签，不是对模型 raw 输出的内省；"
            "主标签 auto_tag 按 priority 取首个命中，all_tags 记录全部命中"
        ),
        "priority": list(AUTO_TAG_PRIORITY),
        "long_output_truncation_suspect": (
            f"gold_chars >= {LONG_GOLD_CHARS} or input_chars >= {LONG_INPUT_CHARS}"
        ),
        "high_latex_escape_suspect": f"gold_backslashes >= {HIGH_BACKSLASHES}",
        "table_or_grouped_ans": f"layout.ans_mode in {list(TABLE_ANS_MODES)}",
        "coding_multiline": (
            "layout.types.coding > 0 and ('```' in gold_text or gold_text.count('\\n') >= 5)"
        ),
        "ocr_noise_corrupt": "layout.ocr_kind not in ['', 'digital'] (如 real_rapidocr / synthetic_noise)",
        "other": "以上规则均未命中",
    }


def main() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

    RES_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 读取 4 个分片 ----
    split_data: dict[str, dict[str, Any]] = {}
    checks: list[dict[str, Any]] = []
    for split in SPLITS:
        v2_res = load_json(v2_result_path(split))
        rules_res = load_json(rules_v2_path(split))
        rows = load_jsonl(ds_path(split))
        recs, v2_lm, rules_lm = build_records(v2_res, rules_res, rows)
        split_data[split] = {
            "v2_res": v2_res,
            "rules_res": rules_res,
            "rows": rows,
            "recs": recs,
            "v2_layout_mismatch": v2_lm,
            "rules_layout_mismatch": rules_lm,
        }
        checks.append(build_data_checks(split, v2_res, rules_res, rows, v2_lm, rules_lm))

    # ---- v1 Qwen3-0.6B (仅 seen/unseen，文件为裸 list) ----
    v1_metrics: dict[str, dict[str, Any]] = {}
    v1_availability: dict[str, bool] = {}
    for split in SPLITS:
        p = v1_model_path(split)
        if split in V1_SPLITS and p.exists():
            obj = load_json(p)
            details = obj.get("details", []) if isinstance(obj, dict) else obj
            v1_metrics[split] = summarize_v1(details or [])
            v1_availability[split] = True
        else:
            v1_availability[split] = False

    # ---- 原生视觉消融 ----
    vl_res = load_json(vl_ablation_path())

    # ---- 主对比 / 分题型 ----
    main_rows = build_main_rows(split_data, v1_metrics)
    per_type_rows = build_per_type_rows(split_data)

    # ---- ans_mode 拆解 ----
    breakdowns: dict[str, list[dict[str, Any]]] = {}
    ans_mode_report: dict[str, Any] = {}
    for split in POS_SPLITS:
        b_rows, total_lost = ans_mode_breakdown(split_data[split]["recs"])
        breakdowns[split] = b_rows
        ans_mode_report[split] = {"total_ans_lost": total_lost, "rows": b_rows}

    unseen_x_rows = ans_mode_type_table(
        split_data["test_unseen"]["recs"], ans_mode_report["test_unseen"]["total_ans_lost"]
    )
    seen_ocr_rows = build_seen_ocr_rows(split_data, breakdowns)

    # ---- JSON 失败归因 ----
    json_analyses = {
        split: analyze_json_failures(split, split_data[split]["recs"]) for split in SPLITS
    }
    all_failure_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        all_failure_rows.extend(json_analyses[split]["samples"])

    # ---- real_ocr 选项失分 ----
    opts_report = analyze_real_ocr_opts(split_data["test_real_ocr"]["recs"])

    # ---- VL 消融 ----
    vl_report = analyze_vl(vl_res)
    vl_rows = build_vl_comparison_rows(
        vl_report,
        split_data["test_real_ocr"]["v2_res"].get("summary", {}) or {},
        split_data["test_real_ocr"]["recs"],
    )

    # ---- 写 CSV ----
    out_paths = {
        "main_comparison_csv": str(CHART_DIR / "main_comparison.csv"),
        "per_type_metrics_csv": str(CHART_DIR / "per_type_metrics.csv"),
        "unseen_answer_breakdown_csv": str(CHART_DIR / "unseen_answer_breakdown.csv"),
        "unseen_ans_mode_x_type_csv": str(CHART_DIR / "unseen_ans_mode_x_type.csv"),
        "seen_and_ocr_ans_mode_csv": str(CHART_DIR / "seen_and_ocr_ans_mode.csv"),
        "json_failure_breakdown_csv": str(CHART_DIR / "json_failure_breakdown.csv"),
        "real_ocr_opts_breakdown_csv": str(CHART_DIR / "real_ocr_opts_breakdown.csv"),
        "vl_ablation_comparison_csv": str(CHART_DIR / "vl_ablation_comparison.csv"),
        "error_attribution_json": str(RES_DIR / "v2_error_attribution.json"),
    }
    write_csv(CHART_DIR / "main_comparison.csv", MAIN_FIELDS, main_rows)
    write_csv(CHART_DIR / "per_type_metrics.csv", PER_TYPE_FIELDS, per_type_rows)
    write_csv(CHART_DIR / "unseen_answer_breakdown.csv", UNSEEN_FIELDS, breakdowns["test_unseen"])
    write_csv(CHART_DIR / "unseen_ans_mode_x_type.csv", UNSEEN_X_FIELDS, unseen_x_rows)
    write_csv(CHART_DIR / "seen_and_ocr_ans_mode.csv", SEEN_OCR_FIELDS, seen_ocr_rows)
    write_csv(CHART_DIR / "json_failure_breakdown.csv", JSON_FAIL_FIELDS, all_failure_rows)
    write_csv(
        CHART_DIR / "real_ocr_opts_breakdown.csv",
        OPT_BREAKDOWN_FIELDS,
        opts_report["breakdown_rows"],
    )
    write_csv(CHART_DIR / "vl_ablation_comparison.csv", VL_FIELDS, vl_rows)

    # ---- 结构化归因报告 ----
    report: dict[str, Any] = {
        "meta": {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "script": str(pathlib.Path(__file__).resolve()),
            "model_v2": "Qwen/Qwen3.5-0.8B (v2 全题型 SFT, eval_v2.py 同口径)",
            "baseline_rules_v2": "规则栈 v2 (app.ingestion.pipeline.parse_and_extract, use_llm_assist=False)",
            "baseline_v1": "Qwen/Qwen3-0.6B 全参 SFT (v1, 仅 single_choice 合成数据)",
            "vl_ablation": "原版 Qwen/Qwen3.5-0.8B 原生视觉端到端, vl_eval/ccace 30 页",
            "ratio_scale": "所有 *_rate / 准确率 / 占比 字段均为 0~1 比率；CSV 与 JSON 一致",
            "idx_mapping": "details[k]['idx'] 对应 ds/test_*.jsonl 的行索引 (0-indexed)，统一用 rows[d['idx']] 关联",
            "caveats": [
                "res_v2_test_*.json 的 details 中没有保存原始生成字符串 raw 和 pred 列表；JSON 失败与答案失分归因只能基于 details 计数/标志位与 ds 元特征(长度、题数、反斜杠数、$ 数、页数、题型、ans_mode、ocr_kind)做交叉统计，所有推断均已在字段名/note 中注明，不对模型输出文本内容做任何虚构。",
                "auto_tag 为客观规则生成的特征推断标签(优先级见 auto_tag_rules)，不等价于已观察到的模型内部失败原因。",
                "test_unseen 的答案失分严格拆分为 JSON 失败文档失分(该文档 ans_gold 全失)与 JSON 成功文档失分(ans_gold-ans_ok)；JSON 成功文档内部无法再区分'未匹配'与'匹配但答错'，因为 details 未按题保存两者的联合标志。",
                "v1 Qwen3-0.6B 仅在 test_seen / test_unseen 上存在结果，且只在 single_choice 合成数据上训练评测；其匹配阈值 0.8/题干 0.97 与 v2 的 0.72/0.95 略有差异，且未记录 TypeAcc/CompSubOk/CodeOk/HallucRate；v1 的 json_ok 来自严格 json.loads(无容错修复)，因此 StrictJSON 与 JsonValid 同值。",
                "res_vl_ccace.json 的 details 只含 page_id/subject/gold_q/pred_q/abs_err/exact_count/json_ok/sec；'复读/截断' 只能依据 sec>=100s(接近 max_new_tokens=2048 上限的长耗时平台)、json_ok=false、pred_q==0、pred_q>gold_q 做特征推断。",
                "原生视觉消融在 vl_eval/ccace 30 页上评测，与文本主路径的 test_real_ocr(100 份, 808 题) 不是同一测试集，vl_ablation_comparison.csv 中仅对可类比的量级指标标注 comparable=yes，其余为 no/partial。",
                "test_real_ocr 的 opts_ok 在 details 中只按整份文档聚合保存，未按 single/multi 分题型保存；qtype 维度只能精确给出纯单选/纯多选文档分组(qtype_group)与 by_type 答案指标，混合文档(qtype=mixed_choice_docs)的选项全对率为混合口径。",
                "per_type_metrics.csv 中 precision = matched / pred 沿用 eval_v2.py 汇总口径；因 pred 按预测题型计数而 matched 按金标题型计数，个别题型 precision 可能略大于 1(题型误判但题干匹配)，这不是错误。",
            ],
            "auto_tag_rules": auto_tag_rules(),
        },
        "data_checks": checks,
        "v1_availability": v1_availability,
        "main_comparison": main_rows,
        "per_type_metrics": per_type_rows,
        "ans_mode_breakdown": ans_mode_report,
        "unseen_ans_mode_x_type": unseen_x_rows,
        "seen_and_ocr_ans_mode": seen_ocr_rows,
        "json_failure_attribution": {
            "auto_tag_rules": auto_tag_rules(),
            "splits": json_analyses,
        },
        "json_failure_samples": all_failure_rows,
        "real_ocr_opts": opts_report,
        "vl_ablation": vl_report,
        "vl_ablation_comparison": vl_rows,
        "outputs": out_paths,
    }

    (RES_DIR / "v2_error_attribution.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print_console_summary(
        split_data, breakdowns, unseen_x_rows, json_analyses, opts_report, vl_report, checks
    )
    print("\n已写入:")
    for k, v in out_paths.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

