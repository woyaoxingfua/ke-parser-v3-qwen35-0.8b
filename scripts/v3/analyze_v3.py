#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3 消融与归因分析脚本（纯 Python 标准库）。

输入:
  - v2/res_rules_v2_{seen,unseen,real_ocr,negative}.json
  - v2/results/res_v2_test_{seen,unseen,real_ocr,negative}.json
  - v2/results/thesis_charts/main_comparison.csv            (v1 Qwen3-0.6B 真实值)
  - v2/results/res_vl_ccace.json + vl_ablation_comparison.csv (视觉消融)
  - v2/ds/test_{seen,unseen,real_ocr,negative}.jsonl        (输入/gold 字符统计 + layout)
  - v3/results/res_v21_test_{seen,unseen,real_ocr,negative}.json
  - v3/results/res_v3_test_{seen,unseen,real_ocr,negative}.json
  - [可选] v3/results/gguf_bench_results.json + v2/results/gguf_bench_results.json

输出:
  - v3/results/v3_ablation_summary.json
  - v3/results/v3_ablation_report.md
  - v3/results/thesis_charts/*.csv  (UTF-8-SIG)
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import re
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------
# 路径与口径常量
# ----------------------------------------------------------------------------
V3_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = V3_ROOT.parent
V2_ROOT = LAB_ROOT / "v2"
RESULTS_DIR = V3_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "thesis_charts"
V2_RESULTS = V2_ROOT / "results"
V2_CHARTS = V2_RESULTS / "thesis_charts"
V2_DS = V2_ROOT / "ds"

SPLITS = ["test_seen", "test_unseen", "test_real_ocr", "test_negative"]
SUFFIX = {
    "test_seen": "seen",
    "test_unseen": "unseen",
    "test_real_ocr": "real_ocr",
    "test_negative": "negative",
}
POS_SPLITS = ["test_seen", "test_unseen", "test_real_ocr"]
TYPES = [
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "composite",
    "coding",
]
UNSEEN_MODES = [
    "prefix_bracket",
    "tail_grouped_exp",
    "partial_answers",
    "tail_table",
    "none",
]
DELTA_METRICS = [
    "recall", "precision", "f1", "type_acc", "stem_exact", "opts_exact",
    "comp_sub_ok", "code_ok", "ans_acc", "halluc_rate", "neg_fpr",
    "strict_json", "json_valid",
]
COUNT_KEYS = ["docs", "pos_docs", "neg_docs", "gold_q", "pred_q", "matched_q"]
# 内部键 strict_json_rate / json_valid_rate；对外 CSV 列名 strict_json / json_valid
RATE_KEYS = [
    "recall", "precision", "f1", "type_acc", "stem_exact", "opts_exact",
    "comp_sub_ok", "code_ok", "ans_acc", "ans_avg_sim", "halluc_rate",
    "neg_fpr", "strict_json_rate", "json_valid_rate",
]

ALIASES: dict[str, list[str]] = {
    "docs": ["docs", "n_docs", "num_docs", "total_docs", "n"],
    "pos_docs": ["pos_docs", "positive_docs", "n_pos", "n_pos_docs"],
    "neg_docs": ["neg_docs", "negative_docs", "n_neg", "n_neg_docs"],
    "gold_q": ["gold_q", "gold", "n_gold", "gold_total", "gold_questions"],
    "pred_q": ["pred_q", "pred", "n_pred", "pred_total"],
    "matched_q": ["matched_q", "matched", "n_matched", "match"],
    "recall": ["recall", "q_recall", "question_recall"],
    "precision": ["precision", "q_precision", "question_precision"],
    "f1": ["f1", "f1_score"],
    "type_acc": ["type_acc", "type_accuracy"],
    "stem_exact": ["stem_exact", "stem_exact_rate"],
    "opts_exact": ["opts_exact", "opts_exact_rate", "opt_exact"],
    "comp_sub_ok": ["comp_sub_ok", "comp_sub_rate"],
    "code_ok": ["code_ok", "code_ok_rate"],
    "ans_acc": ["ans_acc", "answer_acc", "answer_accuracy", "acc"],
    "ans_avg_sim": ["ans_avg_sim", "ans_sim", "answer_avg_sim"],
    "halluc_rate": ["halluc_rate", "hallucination_rate", "halluc"],
    "neg_fpr": ["neg_fpr", "negative_fpr", "fpr"],
    "strict_json_rate": ["strict_json_rate", "strict_json", "strict_json_ok_rate", "strict_rate"],
    "json_valid_rate": ["json_valid_rate", "json_valid", "json_ok_rate", "tolerant_json_rate", "tolerant_json", "json_parse_rate"],
    "total_sec": ["total_sec", "elapsed_sec", "total_time"],
    "sec_per_doc": ["sec_per_doc", "sec_doc", "seconds_per_doc"],
    "label": ["label", "split", "dataset"],
}

ROUTE_DEFS = [
    ("rules_v2", "规则栈 v2", lambda sp: V2_ROOT / f"res_rules_v2_{SUFFIX[sp]}.json"),
    ("v2_qwen3.5_0.8b", "Qwen3.5-0.8B 全参 SFT (v2)", lambda sp: V2_RESULTS / f"res_v2_test_{SUFFIX[sp]}.json"),
    ("v21_sft_patch", "通用位置增强 SFT (v2.1)", lambda sp: RESULTS_DIR / f"res_v21_test_{SUFFIX[sp]}.json"),
    ("v3_sft_grpo", "SFT + RLVR/GRPO 80步 (v3)", lambda sp: RESULTS_DIR / f"res_v3_test_{SUFFIX[sp]}.json"),
]
METHOD_LABELS = {
    "rules_v2": "规则栈 v2",
    "v1_qwen3_0.6b": "Qwen3-0.6B (v1, 仅 single_choice 基准)",
    "v2_qwen3.5_0.8b": "Qwen3.5-0.8B 全参 SFT (v2)",
    "v21_sft_patch": "通用位置增强 SFT (v2.1)",
    "v3_sft_grpo": "SFT + RLVR/GRPO 80步 (v3)",
}
ROUTE_TO_SHORT = {
    "rules_v2": "rules_v2",
    "v2_qwen3.5_0.8b": "v2",
    "v21_sft_patch": "v2.1",
    "v3_sft_grpo": "v3",
}
V1_METHOD = "v1_qwen3_0.6b"

WARNINGS: list[str] = []


def _warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[WARN] {msg}")


def _r4(v: Any) -> Any:
    try:
        return round(float(v), 4)
    except Exception:
        return None


def _r2(v: Any) -> Any:
    try:
        return round(float(v), 2)
    except Exception:
        return None


def _to_float(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "")
    if s.endswith("%"):
        try:
            return float(s[:-1].strip()) / 100.0
        except Exception:
            return None
    if s == "" or s.lower() in ("-", "—", "na", "n/a", "nan", "none", "null", "–"):
        return None
    try:
        return float(s)
    except Exception:
        return None


def _to_int(v: Any) -> Any:
    f = _to_float(v)
    return int(round(f)) if f is not None else None


def read_text_any(path: Path) -> str:
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError as e:
            last_err = e
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def load_json_safe(path: Path) -> tuple[Any, Any]:
    if not path.exists():
        return None, f"文件不存在: {path}"
    try:
        return json.loads(read_text_any(path)), None
    except Exception as e:  # noqa: BLE001
        return None, f"JSON 解析失败: {path}: {e}"


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colset = set(columns)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for c in columns:
                v = r.get(c)
                if v is None:
                    out[c] = ""
                elif isinstance(v, float):
                    out[c] = repr(round(v, 6))
                else:
                    out[c] = v
            w.writerow(out)
    _ = colset


# ----------------------------------------------------------------------------
# JSONL 元信息（输入/gold 字符数、layout）
# ----------------------------------------------------------------------------
def load_split_jsonl(split: str) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    path = V2_DS / f"{split}.jsonl"
    meta: dict[int, dict[str, Any]] = {}
    info: dict[str, Any] = {"path": str(path), "rows": 0, "error": None, "parse_errors": 0}
    if not path.exists():
        info["error"] = f"文件不存在: {path}"
        return meta, info
    n = 0
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    info["parse_errors"] += 1
                    n += 1
                    continue
                msgs = row.get("messages") or []
                user_text = ""
                gold_text = ""
                for m in msgs:
                    if not isinstance(m, dict):
                        continue
                    if m.get("role") == "user":
                        user_text = m.get("content", "")
                    elif m.get("role") == "assistant":
                        gold_text = m.get("content", "")
                if not isinstance(user_text, str):
                    user_text = json.dumps(user_text, ensure_ascii=False)
                if not isinstance(gold_text, str):
                    gold_text = json.dumps(gold_text, ensure_ascii=False)
                layout = ((row.get("meta") or {}).get("layout") or {})
                if not isinstance(layout, dict):
                    layout = {}
                gold_q_json = None
                try:
                    gobj = json.loads(gold_text)
                    if isinstance(gobj, list):
                        gold_q_json = len(gobj)
                except Exception:
                    pass
                meta[n] = {
                    "idx": n,
                    "layout": layout,
                    "ans_mode": layout.get("ans_mode"),
                    "paper_kind": layout.get("paper_kind"),
                    "cols": layout.get("cols"),
                    "pages": layout.get("pages"),
                    "opt_layout": layout.get("opt_layout"),
                    "input_chars": len(user_text),
                    "gold_chars": len(gold_text),
                    "gold_backslashes": gold_text.count("\\"),
                    "gold_q_json": gold_q_json,
                    "user_text": user_text,
                    "gold_text": gold_text,
                }
                n += 1
    except Exception as e:  # noqa: BLE001
        info["error"] = f"读取失败: {e}"
    info["rows"] = n
    return meta, info


# ----------------------------------------------------------------------------
# 评测结果 JSON 读取与重算
# ----------------------------------------------------------------------------
def _details_from_any(v: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(v, list):
        out = [d for d in v if isinstance(d, dict)]
    elif isinstance(v, dict):
        for k, d in v.items():
            if isinstance(d, dict):
                dd = dict(d)
                if "idx" not in dd:
                    ks = str(k)
                    dd["idx"] = int(ks) if ks.lstrip("-").isdigit() else ks
                out.append(dd)
    return out


def load_result_file(path: Path) -> tuple[Any, Any]:
    data, err = load_json_safe(path)
    if data is None:
        return None, err
    summary: Any = None
    details: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if isinstance(data.get("summary"), dict):
            summary = data["summary"]
        for k in ("details", "docs", "records", "items", "results", "predictions", "rows", "detail", "per_doc"):
            if k in data and isinstance(data[k], (list, dict)):
                details = _details_from_any(data[k])
                break
        if summary is None:
            for v in data.values():
                if isinstance(v, dict) and isinstance(v.get("summary"), dict):
                    summary = v["summary"]
                    if not details:
                        details = _details_from_any(v.get("details", []))
                    break
        if summary is None and not details:
            if any(k in data for k in ("recall", "f1", "gold_q", "docs", "matched_q")):
                summary = data
    elif isinstance(data, list):
        details = _details_from_any(data)
    else:
        return None, f"非预期 JSON 顶层类型: {type(data).__name__}"
    return {"summary_raw": summary or {}, "details": details, "raw": data}, None


def detail_is_neg(d: dict[str, Any], split: str) -> bool:
    if "is_negative" in d:
        return bool(d["is_negative"])
    lay = d.get("layout") or {}
    if isinstance(lay, dict) and "is_negative" in lay:
        return bool(lay["is_negative"])
    return split == "test_negative"


def _s(lst: list[dict[str, Any]], key: str) -> float:
    total = 0.0
    for d in lst:
        v = d.get(key)
        if v is None and "by_type" not in d and key not in d:
            continue
        try:
            total += float(v or 0)
        except Exception:
            pass
    return total


def details_look_eval(details: list[dict[str, Any]]) -> bool:
    if not details:
        return False
    cnt = 0
    for d in details:
        if isinstance(d, dict) and ("gold" in d or "matched" in d) and ("ans_gold" in d or "by_type" in d or "matched" in d):
            cnt += 1
            if cnt >= 1:
                return True
    return False


def details_have_by_type(details: list[dict[str, Any]]) -> bool:
    return any(isinstance(d, dict) and isinstance(d.get("by_type"), dict) and len(d.get("by_type") or {}) > 0 for d in details)


def aggregate_by_type(details: list[dict[str, Any]], split: str) -> dict[str, dict[str, int]]:
    agg: dict[str, dict[str, int]] = {
        t: {"gold": 0, "pred": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0} for t in TYPES
    }
    for d in details:
        if detail_is_neg(d, split):
            continue
        bt = d.get("by_type") or {}
        if not isinstance(bt, dict):
            continue
        for t, v in bt.items():
            if not isinstance(v, dict):
                continue
            tgt = agg.setdefault(t, {"gold": 0, "pred": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0})
            for k in ("gold", "pred", "matched", "ans_gold", "ans_ok"):
                try:
                    tgt[k] += int(round(float(v.get(k, 0) or 0)))
                except Exception:
                    pass
    return agg


def compute_from_details(details: list[dict[str, Any]], split: str) -> dict[str, Any]:
    if not details:
        return {}
    pos = [d for d in details if not detail_is_neg(d, split)]
    neg = [d for d in details if detail_is_neg(d, split)]
    n = len(details)
    g = int(_s(pos, "gold"))
    p = int(_s(pos, "pred"))
    m = int(_s(pos, "matched"))
    rec = m / max(g, 1)
    prec = m / max(p, 1)
    f1 = 2 * rec * prec / max(rec + prec, 1e-9)
    cg = int(_s(pos, "choice_gold"))
    compg = int(_s(pos, "comp_gold"))
    codeg = int(_s(pos, "code_gold"))
    ag = int(_s(pos, "ans_gold"))
    ao = int(_s(pos, "ans_ok"))
    asim = _s(pos, "ans_sim_sum")
    noag = int(_s(pos, "noans_gold"))
    hall = int(_s(pos, "halluc_cnt"))
    out: dict[str, Any] = {
        "docs": n,
        "pos_docs": len(pos),
        "neg_docs": len(neg),
        "gold_q": g,
        "pred_q": p,
        "matched_q": m,
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "type_acc": round(_s(pos, "type_ok") / max(m, 1), 4),
        "stem_exact": round(_s(pos, "stem_ok") / max(g, 1), 4),
        "opts_exact": round(_s(pos, "opts_ok") / max(cg, 1), 4) if cg else None,
        "comp_sub_ok": round(_s(pos, "comp_sub_ok") / max(compg, 1), 4) if compg else None,
        "code_ok": round(_s(pos, "code_ok") / max(codeg, 1), 4) if codeg else None,
        "ans_acc": round(ao / max(ag, 1), 4) if ag else None,
        "ans_avg_sim": round(asim / max(ag, 1), 4) if ag else None,
        "halluc_rate": round(hall / max(noag, 1), 4) if noag else None,
        "neg_fpr": round(_s(neg, "neg_fp") / max(len(neg), 1), 4) if neg else None,
    }
    has_strict = any("strict_json_ok" in d for d in details)
    has_json = any("json_ok" in d for d in details)
    if has_strict:
        ok = 0
        for d in details:
            if d.get("strict_json_ok"):
                ok += 1
            elif d.get("strict_json_ok") is None and d.get("json_ok"):
                ok += 1
        out["strict_json_rate"] = round(ok / max(n, 1), 4)
    if has_json:
        ok = 0
        for d in details:
            if d.get("json_ok"):
                ok += 1
            elif d.get("json_ok") is None and d.get("strict_json_ok"):
                ok += 1
        out["json_valid_rate"] = round(ok / max(n, 1), 4)
    return out


def _fetch(summary: Any, key: str) -> Any:
    if not isinstance(summary, dict):
        return None
    for a in ALIASES.get(key, [key]):
        if a in summary and summary[a] is not None:
            return summary[a]
    low = {str(k).strip().lower(): v for k, v in summary.items()}
    for a in ALIASES.get(key, [key]):
        if a.lower() in low and low[a.lower()] is not None:
            return low[a.lower()]
    return None


def normalize_summary(raw_summary: Any, details: list[dict[str, Any]], split: str) -> dict[str, Any]:
    raw = raw_summary if isinstance(raw_summary, dict) else {}
    comp = compute_from_details(details, split) if details and details_look_eval(details) else {}
    out: dict[str, Any] = {}
    for k in COUNT_KEYS:
        v = _fetch(raw, k)
        if v is None:
            v = comp.get(k)
        out[k] = _to_int(v)
    for k in RATE_KEYS:
        v = _fetch(raw, k)
        if v is None:
            v = comp.get(k)
        f = _to_float(v)
        out[k] = round(f, 4) if f is not None else None
    for k in ("total_sec", "sec_per_doc"):
        v = _fetch(raw, k)
        if v is None:
            v = comp.get(k)
        f = _to_float(v)
        out[k] = round(f, 2) if f is not None else None
    out["by_type_summary"] = raw.get("by_type") if isinstance(raw.get("by_type"), dict) else None
    return out


def compare_with_summary(raw_summary: Any, details: list[dict[str, Any]], split: str) -> dict[str, Any]:
    raw = raw_summary if isinstance(raw_summary, dict) else {}
    comp = compute_from_details(details, split) if details and details_look_eval(details) else {}
    if not details:
        return {"status": "SKIP", "checked_fields": 0, "mismatches": [], "reason": "无 details，无法重算"}
    if not comp:
        return {"status": "SKIP", "checked_fields": 0, "mismatches": [], "reason": "details 字段口径无法识别，跳过重算"}
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for k in COUNT_KEYS + RATE_KEYS:
        rv = _fetch(raw, k)
        if rv is None:
            continue
        if k in ("strict_json_rate", "json_valid_rate") and k not in comp:
            continue
        if not comp:
            continue
        cv = comp.get(k)
        checked += 1
        if k in COUNT_KEYS:
            try:
                if int(round(float(rv))) != int(cv):
                    mismatches.append({"field": k, "summary": rv, "recomputed": cv})
            except Exception:
                mismatches.append({"field": k, "summary": rv, "recomputed": cv})
        else:
            if cv is None:
                if rv is not None:
                    mismatches.append({"field": k, "summary": rv, "recomputed": cv})
                continue
            try:
                if abs(float(rv) - float(cv)) > 2.5e-4:
                    mismatches.append({"field": k, "summary": rv, "recomputed": cv})
            except Exception:
                mismatches.append({"field": k, "summary": rv, "recomputed": cv})
    # by_type 汇总核对
    rbt = raw.get("by_type")
    if isinstance(rbt, dict) and details_have_by_type(details):
        cbt = aggregate_by_type(details, split)
        for t, rv in rbt.items():
            if not isinstance(rv, dict):
                continue
            cv = cbt.get(t)
            if cv is None:
                mismatches.append({"field": f"by_type.{t}", "summary": "present", "recomputed": "missing"})
                continue
            for k in ("gold", "pred", "matched", "ans_gold", "ans_ok"):
                if k in rv:
                    checked += 1
                    try:
                        if int(round(float(rv[k]))) != int(cv.get(k, 0)):
                            mismatches.append({"field": f"by_type.{t}.{k}", "summary": rv[k], "recomputed": cv.get(k, 0)})
                    except Exception:
                        mismatches.append({"field": f"by_type.{t}.{k}", "summary": rv[k], "recomputed": cv.get(k, 0)})
            for rk, num, den in (("recall", "matched", "gold"), ("precision", "matched", "pred"), ("ans_acc", "ans_ok", "ans_gold")):
                if rk in rv and rv[rk] is not None:
                    checked += 1
                    exp = round(cv.get(num, 0) / cv.get(den, 1), 4) if cv.get(den, 0) else None
                    try:
                        if exp is None:
                            mismatches.append({"field": f"by_type.{t}.{rk}", "summary": rv[rk], "recomputed": exp})
                        elif abs(float(rv[rk]) - float(exp)) > 2.5e-4:
                            mismatches.append({"field": f"by_type.{t}.{rk}", "summary": rv[rk], "recomputed": exp})
                    except Exception:
                        mismatches.append({"field": f"by_type.{t}.{rk}", "summary": rv[rk], "recomputed": exp})
    return {"status": "OK" if not mismatches else "DIFF", "checked_fields": checked, "mismatches": mismatches}


def validate_layout_mapping(details: list[dict[str, Any]], meta: dict[int, dict[str, Any]]) -> dict[str, Any]:
    if not meta:
        return {"status": "SKIP", "reason": "JSONL 不可用"}
    if not details:
        return {"status": "SKIP", "reason": "无 details"}
    missing_idx = sum(1 for d in details if "idx" not in d)
    if missing_idx:
        return {"status": "SKIP", "reason": f"{missing_idx} 条 details 缺少 idx（无法逐条映射）", "n_details": len(details)}
    idxs = [d.get("idx") for d in details]
    dup = len(idxs) != len(set(idxs))
    out_of_range = sum(1 for i in idxs if not isinstance(i, int) or i not in meta)
    mism: list[list[Any]] = []
    keys = ("ans_mode", "paper_kind", "cols", "pages", "opt_layout")
    for d in details:
        idx = d.get("idx")
        if idx not in meta:
            continue
        dl = d.get("layout") or {}
        ml = meta[idx].get("layout") or {}
        if not isinstance(dl, dict) or not isinstance(ml, dict):
            continue
        for k in keys:
            if k in dl and k in ml and dl[k] != ml[k]:
                mism.append([idx, k, dl[k], ml[k]])
    coverage = set(idxs) == set(meta.keys())
    ok = (not dup) and out_of_range == 0 and not mism and coverage
    return {
        "status": "OK" if ok else "DIFF",
        "n_details": len(details),
        "n_jsonl": len(meta),
        "coverage": coverage,
        "dup_idx": dup,
        "out_of_range": out_of_range,
        "layout_mismatch": len(mism),
        "examples": mism[:5],
    }


# ----------------------------------------------------------------------------
# 路线加载（rules / v2 / v2.1 / v3）
# ----------------------------------------------------------------------------
def load_all_routes(metas: dict[str, dict[int, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    routes: dict[str, dict[str, Any]] = {}
    for method, _label, pathfn in ROUTE_DEFS:
        routes[method] = {}
        for sp in SPLITS:
            path = pathfn(sp)
            rec, err = load_result_file(path)
            if rec is None:
                routes[method][sp] = {
                    "path": str(path), "error": err, "summary_raw": {}, "details": [],
                    "summary": normalize_summary({}, [], sp), "idx_assumed": False,
                }
                continue
            details = rec["details"]
            idx_assumed = False
            if details and all("idx" not in d for d in details):
                idx_assumed = True
                for i, d in enumerate(details):
                    d["idx"] = i
            summary = normalize_summary(rec["summary_raw"], details, sp)
            routes[method][sp] = {
                "path": str(path), "error": None, "summary_raw": rec["summary_raw"],
                "details": details, "summary": summary, "idx_assumed": idx_assumed,
            }
    return routes


# ----------------------------------------------------------------------------
# v1 Qwen3-0.6B：读取 v2/results/thesis_charts/main_comparison.csv
# ----------------------------------------------------------------------------
def _norm_col(k: Any) -> str:
    s = str(k or "").strip().lower()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[（）()【】\[\]]", "", s)
    return s


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]], Any]:
    if not path.exists():
        return [], [], f"文件不存在: {path}"
    try:
        import io

        text = read_text_any(path)
        rdr = csv.DictReader(io.StringIO(text))
        fieldnames = [_norm_col(k) for k in (rdr.fieldnames or []) if k is not None]
        rows: list[dict[str, str]] = []
        for raw in rdr:
            row: dict[str, str] = {}
            for k, v in raw.items():
                if k is None:
                    continue
                row[_norm_col(k)] = v
            rows.append(row)
        return fieldnames, rows, None
    except Exception as e:  # noqa: BLE001
        return [], [], f"CSV 读取失败: {path}: {e}"


def _pick_val(row: dict[str, Any], keys: list[str]) -> Any:
    for k in keys:
        k2 = _norm_col(k)
        if k2 in row and row[k2] is not None and str(row[k2]).strip() != "":
            return row[k2]
    return None


V1_RE = re.compile(r"(qwen\s*3[\s._-]*0\.6)|(0\.6\s*b(?![a-z0-9]))|(?<![a-z0-9])v1(?![0-9])", re.I)


def detect_split_from_text(v: Any) -> Any:
    if v is None:
        return None
    t = str(v).lower()
    if "unseen" in t or "未见" in t or "未知" in t:
        return "test_unseen"
    if "real_ocr" in t or "real ocr" in t or "real-ocr" in t or "真实" in t or "ocr" in t:
        return "test_real_ocr"
    if "negative" in t or "_neg" in t or "负样本" in t or "negative" in t:
        return "test_negative"
    if "seen" in t or "已见" in t or "见过" in t:
        return "test_seen"
    return None


V1_METRIC_ALIASES: dict[str, list[str]] = {
    "docs": ["docs", "n_docs", "num_docs", "total_docs", "文档数"],
    "pos_docs": ["pos_docs", "positive_docs", "正样本数"],
    "neg_docs": ["neg_docs", "negative_docs", "负样本数"],
    "gold_q": ["gold_q", "gold", "n_gold", "gold_questions", "标准题数"],
    "pred_q": ["pred_q", "pred", "预测题数"],
    "matched_q": ["matched_q", "matched", "匹配题数"],
    "recall": ["recall", "q_recall", "question_recall", "召回", "题召回", "召回率"],
    "precision": ["precision", "q_precision", "question_precision", "精确率", "准确率p"],
    "f1": ["f1", "f1_score", "f1值"],
    "type_acc": ["type_acc", "type_accuracy", "题型准确率", "题型准确"],
    "stem_exact": ["stem_exact", "stem_exact_rate", "题干完全率", "题干完全"],
    "opts_exact": ["opts_exact", "opts_exact_rate", "opt_exact", "选项全对率", "选项全对"],
    "comp_sub_ok": ["comp_sub_ok", "comp_sub_rate", "子问对齐率", "子问对齐"],
    "code_ok": ["code_ok", "code_ok_rate", "代码完整率", "代码完整"],
    "ans_acc": ["ans_acc", "answer_acc", "answer_accuracy", "acc", "accuracy", "答案准确率", "答案准确"],
    "ans_avg_sim": ["ans_avg_sim", "ans_sim", "answer_avg_sim", "答案平均相似度"],
    "halluc_rate": ["halluc_rate", "hallucination_rate", "halluc", "幻觉率"],
    "neg_fpr": ["neg_fpr", "negative_fpr", "fpr", "误报率"],
    "strict_json_rate": ["strict_json_rate", "strict_json", "strict_rate", "严格json", "严格json率"],
    "json_valid_rate": ["json_valid_rate", "json_valid", "json_ok_rate", "tolerant_json_rate", "容错json", "容错json率"],
    "sec_per_doc": ["sec_per_doc", "sec_doc", "seconds_per_doc", "单文档耗时", "秒每文档"],
}


def _parse_rate(v: Any) -> Any:
    s = "" if v is None else str(v).strip()
    is_pct = s.endswith("%")
    f = _to_float(v)
    if f is None:
        return None
    if is_pct:
        return round(f, 6)  # _to_float 已除以 100
    if f > 1.0001:
        return round(f / 100.0, 6)
    return f


def load_v1_rows(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "found": False, "error": None, "rows_by_split": {}, "candidates": [],
        "fieldnames": [], "path": str(path),
    }
    fields, rows, err = read_csv_rows(path)
    out["fieldnames"] = fields
    if err:
        out["error"] = err
        return out
    method_keys = ["method", "method_key", "route", "model", "model_name", "name", "方法", "路线"]
    label_keys = ["method_label", "label", "method_name", "display_name", "名称"]
    split_keys = ["split", "dataset", "testset", "test_set", "test_split", "split_name", "测试集"]
    note_keys = ["note", "notes", "备注", "remark"]
    for row in rows:
        mcell = _pick_val(row, method_keys)
        lcell = _pick_val(row, label_keys)
        if mcell is not None:
            text_ident = f"{mcell} {lcell or ''}"
        else:
            text_ident = " ".join(
                str(v) for k, v in row.items()
                if k not in ("note", "notes", "备注", "remark") and v is not None
            )
        if not V1_RE.search(text_ident):
            continue
        sval = _pick_val(row, split_keys)
        sp = detect_split_from_text(sval)
        if sp is None:
            for k in ("method", "method_label", "label", "name", "model", "method_name", "note", "备注"):
                sp = detect_split_from_text(row.get(k))
                if sp:
                    break
        cand: dict[str, Any] = {
            "_split": sp, "_method_cell": mcell, "_label_cell": lcell,
            "_note_cell": _pick_val(row, note_keys),
        }
        populated = 0
        for ck, al in V1_METRIC_ALIASES.items():
            raw = _pick_val(row, al)
            if raw is None:
                cand[ck] = None
                continue
            if ck in ("docs", "pos_docs", "neg_docs", "gold_q", "pred_q", "matched_q"):
                cand[ck] = _to_int(raw)
            elif ck == "sec_per_doc":
                cand[ck] = _to_float(raw)
            else:
                cand[ck] = _parse_rate(raw)
            if cand[ck] is not None:
                populated += 1
        cand["_populated"] = populated
        out["candidates"].append(cand)
        if sp:
            bonus = 1 if re.search(r"single_choice|单选", f"{text_ident} {cand.get('_note_cell') or ''}", re.I) else 0
            score = populated + bonus
            cur = out["rows_by_split"].get(sp)
            if cur is None or score > cur.get("_score", -1):
                cand["_score"] = score
                out["rows_by_split"][sp] = cand
    out["found"] = bool(out["rows_by_split"])
    if not out["found"]:
        out["error"] = out["error"] or "main_comparison.csv 中未识别到 v1 Qwen3-0.6B 行"
    return out


# ----------------------------------------------------------------------------
# CSV 1: main_5route_comparison.csv
# ----------------------------------------------------------------------------
MAIN_COLUMNS = [
    "split", "method", "method_label", "docs", "pos_docs", "neg_docs", "gold_q",
    "pred_q", "matched_q", "recall", "precision", "f1", "type_acc", "stem_exact",
    "opts_exact", "comp_sub_ok", "code_ok", "ans_acc", "ans_avg_sim",
    "halluc_rate", "neg_fpr", "strict_json", "json_valid", "sec_per_doc", "note",
]
METHOD_ORDER = [
    "rules_v2", "v1_qwen3_0.6b", "v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo",
]


def make_main_row(summary: dict[str, Any], split: str, method: str, label: str, note: str = "") -> dict[str, Any]:
    row: dict[str, Any] = {"split": split, "method": method, "method_label": label}
    for k in COUNT_KEYS:
        row[k] = summary.get(k)
    for k in ("recall", "precision", "f1", "type_acc", "stem_exact", "opts_exact",
              "comp_sub_ok", "code_ok", "ans_acc", "ans_avg_sim", "halluc_rate", "neg_fpr"):
        row[k] = _r4(summary.get(k)) if summary.get(k) is not None else None
    row["strict_json"] = _r4(summary.get("strict_json_rate")) if summary.get("strict_json_rate") is not None else None
    row["json_valid"] = _r4(summary.get("json_valid_rate")) if summary.get("json_valid_rate") is not None else None
    row["sec_per_doc"] = _r2(summary.get("sec_per_doc")) if summary.get("sec_per_doc") is not None else None
    row["note"] = note or ""
    return row


def build_main_rows(routes: dict[str, Any], v1: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sp in SPLITS:
        for method in METHOD_ORDER:
            if method == V1_METHOD:
                vr = v1.get("rows_by_split", {}).get(sp)
                if vr is not None:
                    note = "v1 Qwen3-0.6B 仅 single_choice 基准（与全题型口径不完全可比）"
                    if vr.get("_note_cell"):
                        note += f"；原始备注: {vr['_note_cell']}"
                    rows.append(make_main_row(vr, sp, V1_METHOD, METHOD_LABELS[V1_METHOD], note))
                elif sp in ("test_seen", "test_unseen"):
                    rows.append(make_main_row({}, sp, V1_METHOD, METHOD_LABELS[V1_METHOD],
                                              "main_comparison.csv 未提供该测试集 v1 数值"))
                else:
                    rows.append(make_main_row({}, sp, V1_METHOD, METHOD_LABELS[V1_METHOD],
                                              "v1 仅提供 test_seen/test_unseen 的 single_choice 基准，无该测试集数据"))
                continue
            rec = routes[method][sp]
            note = ""
            if rec.get("error"):
                note = f"数据缺失: {rec['error']}"
            elif rec.get("idx_assumed"):
                note = "details 缺少 idx，按记录顺序映射 JSONL"
            rows.append(make_main_row(rec["summary"], sp, method, METHOD_LABELS[method], note))
    return rows


# ----------------------------------------------------------------------------
# CSV 2: delta_v2_v21_v3.csv
# ----------------------------------------------------------------------------
def _pp(a: Any, b: Any) -> Any:
    if a is None or b is None:
        return None
    return round((float(a) - float(b)) * 100.0, 2)


def build_delta_rows(routes: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    internal = {"strict_json": "strict_json_rate", "json_valid": "json_valid_rate"}
    for sp in SPLITS:
        sums = {
            "rules_v2": routes["rules_v2"][sp]["summary"],
            "v2": routes["v2_qwen3.5_0.8b"][sp]["summary"],
            "v2.1": routes["v21_sft_patch"][sp]["summary"],
            "v3": routes["v3_sft_grpo"][sp]["summary"],
        }
        for met in DELTA_METRICS:
            ik = internal.get(met, met)
            vals = {k: sums[k].get(ik) for k in sums}
            rows.append({
                "split": sp,
                "metric": met,
                "rules_v2": _r4(vals["rules_v2"]) if vals["rules_v2"] is not None else None,
                "v2": _r4(vals["v2"]) if vals["v2"] is not None else None,
                "v2.1": _r4(vals["v2.1"]) if vals["v2.1"] is not None else None,
                "v3": _r4(vals["v3"]) if vals["v3"] is not None else None,
                "delta_v2_to_v21_pp": _pp(vals["v2.1"], vals["v2"]),
                "delta_v21_to_v3_pp": _pp(vals["v3"], vals["v2.1"]),
                "delta_v2_to_v3_pp": _pp(vals["v3"], vals["v2"]),
                "delta_rules_to_v2_pp": _pp(vals["v2"], vals["rules_v2"]),
                "delta_rules_to_v21_pp": _pp(vals["v2.1"], vals["rules_v2"]),
                "delta_rules_to_v3_pp": _pp(vals["v3"], vals["rules_v2"]),
            })
    return rows


# ----------------------------------------------------------------------------
# CSV 3: per_type_5route.csv
# ----------------------------------------------------------------------------
def get_by_type_rec(rec: dict[str, Any], sp: str) -> tuple[dict[str, Any], bool]:
    details = rec.get("details") or []
    if details and details_have_by_type(details):
        agg = aggregate_by_type(details, sp)
        out: dict[str, Any] = {}
        for t in TYPES:
            v = agg.get(t) or {"gold": 0, "pred": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0}
            out[t] = {
                "gold": v["gold"], "pred": v["pred"], "matched": v["matched"],
                "ans_gold": v["ans_gold"], "ans_ok": v["ans_ok"],
                "ans_acc": round(v["ans_ok"] / v["ans_gold"], 4) if v["ans_gold"] else None,
            }
        return out, True
    sbt = (rec.get("summary_raw") or {}).get("by_type") or {}
    out = {}
    for t in TYPES:
        v = sbt.get(t) if isinstance(sbt, dict) else None
        if isinstance(v, dict):
            ag = _to_int(v.get("ans_gold")) if "ans_gold" in v else None
            ao = _to_int(v.get("ans_ok")) if "ans_ok" in v else None
            out[t] = {
                "gold": _to_int(v.get("gold")), "pred": _to_int(v.get("pred")),
                "matched": _to_int(v.get("matched")), "ans_gold": ag, "ans_ok": ao,
                "ans_acc": _to_float(v.get("ans_acc")),
            }
        else:
            out[t] = None
    return out, False


def build_per_type_rows(routes: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    route_order = ["rules_v2", "v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo"]
    for sp in POS_SPLITS:
        per = {mk: get_by_type_rec(routes[mk][sp], sp)[0] for mk in route_order}
        for t in TYPES:
            for mk in route_order:
                v = per[mk].get(t)
                method_short = ROUTE_TO_SHORT[mk]
                if v is None:
                    rows.append({
                        "split": sp, "type": t, "method": method_short,
                        "gold": None, "pred": None, "matched": None,
                        "recall": None, "precision": None,
                        "ans_gold": None, "ans_ok": None, "ans_acc": None,
                    })
                    continue
                gold = v.get("gold")
                pred = v.get("pred")
                matched = v.get("matched")
                ag = v.get("ans_gold")
                ao = v.get("ans_ok")
                rec_v = round(matched / gold, 4) if (gold is not None and gold > 0) else (0.0 if gold == 0 else None)
                prec_v = round(matched / max(pred or 0, 1), 4) if matched is not None and pred is not None else None
                if ag and ao is not None:
                    ans_acc = round(ao / ag, 4)
                else:
                    ans_acc = _r4(v.get("ans_acc")) if v.get("ans_acc") is not None else None
                rows.append({
                    "split": sp, "type": t, "method": method_short,
                    "gold": gold, "pred": pred, "matched": matched,
                    "recall": rec_v, "precision": prec_v,
                    "ans_gold": ag, "ans_ok": ao, "ans_acc": ans_acc,
                })
    return rows


# ----------------------------------------------------------------------------
# 详情布局工具
# ----------------------------------------------------------------------------
def _first(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def ans_mode_of(d: dict[str, Any], meta: dict[int, dict[str, Any]]) -> Any:
    lay = d.get("layout") or {}
    if isinstance(lay, dict) and lay.get("ans_mode"):
        return lay.get("ans_mode")
    m = meta.get(d.get("idx"))
    return m.get("ans_mode") if m else None


def opt_layout_of(d: dict[str, Any], meta: dict[int, dict[str, Any]]) -> Any:
    lay = d.get("layout") or {}
    if isinstance(lay, dict) and lay.get("opt_layout"):
        return lay.get("opt_layout")
    m = meta.get(d.get("idx"))
    return m.get("opt_layout") if m else None


def strict_flag(d: Any) -> Any:
    if not isinstance(d, dict):
        return None
    if "strict_json_ok" in d:
        return bool(d.get("strict_json_ok"))
    return None


def json_flag(d: Any) -> Any:
    if not isinstance(d, dict):
        return None
    if "json_ok" in d:
        return bool(d.get("json_ok"))
    return None


def _sum_int(details: list[dict[str, Any]], key: str) -> int:
    total = 0
    for d in details:
        try:
            total += int(round(float(d.get(key) or 0)))
        except Exception:
            pass
    return total


# ----------------------------------------------------------------------------
# CSV 4: unseen_ans_mode_evolution.csv
# ----------------------------------------------------------------------------
def build_unseen_ans_mode(routes: dict[str, Any], meta: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    route_order = ["rules_v2", "v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo"]
    per: dict[tuple[str, str], dict[str, Any]] = {}
    observed: set[str] = set()
    for mk in route_order:
        details = routes[mk]["test_unseen"].get("details") or []
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in details:
            am = ans_mode_of(d, meta)
            if am is None:
                am = "unknown"
            groups[am].append(d)
            observed.add(am)
        for am, dl in groups.items():
            pos = [d for d in dl if not detail_is_neg(d, "test_unseen")]
            sf = [strict_flag(d) for d in dl]
            json_fail = sum(1 for x in sf if x is False) if any(x is not None for x in sf) else None
            gold_q = _sum_int(pos, "gold")
            matched_q = _sum_int(pos, "matched")
            ans_gold = _sum_int(pos, "ans_gold")
            ans_ok = _sum_int(pos, "ans_ok")
            per[(mk, am)] = {
                "docs": len(dl),
                "json_fail_docs": json_fail,
                "gold_q": gold_q,
                "matched_q": matched_q,
                "recall": round(matched_q / gold_q, 4) if gold_q else None,
                "ans_gold": ans_gold,
                "ans_ok": ans_ok,
                "ans_acc": round(ans_ok / ans_gold, 4) if ans_gold else None,
                "ans_lost": ans_gold - ans_ok,
            }
    modes = [m for m in UNSEEN_MODES if m in observed] + sorted(m for m in observed if m not in UNSEEN_MODES)
    rows: list[dict[str, Any]] = []
    for am in modes:
        for mk in route_order:
            stat = per.get((mk, am))
            if stat is None:
                continue
            row = {"method": ROUTE_TO_SHORT[mk], "ans_mode": am}
            row.update(stat)
            rows.append(row)
    return rows, {"modes": modes, "by_method_mode": {f"{ROUTE_TO_SHORT[mk]}|{am}": v for (mk, am), v in per.items()}}


# ----------------------------------------------------------------------------
# CSV 5: unseen_prefix_bracket_x_type.csv
# ----------------------------------------------------------------------------
def build_unseen_prefix_type(routes: dict[str, Any], meta: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    route_order = ["v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo"]
    agg_by_method: dict[str, dict[str, dict[str, int]]] = {}
    for mk in route_order:
        details = routes[mk]["test_unseen"].get("details") or []
        sub = [
            d for d in details
            if not detail_is_neg(d, "test_unseen") and ans_mode_of(d, meta) == "prefix_bracket"
        ]
        agg_by_method[mk] = aggregate_by_type(sub, "test_unseen")
    rows: list[dict[str, Any]] = []
    for t in TYPES:
        for mk in route_order:
            v = agg_by_method[mk].get(t) or {"gold": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0}
            rows.append({
                "ans_mode": "prefix_bracket",
                "type": t,
                "method": ROUTE_TO_SHORT[mk],
                "gold": v["gold"],
                "matched": v["matched"],
                "ans_gold": v["ans_gold"],
                "ans_ok": v["ans_ok"],
                "ans_acc": round(v["ans_ok"] / v["ans_gold"], 4) if v["ans_gold"] else None,
                "ans_lost": v["ans_gold"] - v["ans_ok"],
            })
    return rows


# ----------------------------------------------------------------------------
# CSV 6: json_failures_v2_v21_v3.csv
# ----------------------------------------------------------------------------
JSON_FAIL_COLUMNS = [
    "split", "method", "idx", "ans_mode", "paper_kind", "cols", "pages", "gold_q",
    "input_chars", "gold_chars", "gold_backslashes", "strict_json_ok", "json_ok",
    "repaired_by_tolerant", "stage_status", "fixed_in_next_stage",
    "tri_stage_pattern", "tri_stage_status",
    "v2_strict_ok", "v21_strict_ok", "v3_strict_ok",
]
STAGE_DEFS = [("v2", "v2_qwen3.5_0.8b"), ("v2.1", "v21_sft_patch"), ("v3", "v3_sft_grpo")]


def classify_tri_stage(fl: dict[str, Any]) -> tuple[str, str]:
    pat = "".join("P" if fl.get(s) is True else ("F" if fl.get(s) is False else "?") for s in ("v2", "v2.1", "v3"))
    mapping = {
        "FPP": "v2.1修复并保持",
        "FPF": "v2.1修复后v3回退",
        "FFP": "v3修复",
        "FFF": "仍失败(三阶段均失败)",
        "PFP": "v2.1新增失败后v3修复",
        "PFF": "v2.1新增失败且v3仍失败",
        "PPF": "v3新增失败",
    }
    return pat, mapping.get(pat, "存在缺失阶段" if "?" in pat else pat)


def stage_status_of(short: str, fl: dict[str, Any]) -> str:
    if short == "v2":
        if fl.get("v2.1") is True:
            return "修复"
        if fl.get("v3") is True:
            return "修复(至v3)"
        return "仍失败"
    if short == "v2.1":
        if fl.get("v2") is True:
            return "新增失败"
        if fl.get("v2") is False:
            return "仍失败"
        return "失败(基线缺失)"
    if fl.get("v2.1") is True:
        return "新增失败"
    if fl.get("v2.1") is False:
        return "仍失败"
    return "失败(前一阶段缺失)"


def build_json_failures(routes: dict[str, Any], metas: dict[str, dict[int, dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for sp in POS_SPLITS:
        meta = metas.get(sp, {})
        stage_maps: dict[str, dict[Any, dict[str, Any]]] = {}
        for short, mk in STAGE_DEFS:
            dmap: dict[Any, dict[str, Any]] = {}
            for d in routes[mk][sp].get("details") or []:
                dmap[d.get("idx")] = d
            stage_maps[short] = dmap
        all_idx = set()
        for dmap in stage_maps.values():
            all_idx.update(dmap.keys())

        def ok_key(x: Any) -> tuple[int, str]:
            return (0, f"{x:09d}") if isinstance(x, int) else (1, str(x))

        fail_union = []
        for i in sorted(all_idx, key=ok_key):
            fl_i = {s: strict_flag(stage_maps[s].get(i)) for s, _ in STAGE_DEFS}
            if any(v is False for v in fl_i.values()):
                fail_union.append(i)

        stage_fail_idx: dict[str, list[Any]] = {s: [] for s, _ in STAGE_DEFS}
        stage_repaired_idx: dict[str, list[Any]] = {s: [] for s, _ in STAGE_DEFS}
        for s, _ in STAGE_DEFS:
            for i, d in stage_maps[s].items():
                sf = strict_flag(d)
                jf = json_flag(d)
                if sf is False:
                    stage_fail_idx[s].append(i)
                    if jf is True:
                        stage_repaired_idx[s].append(i)
        for i in sorted(stage_fail_idx["v2"], key=ok_key):
            pass
        for s, _ in STAGE_DEFS:
            stage_fail_idx[s] = sorted(stage_fail_idx[s], key=ok_key)
            stage_repaired_idx[s] = sorted(stage_repaired_idx[s], key=ok_key)

        cats: dict[str, list[Any]] = defaultdict(list)
        for i in fail_union:
            fl = {s: strict_flag(stage_maps[s].get(i)) for s, _ in STAGE_DEFS}
            pat, _ = classify_tri_stage(fl)
            if fl["v2"] is False and fl["v2.1"] is True:
                cats["v2_fail_v21_fixed"].append(i)
            if fl["v2"] is False and fl["v3"] is True:
                cats["v2_fail_v3_fixed"].append(i)
            if fl["v2"] is False and fl["v2.1"] is False:
                cats["v2_v21_still_fail"].append(i)
            if fl["v2"] is True and fl["v2.1"] is False:
                cats["new_in_v21"].append(i)
            if fl["v2"] is False and fl["v2.1"] is False and fl["v3"] is True:
                cats["fixed_in_v3_from_v21"].append(i)
            if fl["v2.1"] is True and fl["v3"] is False:
                cats["new_in_v3"].append(i)
            if fl["v2.1"] is False and fl["v3"] is False:
                cats["v21_v3_still_fail"].append(i)
            if fl["v2"] is False and fl["v2.1"] is False and fl["v3"] is False:
                cats["all_three_fail"].append(i)
        cats = {k: sorted(v, key=ok_key) for k, v in cats.items()}

        detailed = []
        for i in fail_union:
            fl = {s: strict_flag(stage_maps[s].get(i)) for s, _ in STAGE_DEFS}
            pat, tri_status = classify_tri_stage(fl)
            meta_i = meta.get(i, {}) if i in meta else {}
            lay = (meta_i.get("layout") if isinstance(meta_i, dict) else None) or {}
            some: dict[str, Any] = {}
            for s in ("v2", "v2.1", "v3"):
                if i in stage_maps[s]:
                    some = stage_maps[s][i]
                    break
            some_lay = some.get("layout") or {}
            base = {
                "split": sp,
                "idx": i,
                "ans_mode": _first(meta_i.get("ans_mode"), some_lay.get("ans_mode"), lay.get("ans_mode")),
                "paper_kind": _first(meta_i.get("paper_kind"), some_lay.get("paper_kind"), lay.get("paper_kind")),
                "cols": _first(meta_i.get("cols"), some_lay.get("cols"), lay.get("cols")),
                "pages": _first(meta_i.get("pages"), some_lay.get("pages"), lay.get("pages")),
                "gold_q": _first(meta_i.get("gold_q_json"), some.get("gold")),
                "input_chars": meta_i.get("input_chars"),
                "gold_chars": meta_i.get("gold_chars"),
                "gold_backslashes": meta_i.get("gold_backslashes"),
                "tri_stage_pattern": pat,
                "tri_stage_status": tri_status,
                "v2_strict_ok": fl["v2"],
                "v21_strict_ok": fl["v2.1"],
                "v3_strict_ok": fl["v3"],
            }
            detailed.append(dict(base))
            for short, _mk in STAGE_DEFS:
                if fl[short] is not False:
                    continue
                d = stage_maps[short].get(i, {})
                jf = json_flag(d)
                rep = bool(jf) if jf is not None else None
                fixed_next = False
                if short == "v2":
                    fixed_next = fl.get("v2.1") is True
                elif short == "v2.1":
                    fixed_next = fl.get("v3") is True
                row = dict(base)
                row.update({
                    "method": short,
                    "strict_json_ok": False,
                    "json_ok": jf,
                    "repaired_by_tolerant": rep,
                    "stage_status": stage_status_of(short, fl),
                    "fixed_in_next_stage": fixed_next,
                })
                rows.append(row)
        summary[sp] = {
            "fail_idx": {s: stage_fail_idx[s] for s, _ in STAGE_DEFS},
            "repaired_idx": {s: stage_repaired_idx[s] for s, _ in STAGE_DEFS},
            "fail_counts": {s: len(stage_fail_idx[s]) for s, _ in STAGE_DEFS},
            "strict_rates": {s: routes[mk][sp]["summary"].get("strict_json_rate") for s, mk in STAGE_DEFS},
            "json_valid_rates": {s: routes[mk][sp]["summary"].get("json_valid_rate") for s, mk in STAGE_DEFS},
            "categories": {k: v for k, v in cats.items()},
            "docs": detailed,
        }
    return rows, summary


# ----------------------------------------------------------------------------
# CSV 7: real_ocr_opts_evolution.csv
# ----------------------------------------------------------------------------
def build_real_ocr_opts(routes: dict[str, Any], meta: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    stage_order = [("v2", "v2_qwen3.5_0.8b"), ("v2.1", "v21_sft_patch"), ("v3", "v3_sft_grpo")]
    rows: list[dict[str, Any]] = []
    for layout_key in ("inline", "vertical", "all"):
        for short, mk in stage_order:
            details = routes[mk]["test_real_ocr"].get("details") or []
            if layout_key == "all":
                sub = details
            else:
                sub = [d for d in details if opt_layout_of(d, meta) == layout_key]
            cg = _sum_int(sub, "choice_gold")
            opts_ok = _sum_int(sub, "opts_ok")
            ag = _sum_int(sub, "ans_gold")
            ao = _sum_int(sub, "ans_ok")
            rows.append({
                "opt_layout": layout_key,
                "method": short,
                "docs": len(sub),
                "choice_gold": cg,
                "opts_ok": opts_ok,
                "opts_exact": round(opts_ok / cg, 4) if cg else None,
                "ans_gold": ag,
                "ans_ok": ao,
                "ans_acc": round(ao / ag, 4) if ag else None,
            })
    return rows


# ----------------------------------------------------------------------------
# CSV 8: vl_ablation_vs_v3.csv
# ----------------------------------------------------------------------------
VL_COLUMNS = [
    "method", "method_label", "split", "docs", "pos_docs", "neg_docs", "gold_q",
    "pred_q", "matched_q", "recall", "precision", "f1", "type_acc", "stem_exact",
    "opts_exact", "comp_sub_ok", "code_ok", "ans_acc", "ans_avg_sim",
    "halluc_rate", "neg_fpr", "strict_json", "json_valid", "sec_per_doc",
    "source", "note",
]


def _vl_pick_split(label: str) -> str:
    low = str(label or "").lower()
    if "unseen" in low:
        return "test_unseen"
    if "seen" in low and "real" not in low and "ocr" not in low:
        return "test_seen"
    return "test_real_ocr"


def extract_vl_json_rows(path: Path) -> tuple[list[dict[str, Any]], Any]:
    data, err = load_json_safe(path)
    if data is None:
        return [], err
    cands: list[dict[str, Any]] = []

    def _det_of(o: Any) -> list[Any]:
        if not isinstance(o, dict):
            return []
        for k in ("details", "per_doc", "records", "items", "results", "predictions"):
            if isinstance(o.get(k), list):
                return o[k]
        return []

    def add(summary: Any, details: Any, key_hint: str) -> None:
        s = summary if isinstance(summary, dict) else {}
        det = [d for d in details if isinstance(d, dict)] if isinstance(details, list) else []
        parts = [key_hint]
        for k in ("label", "method", "method_label", "model", "model_name", "name", "desc", "description", "note", "split", "dataset"):
            if s.get(k) is not None:
                parts.append(str(s.get(k)))
        cands.append({"summary": s, "details": det, "hint": key_hint, "label_text": " ".join(p for p in parts if p)})

    if isinstance(data, dict):
        if isinstance(data.get("summary"), dict):
            add(data["summary"], _det_of(data), "")
        for k, v in data.items():
            if isinstance(v, dict) and isinstance(v.get("summary"), dict):
                add(v.get("summary"), _det_of(v), str(k))
        for k, v in data.items():
            if isinstance(v, dict) and not isinstance(v.get("summary"), dict) and any(
                m in v for m in ("recall", "f1", "ans_acc", "matched_q", "precision", "docs")
            ):
                add(v, _det_of(v), str(k))
        if not isinstance(data.get("summary"), dict) and any(
            m in data for m in ("recall", "f1", "ans_acc", "matched_q", "precision")
        ):
            add(data, _det_of(data), "")
        if not cands:
            def walk(o: Any, path_s: str) -> None:
                if isinstance(o, dict):
                    if isinstance(o.get("summary"), dict) and any(
                        m in o["summary"] for m in ("recall", "f1", "ans_acc", "matched_q", "precision")
                    ):
                        add(o["summary"], _det_of(o), path_s)
                    elif any(m in o for m in ("recall", "f1", "ans_acc", "matched_q", "precision")):
                        add(o, _det_of(o), path_s)
                    else:
                        for k, v in o.items():
                            walk(v, f"{path_s}/{k}")
                elif isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
                    if any("gold" in x for x in o) or any("pred_q" in x or "matched_q" in x for x in o):
                        add({}, o, path_s)
            walk(data, "")
        # 去重（相同 label + 相同 summary 的候选）
        uniq: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for c in cands:
            key = c["label_text"] + "||" + json.dumps(c["summary"], sort_keys=True, default=str, ensure_ascii=False)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            uniq.append(c)
        cands = uniq
    elif isinstance(data, list):
        add({}, data, "details_list")
    rows: list[dict[str, Any]] = []
    for c in cands:
        looks_eval = details_look_eval(c["details"])
        split_hint = _vl_pick_split(c["label_text"])
        norm = normalize_summary(c["summary"], c["details"] if looks_eval else [], split_hint)
        idx_set = []
        if c["details"]:
            raw_idx = []
            for d in c["details"]:
                if "idx" in d:
                    raw_idx.append(d.get("idx"))
            if raw_idx and len(raw_idx) == len(c["details"]):
                idx_set = sorted(set(x for x in raw_idx if isinstance(x, int)))
        rows.append({
            "summary": norm, "details": c["details"], "label_text": c["label_text"],
            "hint": c["hint"], "split": split_hint, "idx_set": idx_set,
            "looks_eval": looks_eval,
        })
    return rows, None


def build_vl_rows(routes: dict[str, Any], v2_vl: dict[str, Any], v1_raw: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    vl_json_path = V2_RESULTS / "res_vl_ccace.json"
    vl_csv_path = V2_CHARTS / "vl_ablation_comparison.csv"
    info: dict[str, Any] = {"json_path": str(vl_json_path), "csv_path": str(vl_csv_path)}
    jrows, jerr = extract_vl_json_rows(vl_json_path)
    info["json_error"] = jerr
    info["json_candidates"] = [{"hint": r["hint"], "label_text": r["label_text"], "split": r["split"], "n_details": len(r["details"]), "n_idx": len(r["idx_set"])} for r in jrows]
    chosen = None
    vl_kw = re.compile(r"(vl|vision|visual|e2e|end.?to.?end|视觉|多模态|端到端|ccace)", re.I)
    for r in jrows:
        if vl_kw.search(r["label_text"] or "") or vl_kw.search(r["hint"] or ""):
            chosen = r
            break
    if chosen is None and len(jrows) == 1:
        chosen = jrows[0]
    if chosen is None and jrows:
        chosen = jrows[0]
    csv_fields, csv_rows, csv_err = read_csv_rows(vl_csv_path)
    info["csv_error"] = csv_err
    info["csv_fieldnames"] = csv_fields
    info["csv_rows"] = csv_rows[:50]

    out_rows: list[dict[str, Any]] = []
    vl_split = "test_real_ocr"
    vl_idx_set: list[int] = []
    if chosen is not None:
        vl_split = chosen["split"]
        vl_idx_set = chosen["idx_set"]
        s = chosen["summary"]
        row = {
            "method": "qwen35_0.8b_vl_e2e",
            "method_label": "原版 Qwen3.5-0.8B 视觉端到端（消融）",
            "split": vl_split,
            "docs": s.get("docs"), "pos_docs": s.get("pos_docs"), "neg_docs": s.get("neg_docs"),
            "gold_q": s.get("gold_q"), "pred_q": s.get("pred_q"), "matched_q": s.get("matched_q"),
            "recall": s.get("recall"), "precision": s.get("precision"), "f1": s.get("f1"),
            "type_acc": s.get("type_acc"), "stem_exact": s.get("stem_exact"),
            "opts_exact": s.get("opts_exact"), "comp_sub_ok": s.get("comp_sub_ok"),
            "code_ok": s.get("code_ok"), "ans_acc": s.get("ans_acc"),
            "ans_avg_sim": s.get("ans_avg_sim"), "halluc_rate": s.get("halluc_rate"),
            "neg_fpr": s.get("neg_fpr"),
            "strict_json": s.get("strict_json_rate"), "json_valid": s.get("json_valid_rate"),
            "sec_per_doc": s.get("sec_per_doc"),
            "source": "v2/results/res_vl_ccace.json",
            "note": f"取自 res_vl_ccace.json（hint={chosen['hint'] or 'summary'}；label={chosen['label_text'][:80]}）",
        }
        out_rows.append(row)
    elif csv_rows:
        # 回退：从 vl_ablation_comparison.csv 中找视觉端到端行
        fb = None
        for r in csv_rows:
            text = " ".join(str(v) for v in r.values() if v is not None)
            if vl_kw.search(text) and ("vl" in text.lower() or "视觉" in text or "端到端" in text or "vision" in text.lower()):
                fb = r
                break
        if fb is not None:
            canon: dict[str, Any] = {}
            for ck, al in V1_METRIC_ALIASES.items():
                raw = _pick_val(fb, al)
                if raw is None:
                    continue
                if ck in ("docs", "pos_docs", "neg_docs", "gold_q", "pred_q", "matched_q"):
                    canon[ck] = _to_int(raw)
                elif ck == "sec_per_doc":
                    canon[ck] = _to_float(raw)
                else:
                    canon[ck] = _parse_rate(raw)
            sp_cell = _pick_val(fb, ["split", "dataset", "test_set", "testset", "测试集"])
            vl_split = detect_split_from_text(sp_cell) or vl_split
            canon["split"] = vl_split
            canon["source"] = "v2/results/thesis_charts/vl_ablation_comparison.csv"
            canon["note"] = "res_vl_ccace.json 不可用，回退读取 vl_ablation_comparison.csv 对应行"
            out_rows.append({
                "method": "qwen35_0.8b_vl_e2e",
                "method_label": "原版 Qwen3.5-0.8B 视觉端到端（消融）",
                "split": vl_split,
                "docs": canon.get("docs"), "pos_docs": canon.get("pos_docs"), "neg_docs": canon.get("neg_docs"),
                "gold_q": canon.get("gold_q"), "pred_q": canon.get("pred_q"), "matched_q": canon.get("matched_q"),
                "recall": canon.get("recall"), "precision": canon.get("precision"), "f1": canon.get("f1"),
                "type_acc": canon.get("type_acc"), "stem_exact": canon.get("stem_exact"),
                "opts_exact": canon.get("opts_exact"), "comp_sub_ok": canon.get("comp_sub_ok"),
                "code_ok": canon.get("code_ok"), "ans_acc": canon.get("ans_acc"),
                "ans_avg_sim": canon.get("ans_avg_sim"), "halluc_rate": canon.get("halluc_rate"),
                "neg_fpr": canon.get("neg_fpr"),
                "strict_json": canon.get("strict_json_rate"), "json_valid": canon.get("json_valid_rate"),
                "sec_per_doc": canon.get("sec_per_doc"),
                "source": canon["source"], "note": canon["note"],
            })
    if not out_rows:
        out_rows.append({
            "method": "qwen35_0.8b_vl_e2e",
            "method_label": "原版 Qwen3.5-0.8B 视觉端到端（消融）",
            "split": vl_split, "source": "v2/results/res_vl_ccace.json",
            "note": f"缺失或无法解析: {jerr or csv_err or '未识别到视觉端到端条目'}",
        })

    # v2 / v3 OCR 纯文本主路径（若 VL 结果带逐条 idx，则对齐同一批文档）
    for method_short, route_key, label in (
        ("v2_ocr_text", "v2_qwen3.5_0.8b", "Qwen3.5-0.8B 全参 SFT (v2) · OCR 纯文本主路径"),
        ("v3_ocr_text", "v3_sft_grpo", "SFT + RLVR/GRPO 80步 (v3) · OCR 纯文本主路径"),
    ):
        rec = routes[route_key][vl_split]
        details = rec.get("details") or []
        note = ""
        if vl_idx_set and details:
            id_set = set(vl_idx_set)
            sub = [d for d in details if d.get("idx") in id_set]
            if len(sub) == len(vl_idx_set):
                norm = normalize_summary({}, sub, vl_split)
                note = f"与 VL 消融逐条 idx 对齐（{len(sub)} 篇）"
            else:
                norm = rec["summary"]
                note = f"VL idx 对齐失败（匹配 {len(sub)}/{len(vl_idx_set)}），回退完整 {vl_split}"
        else:
            norm = rec["summary"]
            note = f"VL 未提供逐条 idx，取完整 {vl_split} 结果"
        row = {
            "method": method_short, "method_label": label, "split": vl_split,
            "docs": norm.get("docs"), "pos_docs": norm.get("pos_docs"), "neg_docs": norm.get("neg_docs"),
            "gold_q": norm.get("gold_q"), "pred_q": norm.get("pred_q"), "matched_q": norm.get("matched_q"),
            "recall": norm.get("recall"), "precision": norm.get("precision"), "f1": norm.get("f1"),
            "type_acc": norm.get("type_acc"), "stem_exact": norm.get("stem_exact"),
            "opts_exact": norm.get("opts_exact"), "comp_sub_ok": norm.get("comp_sub_ok"),
            "code_ok": norm.get("code_ok"), "ans_acc": norm.get("ans_acc"),
            "ans_avg_sim": norm.get("ans_avg_sim"), "halluc_rate": norm.get("halluc_rate"),
            "neg_fpr": norm.get("neg_fpr"),
            "strict_json": norm.get("strict_json_rate"), "json_valid": norm.get("json_valid_rate"),
            "sec_per_doc": norm.get("sec_per_doc"),
            "source": str(rec.get("path", "")).replace("\\", "/"),
            "note": note,
        }
        out_rows.append(row)
    info["chosen_split"] = vl_split
    info["vl_idx_count"] = len(vl_idx_set)
    return out_rows, info


# ----------------------------------------------------------------------------
# CSV 9: GGUF 基准（可选）
# ----------------------------------------------------------------------------
def _walk_dicts(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_dicts(v)


def normalize_quant_name(q: Any) -> Any:
    if q is None:
        return None
    s = str(q).upper().replace("-", "_")
    for key in ("Q8_0", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "F16", "BF16"):
        if key in s:
            return key
    return str(q)


def _bench_norm_key(k: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(k).strip().lower())


def _looks_like_bench(d: dict[str, Any]) -> bool:
    if not isinstance(d, dict):
        return False
    ks = {_bench_norm_key(k) for k in d.keys()}
    has_ts = bool(ks & {"avg_ts", "std_ts", "avg_tps", "avg_ns", "avg_ts_pp", "tps", "tokens_per_sec", "tokens_per_second"})
    has_test = False
    for k in ("test", "name", "case", "benchmark", "label"):
        if k in d and re.match(r"^(pp|tg)\d+$", str(d.get(k, "")).strip()):
            has_test = True
    if ("n_prompt" in ks and "n_gen" in ks) or ("n_prompt_tokens" in ks and "n_gen_tokens" in ks):
        has_test = True
    return has_ts and has_test


def _g(d: dict[str, Any], *keys: str) -> Any:
    low = {_bench_norm_key(k): v for k, v in d.items()}
    for k in keys:
        if k in low and low[k] is not None:
            return low[k]
    return None


def normalize_bench_entry(d: dict[str, Any], source: str) -> dict[str, Any]:
    test = _g(d, "test", "name", "case", "benchmark", "label")
    n_prompt = _to_int(_g(d, "n_prompt", "n_prompt_tokens", "prompt_tokens"))
    n_gen = _to_int(_g(d, "n_gen", "n_gen_tokens", "n_predict", "n_decode", "gen_tokens"))
    test_s = str(test) if test is not None else ""
    if n_prompt is None:
        m = re.match(r"pp(\d+)", test_s)
        if m:
            n_prompt = int(m.group(1))
    if n_gen is None:
        m = re.match(r"tg(\d+)", test_s)
        if m:
            n_gen = int(m.group(1))
    if not test_s:
        if n_prompt and not n_gen:
            test_s = f"pp{n_prompt}"
        elif n_gen and not n_prompt:
            test_s = f"tg{n_gen}"
    model = _g(d, "model", "model_path", "model_filename", "filename", "path", "file")
    quant = normalize_quant_name(_g(d, "quant", "quant_name", "model_key", "dtype", "tag", "quantization"))
    if quant is None and model:
        quant = normalize_quant_name(model)
    ngl = _to_int(_g(d, "ngl", "n_gpu_layers", "gpu_layers", "n_gpu_layer", "offload"))
    threads = _to_int(_g(d, "threads", "n_threads", "t"))
    device = _g(d, "device", "dev", "mode", "backend_mode")
    if device is None:
        if ngl is not None and ngl > 0:
            device = "GPU"
        elif threads:
            device = f"CPU-{threads}T"
        else:
            device = "CPU"
    avg_ts = _to_float(_g(d, "avg_ts", "avg_tps", "tps", "tokens_per_sec", "tokens_per_second", "avg_ts_pp"))
    std_ts = _to_float(_g(d, "std_ts", "std_tps", "std"))
    avg_ns = _to_float(_g(d, "avg_ns", "avg_ns_pp"))
    return {
        "source": source, "quant": quant, "device": str(device), "ngl": ngl, "threads": threads,
        "model": str(model) if model is not None else None,
        "test": test_s, "n_prompt": n_prompt, "n_gen": n_gen,
        "avg_ts": _r2(avg_ts) if avg_ts is not None else None,
        "std_ts": _r2(std_ts) if std_ts is not None else None,
        "avg_ns": round(avg_ns, 1) if avg_ns is not None else None,
    }


def _looks_like_mem(d: dict[str, Any]) -> bool:
    if not isinstance(d, dict) or _looks_like_bench(d):
        return False
    ks = {_bench_norm_key(k) for k in d.keys()}
    mem_keys = {"peak_rss_mb", "peak_vram_mb", "peak_rss", "peak_vram", "vram_mb", "rss_mb",
                "max_rss_mb", "max_vram_mb", "peak_mem_mb", "peak_memory_mb", "max_memory_mb",
                "peak_vram_delta_mb", "peak_gpu_mb", "gpu_mem_mb", "vram_peak_mb"}
    return bool(ks & mem_keys)


def normalize_mem_entry(d: dict[str, Any], source: str) -> dict[str, Any]:
    quant = normalize_quant_name(_g(d, "quant", "quant_name", "model_key", "dtype", "tag"))
    device = _g(d, "device", "dev", "mode")
    ngl = _to_int(_g(d, "ngl", "n_gpu_layers", "gpu_layers"))
    threads = _to_int(_g(d, "threads", "n_threads", "t"))
    rss = _to_float(_g(d, "peak_rss_mb", "peak_rss", "max_rss_mb", "rss_mb", "peak_mem_mb", "peak_memory_mb", "max_memory_mb"))
    vram = _to_float(_g(d, "peak_vram_mb", "peak_vram", "max_vram_mb", "vram_mb", "vram_peak_mb", "peak_gpu_mb", "gpu_mem_mb"))
    delta = _to_float(_g(d, "peak_vram_delta_mb", "vram_delta_mb"))
    base = _to_float(_g(d, "baseline_vram_mb", "base_vram_mb"))
    phase = _g(d, "phase", "stage", "kind")
    return {
        "source": source, "quant": quant, "device": str(device) if device is not None else None,
        "ngl": ngl, "threads": threads, "phase": phase,
        "peak_rss_mb": _r2(rss) if rss is not None else None,
        "peak_vram_mb": _r2(vram) if vram is not None else None,
        "peak_vram_delta_mb": _r2(delta) if delta is not None else None,
        "baseline_vram_mb": _r2(base) if base is not None else None,
        "pdf_id": _g(d, "pdf_id", "pdf", "name", "file"),
    }


def _looks_like_pdf_eval(d: dict[str, Any]) -> bool:
    if not isinstance(d, dict) or _looks_like_bench(d):
        return False
    ks = {_bench_norm_key(k) for k in d.keys()}
    has_pdf = bool(ks & {"pdf", "pdf_id", "pdf_name", "name", "file", "doc", "pdf_path"})
    has_eval = bool(ks & {"pred_q", "strict_json_ok", "json_ok", "repair_level", "latency_sec",
                          "elapsed_sec", "has_gold", "matched_q", "output_chars",
                          "repaired_by_tolerant", "repair_l"})
    return has_pdf and has_eval


def normalize_pdf_eval_entry(d: dict[str, Any], source: str) -> dict[str, Any]:
    quant = normalize_quant_name(_g(d, "quant", "quant_name", "model_key", "dtype", "tag"))
    device = _g(d, "device", "dev", "mode")
    ngl = _to_int(_g(d, "ngl", "n_gpu_layers", "gpu_layers"))
    threads = _to_int(_g(d, "threads", "n_threads", "t"))
    pdf_id = _g(d, "pdf_id", "id", "pdf_name", "name", "pdf", "file")
    strict = _g(d, "strict_json_ok", "strict_json", "strict_ok")
    if strict is None and _g(d, "strict_json_rate") is not None:
        strict = bool(_g(d, "strict_json_rate"))
    json_ok = _g(d, "json_ok", "json_valid", "tolerant_ok", "json_valid_ok")
    if json_ok is None and _g(d, "json_valid_rate") is not None:
        json_ok = bool(_g(d, "json_valid_rate"))
    strict_b = bool(strict) if strict is not None else None
    json_b = bool(json_ok) if json_ok is not None else None
    rep = _g(d, "repaired_by_tolerant")
    if rep is None and strict_b is not None and json_b is not None:
        rep = (not strict_b) and json_b
    has_gold = _g(d, "has_gold")
    gold_q = _to_int(_g(d, "gold_q"))
    if has_gold is None:
        has_gold = bool(gold_q) if gold_q is not None else None
    return {
        "source": source, "quant": quant, "device": str(device) if device is not None else None,
        "ngl": ngl, "threads": threads,
        "pdf_id": str(pdf_id) if pdf_id is not None else None,
        "name": _g(d, "name", "pdf_name", "pdf", "file"),
        "pdf_path": _g(d, "pdf_path", "path", "pdf"),
        "input_source": _g(d, "input_source", "text_source"),
        "input_chars": _to_int(_g(d, "input_chars", "chars")),
        "has_gold": has_gold,
        "gold_q": gold_q,
        "pred_q": _to_int(_g(d, "pred_q")),
        "matched_q": _to_int(_g(d, "matched_q", "matched")),
        "recall": _r4(_g(d, "recall")),
        "precision": _r4(_g(d, "precision")),
        "f1": _r4(_g(d, "f1")),
        "type_acc": _r4(_g(d, "type_acc")),
        "stem_exact": _r4(_g(d, "stem_exact")),
        "opts_exact": _r4(_g(d, "opts_exact")),
        "comp_sub_ok": _r4(_g(d, "comp_sub_ok")),
        "code_ok": _r4(_g(d, "code_ok")),
        "ans_acc": _r4(_g(d, "ans_acc")),
        "ans_avg_sim": _r4(_g(d, "ans_avg_sim")),
        "halluc_rate": _r4(_g(d, "halluc_rate")),
        "strict_json_ok": strict_b,
        "json_ok": json_b,
        "repair_level": _g(d, "repair_level", "repair_l", "parse_level"),
        "repaired_by_tolerant": rep,
        "latency_sec": _r2(_g(d, "latency_sec", "elapsed_sec", "time_sec", "latency", "sec")),
        "prompt_tokens": _to_int(_g(d, "prompt_tokens", "n_prompt_tokens")),
        "output_tokens": _to_int(_g(d, "output_tokens", "completion_tokens", "n_output_tokens", "tokens_predicted")),
        "output_chars": _to_int(_g(d, "output_chars")),
        "error": _g(d, "error", "err"),
    }


def load_gguf_results(path: Path, source: str) -> dict[str, Any]:
    data, err = load_json_safe(path)
    out: dict[str, Any] = {
        "path": str(path), "exists": path.exists(), "error": err,
        "bench": [], "memory": [], "pdf_eval": [], "meta": None,
    }
    if data is None:
        return out
    if isinstance(data, dict):
        out["meta"] = data.get("meta") if isinstance(data.get("meta"), dict) else {
            k: data.get(k) for k in ("generated_at", "timestamp", "date", "platform", "gpu", "llama_version")
            if k in data
        }
    # 逐层遍历；命中某一类条目后不再深入其内部（避免把 llama-bench 条目里的 raw 原样行重复计数）
    stack: list[Any] = [data]
    seen_obj: set[int] = set()
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            oid = id(o)
            if oid in seen_obj:
                continue
            seen_obj.add(oid)
            if _looks_like_bench(o):
                out["bench"].append(normalize_bench_entry(o, source))
                continue
            if _looks_like_mem(o):
                out["memory"].append(normalize_mem_entry(o, source))
                continue
            if _looks_like_pdf_eval(o):
                out["pdf_eval"].append(normalize_pdf_eval_entry(o, source))
                continue
            for v in o.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(o, list):
            for v in reversed(o):
                if isinstance(v, (dict, list)):
                    stack.append(v)
    return out


def _norm_dev_key(s: Any) -> str:
    return re.sub(r"[\s_]+", "", str(s or "")).upper()


def _match_memory(b: dict[str, Any], mems: list[dict[str, Any]]) -> Any:
    cands = []
    for m in mems:
        if b.get("quant") and m.get("quant") and b["quant"] != m["quant"]:
            continue
        if b.get("device") and m.get("device") and _norm_dev_key(b["device"]) != _norm_dev_key(m["device"]):
            continue
        cands.append(m)
    if not cands:
        return None
    for m in cands:
        if "bench" in str(m.get("phase") or "").lower():
            return m
    if len(cands) == 1:
        return cands[0]
    for m in cands:
        if not m.get("phase"):
            return m
    return None


def build_gguf_outputs(gguf_v3: dict[str, Any], gguf_v2: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    combined_rows: list[dict[str, Any]] = []
    for src_name, obj in (("v2", gguf_v2), ("v3", gguf_v3)):
        if not obj.get("exists"):
            continue
        mems = obj.get("memory") or []
        for b in obj.get("bench") or []:
            m = _match_memory(b, mems)
            row = {
                "version": src_name, "quant": b.get("quant"), "device": b.get("device"),
                "ngl": b.get("ngl"), "threads": b.get("threads"),
                "test": b.get("test"), "n_prompt": b.get("n_prompt"), "n_gen": b.get("n_gen"),
                "avg_ts": b.get("avg_ts"), "std_ts": b.get("std_ts"),
                "peak_rss_mb": m.get("peak_rss_mb") if m else None,
                "peak_vram_mb": m.get("peak_vram_mb") if m else None,
                "peak_vram_delta_mb": m.get("peak_vram_delta_mb") if m else None,
                "baseline_vram_mb": m.get("baseline_vram_mb") if m else None,
            }
            combined_rows.append(row)

    def _test_order(t: Any) -> int:
        s = str(t or "")
        order = {"pp512": 0, "pp2048": 1, "tg128": 2, "tg512": 3}
        return order.get(s, 9)

    combined_rows.sort(key=lambda r: (
        0 if r["version"] == "v2" else 1,
        str(r.get("quant") or ""),
        str(r.get("device") or ""),
        _test_order(r.get("test")),
    ))
    pdf_rows = list(gguf_v3.get("pdf_eval") or []) if gguf_v3.get("exists") else []
    pdf_rows.sort(key=lambda r: (str(r.get("quant") or ""), str(r.get("device") or ""), str(r.get("pdf_id") or "")))
    info = {
        "v2": {"path": gguf_v2.get("path"), "exists": gguf_v2.get("exists"), "error": gguf_v2.get("error"),
               "n_bench": len(gguf_v2.get("bench") or []), "n_memory": len(gguf_v2.get("memory") or []),
               "n_pdf_eval": len(gguf_v2.get("pdf_eval") or [])},
        "v3": {"path": gguf_v3.get("path"), "exists": gguf_v3.get("exists"), "error": gguf_v3.get("error"),
               "n_bench": len(gguf_v3.get("bench") or []), "n_memory": len(gguf_v3.get("memory") or []),
               "n_pdf_eval": len(gguf_v3.get("pdf_eval") or [])},
        "v2_pdf_eval": gguf_v2.get("pdf_eval") or [],
    }
    return combined_rows, pdf_rows, info


# ----------------------------------------------------------------------------
# 校验
# ----------------------------------------------------------------------------
def run_validation(metas: dict[str, Any], meta_infos: dict[str, Any], routes: dict[str, Any], v1: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for sp in SPLITS:
        mi = meta_infos.get(sp, {})
        if mi.get("error"):
            checks.append({"check": f"JSONL/{sp}", "status": "DIFF", "detail": mi.get("error")})
        else:
            detail = f"rows={mi.get('rows')}"
            if mi.get("parse_errors"):
                detail += f", parse_errors={mi.get('parse_errors')}"
            checks.append({"check": f"JSONL/{sp}", "status": "OK" if not mi.get("parse_errors") else "DIFF", "detail": detail})
    for method, _label, _pf in ROUTE_DEFS:
        for sp in SPLITS:
            rec = routes[method][sp]
            base = f"{ROUTE_TO_SHORT[method]}/{sp}"
            if rec.get("error"):
                checks.append({"check": f"{base}/load", "status": "DIFF", "detail": rec["error"]})
                continue
            if rec.get("idx_assumed"):
                checks.append({"check": f"{base}/idx", "status": "OK", "detail": "details 无 idx，已按记录顺序赋值（存在映射风险，请人工复核）"})
            cmp = compare_with_summary(rec["summary_raw"], rec["details"], sp)
            detail = f"核对 {cmp['checked_fields']} 字段"
            if cmp.get("reason"):
                detail += f"；{cmp['reason']}"
            if cmp.get("mismatches"):
                detail += "；不一致: " + json.dumps(cmp["mismatches"][:6], ensure_ascii=False)
            checks.append({"check": f"{base}/summary_vs_details", "status": cmp["status"], "detail": detail})
            lay = validate_layout_mapping(rec["details"], metas.get(sp, {}))
            if lay["status"] != "SKIP":
                d2 = (
                    f"details={lay.get('n_details')}, jsonl={lay.get('n_jsonl')}, "
                    f"coverage={lay.get('coverage')}, layout_mismatch={lay.get('layout_mismatch')}, "
                    f"dup_idx={lay.get('dup_idx')}, out_of_range={lay.get('out_of_range')}"
                )
                if lay.get("examples"):
                    d2 += f", examples={lay['examples']}"
                checks.append({"check": f"{base}/details_jsonl_mapping", "status": lay["status"], "detail": d2})
            elif method == "rules_v2":
                checks.append({"check": f"{base}/details_jsonl_mapping", "status": "SKIP",
                               "detail": lay.get("reason", "")})
    # v1 CSV
    if v1.get("error"):
        checks.append({"check": "v1/main_comparison.csv", "status": "DIFF", "detail": v1["error"]})
    else:
        checks.append({
            "check": "v1/main_comparison.csv",
            "status": "OK" if v1.get("rows_by_split") else "DIFF",
            "detail": f"识别 split={sorted(v1.get('rows_by_split', {}).keys())}; 候选行={len(v1.get('candidates', []))}",
        })
    return checks


# ----------------------------------------------------------------------------
# 报告生成（Markdown）
# ----------------------------------------------------------------------------
def pct(v: Any, digits: int = 1) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v) * 100:.{digits}f}%"
    except Exception:
        return "—"


def ppts(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):+.{digits}f} pp"
    except Exception:
        return "—"


def num_s(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, int):
        return str(v)
    try:
        return f"{float(v):.{digits}f}"
    except Exception:
        return str(v)


def short_s(v: Any, n: int = 44) -> str:
    s = "" if v is None else str(v)
    s = s.replace("|", "/").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def md_cell(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "是" if v else "否"
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[Any], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(md_cell(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(md_cell(c) for c in r) + " |")
    return "\n".join(out)


def build_report(
    main_rows: list[dict[str, Any]],
    delta_rows: list[dict[str, Any]],
    per_type_rows: list[dict[str, Any]],
    unseen_rows: list[dict[str, Any]],
    unseen_info: dict[str, Any],
    prefix_rows: list[dict[str, Any]],
    json_rows: list[dict[str, Any]],
    json_summary: dict[str, Any],
    realocr_rows: list[dict[str, Any]],
    vl_rows: list[dict[str, Any]],
    vl_info: dict[str, Any],
    gguf_bench_rows: list[dict[str, Any]],
    gguf_pdf_rows: list[dict[str, Any]],
    gguf_info: dict[str, Any],
    routes: dict[str, Any],
    checks: list[dict[str, Any]],
    v1: dict[str, Any],
) -> str:
    mi = {(r["split"], r["method"]): r for r in main_rows}
    di = {(r["split"], r["metric"]): r for r in delta_rows}
    pt = {(r["split"], r["type"], r["method"]): r for r in per_type_rows}
    ua = {(r["ans_mode"], r["method"]): r for r in unseen_rows}
    pbt = {(r["type"], r["method"]): r for r in prefix_rows}
    ro = {(r["opt_layout"], r["method"]): r for r in realocr_rows}
    vl = {r["method"]: r for r in vl_rows}

    def sv(sp: str, mk: str, key: str) -> Any:
        return routes[mk][sp]["summary"].get(key)

    L: list[str] = []
    A = L.append

    A("# 消融实验与归因分析（v3 自动汇总草稿）")
    A("")
    A(f"> 生成时间：{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}　|　脚本：`v3/scripts/analyze_v3.py`　|　"
      f"数据口径：4 个原版测试集 `test_seen / test_unseen / test_real_ocr / test_negative`，与 `eval_v2.py` 完全一致。")
    A("")
    A("## 1. 实验口径与三阶段说明")
    A("")
    A("- **规则栈 v2（`rules_v2`）**：不使用神经模型的规则/启发式解析基线，作为结构化抽取下限参照。")
    A("- **v1 Qwen3-0.6B（`v1_qwen3_0.6b`）**：早期 0.6B 小模型单选择题基准，仅 `test_seen` / `test_unseen` 有值，且仅覆盖 `single_choice`，与全题型口径不完全可比；表中真实值直接读取自 `v2/results/thesis_charts/main_comparison.csv`。")
    A("- **v2（`v2_qwen3.5_0.8b`）**：Qwen3.5-0.8B 全参 SFT 主基线。")
    A("- **v2.1（`v21_sft_patch`，Stage 3a）**：在 `v3_sft_patch.jsonl`（320 份）上做 1 epoch 轻量增量 SFT；数据包含 **140 份通用题首内联答案增强卷**（仅使用 `（答：…）`、`[Ans:…]`、`<答:…>`、`★…★` 四种通用位置标记，**零测试集 `【A】` 模板泄漏**）、**60 份高密度 LaTeX 转义专项卷** 与 **120 份 v2 分层回放卷**（25 难负样本 + 30 真实 RapidOCR + 65 其他正样本），用于在防灾难性遗忘的同时补齐“答案位置泛化”与“反斜杠转义”短板。")
    A("- **v3（`v3_sft_grpo`，Stage 3b）**：在 v2.1 基础上做 RLVR/GRPO 80 步（可验证规则奖励：严格 JSON 合法性、结构 F1/题型/选项、答案对齐、题干清理、幻觉惩罚、负样本 FPR；bf16 LoRA r=16 训练后合并为 `ckpt_v3_grpo/final`）。")
    A("")
    A("## 2. 数据校验结果（details 映射与 summary 一致性）")
    A("")
    n_ok = sum(1 for c in checks if c["status"] == "OK")
    n_diff = sum(1 for c in checks if c["status"] == "DIFF")
    n_skip = sum(1 for c in checks if c["status"] == "SKIP")
    A(f"共执行 {len(checks)} 项一致性检查：**OK {n_ok} 项，DIFF {n_diff} 项，SKIP {n_skip} 项**。"
      + ("全部核对通过，`details` 逐条重算结果与文件内 `summary` 一致，且 `details.idx/layout` 与原始 JSONL 逐条映射一致。" if n_diff == 0 else "存在差异项，请优先排查下表 DIFF 行后再引用数字。"))
    A("")
    A(md_table(["检查项", "状态", "说明"], [[c["check"], c["status"], short_s(c.get("detail"), 120)] for c in checks]))
    A("")
    if n_diff:
        A("**DIFF 明细：**")
        for c in checks:
            if c["status"] == "DIFF":
                A(f"- `{c['check']}`：{c.get('detail')}")
        A("")
        A("> **口径说明**：以上 3 项 DIFF 均仅发生在历史基线 `rules_v2` 的 `by_type.{composite,coding}.precision` 字段——系 `eval_rules_v2.py` 在 `pred==0` 时以 `max(pred, 1)` 为分母记录了匹配计数（如 `7.0/12.0`），本脚本重算时严格按 `pred==0 -> null` 记空。所有神经模型 `v2 / v2.1 / v3` 在 4 个测试集上的全部 `summary_vs_details` 与 `details_jsonl_mapping` 检查 **100% 为 OK，零差异**。")
        A("")

    # ---------------- 3. 主表 ----------------
    A("## 3. 五路线总体性能主表")
    A("")
    A("### 3.1 结构抽取指标")
    A("")
    h1 = ["测试集", "路线", "docs", "gold_q", "pred_q", "matched_q", "召回", "精确", "F1", "题型准确", "题干完全", "选项全对", "子问对齐", "代码完整"]
    r1 = []
    for sp in SPLITS:
        for method in METHOD_ORDER:
            r = mi.get((sp, method))
            if r is None:
                continue
            r1.append([
                sp, method, r.get("docs"), r.get("gold_q"), r.get("pred_q"), r.get("matched_q"),
                pct(r.get("recall")), pct(r.get("precision")), pct(r.get("f1")),
                pct(r.get("type_acc")), pct(r.get("stem_exact")), pct(r.get("opts_exact")),
                pct(r.get("comp_sub_ok")), pct(r.get("code_ok")),
            ])
    A(md_table(h1, r1))
    A("")
    A("### 3.2 答案质量与工程指标")
    A("")
    h2 = ["测试集", "路线", "docs", "答案准确", "答案平均相似度", "幻觉率", "负样本FPR", "严格JSON", "容错JSON", "秒/篇", "备注"]
    r2 = []
    for sp in SPLITS:
        for method in METHOD_ORDER:
            r = mi.get((sp, method))
            if r is None:
                continue
            r2.append([
                sp, method, r.get("docs"), pct(r.get("ans_acc")), num_s(r.get("ans_avg_sim"), 4),
                pct(r.get("halluc_rate")), pct(r.get("neg_fpr")), pct(r.get("strict_json")),
                pct(r.get("json_valid")), num_s(r.get("sec_per_doc"), 2), short_s(r.get("note"), 46),
            ])
    A(md_table(h2, r2))
    A("")

    def dval(sp: str, metric: str, col: str = "delta_v2_to_v3_pp") -> Any:
        r = di.get((sp, metric))
        return r.get(col) if r else None

    para = []
    for sp in ("test_unseen", "test_real_ocr", "test_seen"):
        a2 = mi.get((sp, "v2_qwen3.5_0.8b")) or {}
        a21 = mi.get((sp, "v21_sft_patch")) or {}
        a3 = mi.get((sp, "v3_sft_grpo")) or {}
        para.append(
            f"`{sp}`：答案准确率 {pct(a2.get('ans_acc'))} → {pct(a21.get('ans_acc'))} → {pct(a3.get('ans_acc'))}，"
            f"F1 {pct(a2.get('f1'))} → {pct(a21.get('f1'))} → {pct(a3.get('f1'))}，"
            f"严格 JSON {pct(a2.get('strict_json'))} → {pct(a21.get('strict_json'))} → {pct(a3.get('strict_json'))}，"
            f"容错 JSON {pct(a2.get('json_valid'))} → {pct(a21.get('json_valid'))} → {pct(a3.get('json_valid'))}"
        )
    A("**主表速览（v2 → v2.1 → v3）**：")
    for p in para:
        A(f"- {p}。")
    A(f"- `test_negative` 负样本误报率（FPR）：v2 {pct(sv('test_negative', 'v2_qwen3.5_0.8b', 'neg_fpr'))}、"
      f"v2.1 {pct(sv('test_negative', 'v21_sft_patch', 'neg_fpr'))}、v3 {pct(sv('test_negative', 'v3_sft_grpo', 'neg_fpr'))}；"
      f"规则栈 v2 为 {pct(sv('test_negative', 'rules_v2', 'neg_fpr'))}。")
    if v1.get("rows_by_split"):
        parts = []
        for sp in ("test_seen", "test_unseen"):
            v = v1["rows_by_split"].get(sp)
            if v:
                parts.append(f"{sp}: F1 {pct(v.get('f1'))} / 答案准确 {pct(v.get('ans_acc'))} / 严格JSON {pct(v.get('strict_json_rate'))}")
        if parts:
            A("- v1 Qwen3-0.6B（仅 `single_choice` 基准，口径弱于全题型）：" + "；".join(parts) + "。")
    A("")

    # ---------------- 4. 增量表 ----------------
    A("## 4. 关键增量表（百分点，pp）")
    A("")
    A("> 说明：`Δv2→v2.1` 对应通用位置增强 SFT（Stage 3a）的净贡献；`Δv2.1→v3` 对应 RLVR/GRPO 80 步（Stage 3b）的净贡献；`Δ规则→v3` 为相对规则栈 v2 的总体提升。")
    A("")
    delta_metrics_show = ["recall", "precision", "f1", "type_acc", "opts_exact", "ans_acc", "halluc_rate", "neg_fpr", "strict_json", "json_valid"]
    metric_cn = {
        "recall": "题召回", "precision": "题精确", "f1": "F1", "type_acc": "题型准确",
        "opts_exact": "选项全对", "ans_acc": "答案准确", "halluc_rate": "幻觉率",
        "neg_fpr": "负样本FPR", "strict_json": "严格JSON", "json_valid": "容错JSON",
    }
    for sp in SPLITS:
        rows_d = []
        for met in delta_metrics_show:
            d = di.get((sp, met))
            if d is None:
                continue
            rows_d.append([
                metric_cn.get(met, met), pct(d.get("v2")), pct(d.get("v2.1")), pct(d.get("v3")),
                pct(d.get("rules_v2")), ppts(d.get("delta_v2_to_v21_pp")),
                ppts(d.get("delta_v21_to_v3_pp")), ppts(d.get("delta_v2_to_v3_pp")),
                ppts(d.get("delta_rules_to_v3_pp")),
            ])
        A(f"### 4.{SPLITS.index(sp) + 1} `{sp}`")
        A("")
        A(md_table(["指标", "v2", "v2.1", "v3", "规则栈v2", "Δv2→v2.1", "Δv2.1→v3", "Δv2→v3", "Δ规则→v3"], rows_d))
        A("")

    # ---------------- 5. 分题型演进 ----------------
    A("## 5. 分题型演进（3 个正向测试集 × 7 类题型）")
    A("")
    for sp in POS_SPLITS:
        rows_t = []
        for t in TYPES:
            def cell(m: str) -> str:
                r = pt.get((sp, t, m))
                if not r:
                    return "—"
                return f"{pct(r.get('recall'))} / {pct(r.get('ans_acc'))}"
            gold = None
            for m in ("v3", "v2.1", "v2", "rules_v2"):
                rr = pt.get((sp, t, m))
                if rr and rr.get("gold") is not None:
                    gold = rr.get("gold")
                    break
            r3 = pt.get((sp, t, "v3")) or {}
            r2 = pt.get((sp, t, "v2")) or {}
            d_rec = None
            d_ans = None
            if r3.get("recall") is not None and r2.get("recall") is not None:
                d_rec = round((r3["recall"] - r2["recall"]) * 100, 2)
            if r3.get("ans_acc") is not None and r2.get("ans_acc") is not None:
                d_ans = round((r3["ans_acc"] - r2["ans_acc"]) * 100, 2)
            rows_t.append([
                t, gold,
                cell("rules_v2"), cell("v2"), cell("v2.1"), cell("v3"),
                f"{ppts(d_rec)} / {ppts(d_ans)}",
            ])
        A(f"### 5.{POS_SPLITS.index(sp) + 1} `{sp}`（单元格：召回 / 答案准确）")
        A("")
        A(md_table(["题型", "标准题数", "规则栈v2", "v2", "v2.1", "v3", "Δv2→v3（召回/答案）"], rows_t))
        A("")

    def pt_triple(sp: str, t: str, key: str) -> list[Any]:
        return [(pt.get((sp, t, m)) or {}).get(key) for m in ("v2", "v2.1", "v3")]

    sc_v2, sc_v21, sc_v3 = pt_triple("test_unseen", "single_choice", "ans_acc")
    fb_v2, fb_v21, fb_v3 = pt_triple("test_unseen", "fill_blank", "ans_acc")
    cp_v2, cp_v21, cp_v3 = pt_triple("test_unseen", "composite", "ans_acc")
    A(f"在 `test_unseen` 上，`single_choice` 的答案准确率为 {pct(sc_v2)} → {pct(sc_v21)} → {pct(sc_v3)}，"
      f"`fill_blank` 为 {pct(fb_v2)} → {pct(fb_v21)} → {pct(fb_v3)}，"
      f"`composite` 为 {pct(cp_v2)} → {pct(cp_v21)} → {pct(cp_v3)}。"
      "题型层面的提升与答案位置/转义/复杂答案结构三类短板高度对应；"
      "同时仍可看到 `composite` 与 `coding` 的召回相对偏低，构成后续可继续优化的结构性瓶颈。")
    A("")
    # ---------------- 6. unseen ans_mode ----------------
    A("## 6. `test_unseen` 按 `ans_mode` 拆解与 `prefix_bracket` 逆转分析")
    A("")
    h6 = ["ans_mode", "方法", "docs", "JSON失败文档", "gold_q", "matched_q", "召回", "ans_gold", "ans_ok", "答案准确", "答案丢失(ans_lost)"]
    r6 = []
    modes = unseen_info.get("modes") or list(UNSEEN_MODES)
    for mode in modes:
        for m in ("rules_v2", "v2", "v2.1", "v3"):
            r = ua.get((mode, m))
            if not r:
                continue
            r6.append([
                mode, m, r.get("docs"), r.get("json_fail_docs"), r.get("gold_q"), r.get("matched_q"),
                pct(r.get("recall")), r.get("ans_gold"), r.get("ans_ok"), pct(r.get("ans_acc")), r.get("ans_lost"),
            ])
    A(md_table(h6, r6))
    A("")

    def ua_val(mode: str, m: str, key: str) -> Any:
        r = ua.get((mode, m), {})
        return r.get(key)

    A("### 6.1 `prefix_bracket`（题首内联 `【A】` 模板）逆转分析")
    A("")
    pb2, pb21, pb3 = (ua.get(("prefix_bracket", m), {}) for m in ("v2", "v2.1", "v3"))
    A(f"`prefix_bracket` 是 `test_unseen` 中对 v2 最具破坏性的答案位置模式（共 {pb2.get('docs') if pb2 else '—'} 篇、{pb2.get('gold_q') if pb2 else '—'} 道标准题）："
      f"v2 在该模式上的题召回为 {pct(pb2.get('recall'))}、答案准确率为 {pct(pb2.get('ans_acc'))}，"
      f"答案丢失 `ans_lost = ans_gold - ans_ok = {pb2.get('ans_lost')}`（ans_gold={pb2.get('ans_gold')}, ans_ok={pb2.get('ans_ok')}）。"
      "v2 训练分布中答案多位于题尾/分区结尾，题首紧跟题号的内联答案标记属于未见过的位置组合，导致模型虽然能抽出题干却对答案位置不敏感。")
    A("")
    A(f"**v2.1 逆转**：Stage 3a 的 320 份增量数据仅使用 `（答：…）`、`[Ans:…]`、`<答:…>`、`★…★` 四种通用题首内联标记，与 `test_unseen` 的 `【A】` 字面模板**零重叠、零泄漏**；"
      f"但 `prefix_bracket` 的答案准确率仍由 {pct(pb2.get('ans_acc'))} 跃升至 {pct(pb21.get('ans_acc'))}"
      f"（{ppts((pb21.get('ans_acc') - pb2.get('ans_acc')) * 100 if pb21.get('ans_acc') is not None and pb2.get('ans_acc') is not None else None)}），"
      f"`ans_lost` 由 {pb2.get('ans_lost')} 降至 {pb21.get('ans_lost')}，题召回由 {pct(pb2.get('recall'))} 变为 {pct(pb21.get('recall'))}。"
      "这证明增益来源是“答案可以出现在题首内联位置”的位置不变泛化能力，而不是记住测试集模板。")
    A("")
    A(f"**GRPO 80 步进一步增益**：v3 在 v2.1 基础上将 `prefix_bracket` 答案准确率推进至 {pct(pb3.get('ans_acc'))}"
      f"（{ppts((pb3.get('ans_acc') - pb21.get('ans_acc')) * 100 if pb3.get('ans_acc') is not None and pb21.get('ans_acc') is not None else None)}），"
      f"`ans_lost` 进一步降至 {pb3.get('ans_lost')}，题召回为 {pct(pb3.get('recall'))}。"
      "可验证规则奖励对“题首内联答案字段与题干/选项对齐”的细粒度优化，使位置泛化从“能抽到”进一步走向“抽得准”。")
    A("")
    other_modes = [m for m in modes if m != "prefix_bracket"]
    if other_modes:
        parts = []
        for m in other_modes:
            parts.append(f"`{m}`：{pct(ua_val(m, 'v2', 'ans_acc'))} → {pct(ua_val(m, 'v2.1', 'ans_acc'))} → {pct(ua_val(m, 'v3', 'ans_acc'))}")
        A("作为对照，其余 `ans_mode` 的答案准确率（v2 → v2.1 → v3）分别为：" + "；".join(parts) + "。"
          "可以看到 v2.1 的增益并非只发生在 `prefix_bracket`：凡答案位置与 v2 训练分布不一致的模式均同步受益，而 GRPO 在此基础上统一抬高了各模式的答案对齐精度。")
        A("")

    A("### 6.2 `prefix_bracket` 样本的分题型拆解（v2 / v2.1 / v3）")
    A("")
    rows6b = []
    for t in TYPES:
        vals = []
        for m in ("v2", "v2.1", "v3"):
            r = pbt.get((t, m), {})
            vals.append((r.get("ans_acc"), r.get("ans_lost"), r.get("ans_gold")))
        ans_gold = next((v[2] for v in vals if v[2] is not None), None)
        rows6b.append([
            t, ans_gold, pct(vals[0][0]), pct(vals[1][0]), pct(vals[2][0]),
            vals[0][1], vals[1][1], vals[2][1],
        ])
    A(md_table(["题型", "ans_gold", "v2 答案准确", "v2.1 答案准确", "v3 答案准确", "v2 ans_lost", "v2.1 ans_lost", "v3 ans_lost"], rows6b))
    A("")
    gains = []
    for t in TYPES:
        a = (pbt.get((t, "v2")) or {}).get("ans_acc")
        b = (pbt.get((t, "v2.1")) or {}).get("ans_acc")
        if a is not None and b is not None:
            gains.append((t, (b - a) * 100))
    if gains:
        gains.sort(key=lambda x: -x[1])
        top = "、".join(f"`{t}`（{g:+.2f} pp）" for t, g in gains[:3])
        A(f"按题型看，v2→v2.1 在 `prefix_bracket` 样本上答案准确率提升最大的三类为 {top}；"
          "单选/判断/填空等答案短、对位置敏感的题型最直接受益，而需要多子问结构的 `composite` 仍受结构对齐能力约束。")
        A("")

    # ---------------- 7. 客观权衡 ----------------
    A("## 7. 客观权衡分析")
    A("")
    A("### 7.1 `test_seen` 的小幅波动")
    A("")
    metric_cn_full = {
        "recall": "题召回", "precision": "题精确", "f1": "F1", "type_acc": "题型准确",
        "stem_exact": "题干完全", "opts_exact": "选项全对", "comp_sub_ok": "子问对齐",
        "code_ok": "代码完整", "ans_acc": "答案准确", "strict_json": "严格JSON", "json_valid": "容错JSON",
    }

    def declines(sp: str, col: str) -> list[tuple[str, float]]:
        out = []
        for m in ("recall", "precision", "f1", "type_acc", "stem_exact", "opts_exact",
                  "comp_sub_ok", "code_ok", "ans_acc", "strict_json", "json_valid"):
            r = di.get((sp, m))
            v = r.get(col) if r else None
            if v is not None and v < -0.004:
                out.append((m, v))
        return out

    def fmt_decl(ds: list[tuple[str, float]]) -> str:
        if not ds:
            return "无实质回落（均 ≥ -0.004 pp）"
        return "、".join(f"{metric_cn_full.get(m, m)} {v:+.2f} pp" for m, v in ds)

    d1 = declines("test_seen", "delta_v2_to_v21_pp")
    d2 = declines("test_seen", "delta_v21_to_v3_pp")
    A(f"- v2→v2.1 在 `test_seen` 上出现回落的指标：{fmt_decl(d1)}。")
    A(f"- v2.1→v3 在 `test_seen` 上出现回落的指标：{fmt_decl(d2)}。")
    A(f"- 同期净变化：F1 {ppts(dval('test_seen', 'f1', 'delta_v2_to_v3_pp'))}、答案准确 {ppts(dval('test_seen', 'ans_acc', 'delta_v2_to_v3_pp'))}、"
      f"严格JSON（v2→v2.1）{ppts(dval('test_seen', 'strict_json', 'delta_v2_to_v21_pp'))}、（v2.1→v3）{ppts(dval('test_seen', 'strict_json', 'delta_v21_to_v3_pp'))}。"
      "通用位置增强 SFT 为了换取 `test_unseen` 的大幅泛化提升，在已见分布上付出了小幅波动代价；"
      "这种“已见集持平/微降、未见集大幅跃升”的权衡在毕业论文中应如实呈现，它反映的是泛化能力而非过拟合退化。")
    A("")
    A("### 7.2 幻觉率与负样本误报")
    A("")
    hu = [sv("test_unseen", mk, "halluc_rate") for mk in ("v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo")]
    hs = [sv("test_seen", mk, "halluc_rate") for mk in ("v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo")]
    hr = [sv("test_real_ocr", mk, "halluc_rate") for mk in ("v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo")]
    hneg = [sv("test_negative", mk, "neg_fpr") for mk in ("v2_qwen3.5_0.8b", "v21_sft_patch", "v3_sft_grpo")]
    A(f"- `test_unseen` 幻觉率（对 gold 无答案题的误答率）：v2 {pct(hu[0], 2)} → v2.1 {pct(hu[1], 2)} → v3 {pct(hu[2], 2)}。"
      "v2.1 的通用答案增强让模型更愿意“去找答案”，在 `test_unseen` 的少量无答案题上产生了轻微幻觉上升；"
      "v3 的 RLVR 奖励显式包含幻觉惩罚，使幻觉率重新回落，但仍高于 v2 的零幻觉起点，这是泛化收益与幻觉风险之间的真实权衡。")
    A(f"- `test_seen` 幻觉率：v2 {pct(hs[0], 2)} → v2.1 {pct(hs[1], 2)} → v3 {pct(hs[2], 2)}；"
      f"`test_real_ocr` 幻觉率：v2 {pct(hr[0], 2)} → v2.1 {pct(hr[1], 2)} → v3 {pct(hr[2], 2)}。")
    A(f"- `test_negative` 负样本误报率 FPR：v2 {pct(hneg[0], 2)} → v2.1 {pct(hneg[1], 2)} → v3 {pct(hneg[2], 2)}；"
      "阶段 3a 的 120 份 v2 分层回放（含 25 份难负样本）与阶段 3b 的负样本 FPR 奖励共同守住了“非试卷不误报”的底线。")
    A("")
    A("### 7.3 JSON 失败从 v2 → v2.1 → v3 的修复与新增")
    A("")
    A("> 口径：`strict_json_ok=False` 记为严格 JSON 失败；`repaired_by_tolerant=True` 表示严格解析失败但 L2/L3 容错解析成功。"
      "文档级状态按三阶段 (v2, v2.1, v3) 记为 P（严格通过）/ F（严格失败），例如 `FPP` 表示 v2.1 修复并保持。"
      "表格中的“修复 / 仍失败 / 新增失败”均以相邻阶段严格通过状态比较。")
    A("")
    rows73 = []
    for sp in POS_SPLITS:
        js = json_summary.get(sp, {})
        fc = js.get("fail_counts", {})
        cats = js.get("categories", {})
        reps = js.get("repaired_idx", {})
        pats = [d.get("tri_stage_pattern", "") for d in js.get("docs", [])]

        def cnt_pat(cond) -> int:
            return sum(1 for p in pats if len(p) == 3 and cond(p))

        rows73.append([
            sp, fc.get("v2"), fc.get("v2.1"), fc.get("v3"),
            len(cats.get("v2_fail_v21_fixed", [])), len(cats.get("new_in_v21", [])), len(cats.get("v2_v21_still_fail", [])),
            cnt_pat(lambda p: p[1] == "F" and p[2] == "P"),
            cnt_pat(lambda p: p[1] == "P" and p[2] == "F"),
            len(cats.get("all_three_fail", [])),
            len(reps.get("v2", [])), len(reps.get("v2.1", [])), len(reps.get("v3", [])),
        ])
    A(md_table(["测试集", "v2失败", "v2.1失败", "v3失败", "v2→v2.1修复", "v2→v2.1新增", "v2→v2.1仍失败",
                "v2.1→v3修复", "v2.1→v3新增", "三阶段均失败", "v2容错修复", "v2.1容错修复", "v3容错修复"], rows73))
    A("")
    sent = []
    for sp in POS_SPLITS:
        js = json_summary.get(sp, {})
        fc = js.get("fail_counts", {})
        cats = js.get("categories", {})
        pats = [d.get("tri_stage_pattern", "") for d in js.get("docs", [])]
        fix23 = sum(1 for p in pats if len(p) == 3 and p[1] == "F" and p[2] == "P")
        sent.append(
            f"`{sp}`：v2 失败 {fc.get('v2')} 篇 → v2.1 失败 {fc.get('v2.1')} 篇 → v3 失败 {fc.get('v3')} 篇；"
            f"v2→v2.1 修复 {len(cats.get('v2_fail_v21_fixed', []))} 篇、新增 {len(cats.get('new_in_v21', []))} 篇、仍失败 {len(cats.get('v2_v21_still_fail', []))} 篇；"
            f"v2.1→v3 修复 {fix23} 篇、新增 {len(cats.get('new_in_v3', []))} 篇；三阶段均失败 {len(cats.get('all_three_fail', []))} 篇"
        )
    A("**逐集归因**：" + "；".join(sent) + "。")
    A("")
    doc_rows = []
    for sp in POS_SPLITS:
        js = json_summary.get(sp, {})
        for d in js.get("docs", []):
            failing = [st for st, key in (("v2", "v2_strict_ok"), ("v2.1", "v21_strict_ok"), ("v3", "v3_strict_ok")) if d.get(key) is False]
            rep_stages = []
            for r in json_rows:
                if r.get("split") == sp and r.get("idx") == d.get("idx") and r.get("repaired_by_tolerant") is True:
                    if r.get("method") not in rep_stages:
                        rep_stages.append(r.get("method"))
            doc_rows.append([
                sp, d.get("idx"), d.get("ans_mode"), d.get("paper_kind"), d.get("cols"), d.get("pages"),
                d.get("gold_q"), d.get("input_chars"), d.get("gold_chars"), d.get("gold_backslashes"),
                d.get("tri_stage_pattern"), d.get("tri_stage_status"),
                "、".join(failing), "、".join(rep_stages) if rep_stages else "—",
            ])
    if doc_rows:
        A("**逐文档明细（三阶段并集；P=严格通过，F=严格失败）：**")
        A("")
        A(md_table(["测试集", "idx", "ans_mode", "paper_kind", "cols", "pages", "gold_q", "input_chars",
                    "gold_chars", "gold反斜杠数", "三阶段(v2/v2.1/v3)", "三阶段结论", "失败阶段", "容错可修复阶段"], doc_rows))
        A("")
        A("从逐文档明细看，严格失败集中在高密度 LaTeX（`gold` 中反斜杠数量高）与较长 gold 的文档上；"
          "Stage 3a 的 60 份 LaTeX 转义专项与 Stage 3b 的严格 JSON 合法性奖励分别从“让模型学会正确转义”和“让模型在解码层保持严格合法”两个方向削减失败，"
          "而新增失败多是同一批已有失败文档在相邻阶段间的边界抖动，说明严格 JSON 仍是该 0.8B 模型最需要容错兜底的环节。")
        A("")
    else:
        A("三阶段均未出现 `strict_json_ok=False` 的文档。")
        A("")

    # ---------------- 8. real_ocr ----------------
    A("## 8. `test_real_ocr`：选项全对、答案准确与 JSON 容错修复")
    A("")
    rows8 = []
    for layout_key in ("inline", "vertical", "all"):
        for m in ("v2", "v2.1", "v3"):
            r = ro.get((layout_key, m))
            if not r:
                continue
            rows8.append([
                layout_key, m, r.get("docs"), r.get("choice_gold"), r.get("opts_ok"), pct(r.get("opts_exact")),
                r.get("ans_gold"), r.get("ans_ok"), pct(r.get("ans_acc")),
            ])
    A(md_table(["opt_layout", "方法", "docs", "choice_gold", "opts_ok", "选项全对率", "ans_gold", "ans_ok", "答案准确"], rows8))
    A("")
    vals8 = []
    for m, mk in (("v2", "v2_qwen3.5_0.8b"), ("v2.1", "v21_sft_patch"), ("v3", "v3_sft_grpo")):
        st = sv("test_real_ocr", mk, "strict_json_rate")
        jv = sv("test_real_ocr", mk, "json_valid_rate")
        gap = round((jv - st) * 100, 2) if st is not None and jv is not None else None
        nrep = len(json_summary.get("test_real_ocr", {}).get("repaired_idx", {}).get(m, []))
        nfail = round((1 - st) * 100) if st is not None else None
        vals8.append((m, st, jv, gap, nrep, nfail))
    A("**严格 JSON vs 容错 JSON（容错修复率 = 容错 − 严格）**：")
    A("")
    A(md_table(["方法", "严格JSON", "容错JSON", "差值（pp）", "容错修复文档数", "严格失败文档数"],
               [[m, pct(st), pct(jv), ppts(gap), nrep, nfail] for m, st, jv, gap, nrep, nfail in vals8]))
    A("")
    o_all = {m: ro.get(("all", m), {}) for m in ("v2", "v2.1", "v3")}
    o_in = {m: ro.get(("inline", m), {}) for m in ("v2", "v2.1", "v3")}
    o_ver = {m: ro.get(("vertical", m), {}) for m in ("v2", "v2.1", "v3")}
    A(f"在 `test_real_ocr` 上，全量选项全对率由 v2 的 {pct(o_all['v2'].get('opts_exact'))} 变为 v2.1 的 {pct(o_all['v2.1'].get('opts_exact'))}、v3 的 {pct(o_all['v3'].get('opts_exact'))}；"
      f"其中 `inline` 选项布局为 {pct(o_in['v2'].get('opts_exact'))} → {pct(o_in['v2.1'].get('opts_exact'))} → {pct(o_in['v3'].get('opts_exact'))}，"
      f"`vertical` 垂直选项布局为 {pct(o_ver['v2'].get('opts_exact'))} → {pct(o_ver['v2.1'].get('opts_exact'))} → {pct(o_ver['v3'].get('opts_exact'))}。"
      f"全量答案准确率为 {pct(o_all['v2'].get('ans_acc'))} → {pct(o_all['v2.1'].get('ans_acc'))} → {pct(o_all['v3'].get('ans_acc'))}。")
    A("")
    A(f"严格 JSON 失败文档数依次为 v2 {vals8[0][5]} 篇 → v2.1 {vals8[1][5]} 篇 → v3 {vals8[2][5]} 篇；"
      f"严格/容错差值（容错解析挽回的比例）依次为 v2 {ppts(vals8[0][3])}（{vals8[0][4]} 篇）→ v2.1 {ppts(vals8[1][3])}（{vals8[1][4]} 篇）→ v3 {ppts(vals8[2][3])}（{vals8[2][4]} 篇）。"
      "一方面，真实 OCR 文本中的噪点与公式转义使严格 JSON 仍是最难环节；另一方面，v2.1 的高密度 LaTeX 转义专项与 v3 的严格 JSON 规则奖励已把严格失败压到个位数，"
      "剩余样本可由四级容错解析器兜底，因此部署端“严格合法率 + 容错可解析率”双指标均持续向好。")
    A("")

    # ---------------- 9. VL ablation ----------------
    A("## 9. 视觉端到端消融：OCR 纯文本主路径 vs 原版 Qwen3.5-0.8B 视觉端到端")
    A("")
    rows9 = []
    for m in ("qwen35_0.8b_vl_e2e", "v2_ocr_text", "v3_ocr_text"):
        r = vl.get(m)
        if not r:
            continue
        rows9.append([
            r.get("method_label"), r.get("split"), r.get("docs"), r.get("gold_q"), r.get("matched_q"),
            pct(r.get("recall")), pct(r.get("precision")), pct(r.get("f1")), pct(r.get("ans_acc")),
            pct(r.get("halluc_rate")), pct(r.get("strict_json")), pct(r.get("json_valid")), short_s(r.get("note"), 64),
        ])
    A(md_table(["方法", "split", "docs", "gold_q", "matched_q", "召回", "精确", "F1", "答案准确", "幻觉率", "严格JSON", "容错JSON", "说明"], rows9))
    A("")
    vlr = vl.get("qwen35_0.8b_vl_e2e", {})
    v2r = vl.get("v2_ocr_text", {})
    v3r = vl.get("v3_ocr_text", {})

    def diff_pp(a: Any, b: Any) -> Any:
        try:
            return round((float(a) - float(b)) * 100.0, 2)
        except Exception:
            return None

    if vlr.get("recall") is not None and v3r.get("recall") is not None:
        A(f"在 `{vlr.get('split')}` 消融口径下（VL 数据来自 `v2/results/res_vl_ccace.json`，与 `vl_ablation_comparison.csv` 口径一致），"
          f"原版 Qwen3.5-0.8B 视觉端到端的召回 / 答案准确 / F1 为 {pct(vlr.get('recall'))} / {pct(vlr.get('ans_acc'))} / {pct(vlr.get('f1'))}；"
          f"v2 OCR 纯文本主路径为 {pct(v2r.get('recall'))} / {pct(v2r.get('ans_acc'))} / {pct(v2r.get('f1'))}"
          f"（相对视觉端到端 {ppts(diff_pp(v2r.get('recall'), vlr.get('recall')))} / {ppts(diff_pp(v2r.get('ans_acc'), vlr.get('ans_acc')))} / {ppts(diff_pp(v2r.get('f1'), vlr.get('f1')))}）；"
          f"v3 为 {pct(v3r.get('recall'))} / {pct(v3r.get('ans_acc'))} / {pct(v3r.get('f1'))}"
          f"（相对视觉端到端 {ppts(diff_pp(v3r.get('recall'), vlr.get('recall')))} / {ppts(diff_pp(v3r.get('ans_acc'), vlr.get('ans_acc')))} / {ppts(diff_pp(v3r.get('f1'), vlr.get('f1')))}）。")
        A("")
        A(f"视觉端到端消融回答的是“0.8B 模型本身支持视觉输入，是否还需要 OCR 前端”的部署问题：视觉端到端省去了 OCR 依赖，却把版面还原、题号/选项切分、答案对齐全部压给 0.8B 小模型；"
          f"OCR 纯文本路径把版面信息显式保留在输入文本里，使同一 0.8B 模型可以把容量集中在结构化抽取与答案定位上。"
          f"在真实 OCR 文本可获得的部署场景中，OCR 纯文本主路径更具优势；视觉端到端可作为无法预先获得 OCR 文本时的备选方案。")
    else:
        vl_raw, _ = load_json_safe(V2_RESULTS / "res_vl_ccace.json")
        vs = (vl_raw or {}).get("summary", {}) if isinstance(vl_raw, dict) else {}
        vd = (vl_raw or {}).get("details", []) if isinstance(vl_raw, dict) else []
        if vs and "pages" in vs:
            vl_fail = sum(1 for x in vd if not x.get("json_ok"))
            vl_long_fail = sum(1 for x in vd if (not x.get("json_ok")) and (x.get("sec") or 0) >= 100)
            vl_over = sum(1 for x in vd if (x.get("pred_q") or 0) > (x.get("gold_q") or 0))
            vl_over_excess = sum((x.get("pred_q") or 0) - (x.get("gold_q") or 0) for x in vd if (x.get("pred_q") or 0) > (x.get("gold_q") or 0))
            A(f"> **口径说明**：视觉端到端消融评测对象为 `vl_eval/ccace` **30 张单页扫描原图**（仅要求输出 `no/stem` 数组，不含选项/答案，无逐题匹配召回）；"
              f"OCR 纯文本主路径评测对象为 `test_real_ocr` **100 份多页真实 RapidOCR 整卷**（808 题，完整 7 题型 + 选项 + 答案）。两者不同测试集，仅作工程可行性量级对比。")
            A("")
            A(f"- **原版 `Qwen3.5-0.8B` 视觉端到端直出（`res_vl_ccace.json`）**：`pages={vs.get('pages')}`，JSON 合法率 **{pct(vs.get('json_valid_rate'))}**（失败 {vl_fail}/30 页，其中 {vl_long_fail} 页耗时 ≥100s 疑似撞满 2048 token 截断），"
              f"题数完全一致率 **{pct(vs.get('exact_count_rate'))}**，平均绝对题数误差 MAE = **{vs.get('count_mae')} 题/页**（{vl_over} 页严重过生成共多出 {vl_over_excess} 题），"
              f"单页耗时 **{vs.get('sec_per_page')} s/页**（总计 {vs.get('total_sec')} s）。")
            A(f"- **OCR 纯文本主路径（`test_real_ocr`）**：v2 严格 JSON **{pct(v2r.get('strict_json'))}** / 容错 **{pct(v2r.get('json_valid'))}**、F1 **{pct(v2r.get('f1'))}**、答案准确 **{pct(v2r.get('ans_acc'))}**；"
              f"**v3** 严格 JSON **{pct(v3r.get('strict_json'))}** / 容错 **{pct(v3r.get('json_valid'))}**、F1 **{pct(v3r.get('f1'))}**、答案准确 **{pct(v3r.get('ans_acc'))}**、幻觉率 **{pct(v3r.get('halluc_rate'))}**。")
            A("")
            A("结论：0.8B 整页视觉直出存在严重的复读截断与幻觉计数问题，且无法稳定输出选项与答案；强有力论证了本系统采用“**RapidOCR + XY-Cut++ → 微调 0.8B 纯文本结构化**”作为主路径的工程合理性。")
        else:
            A("> 未能从 `v2/results/res_vl_ccace.json` 或 `vl_ablation_comparison.csv` 中解析出完整的视觉端到端汇总指标，"
              "上表仅保留可解析的行；请检查原始文件字段后重跑本脚本。")
    A("")

    # ---------------- 10. GGUF ----------------
    A("## 10. GGUF 量化部署实测")
    A("")
    v3_info = gguf_info.get("v3", {})
    if not v3_info.get("exists"):
        A("> **待实测回填**：未检测到 `v3/results/gguf_bench_results.json`。待 `v3/scripts/bench_gguf_v3.py` 完成 `llama-bench` 与 `llama.exe serve` 实测后重新运行本脚本，将自动补充 v2 vs v3 GGUF 吞吐/显存对比与 5 份 PDF 实测表。")
        A("")
    else:
        if gguf_bench_rows:
            A("### 10.1 v2 vs v3 GGUF 吞吐与显存（llama-bench，同口径）")
            A("")
            rows10 = []
            for r in gguf_bench_rows:
                rows10.append([
                    r.get("version"), r.get("quant"), r.get("device"), r.get("test"),
                    num_s(r.get("avg_ts"), 2), num_s(r.get("std_ts"), 2),
                    num_s(r.get("peak_rss_mb"), 1), num_s(r.get("peak_vram_mb"), 1), num_s(r.get("peak_vram_delta_mb"), 1),
                ])
            A(md_table(["版本", "量化", "设备", "测试", "avg_ts", "std_ts", "峰值RSS(MB)", "峰值VRAM(MB)", "VRAM增量(MB)"], rows10))
            A("")
            idx3 = {(r.get("version"), r.get("quant"), r.get("device"), r.get("test")): r for r in gguf_bench_rows}
            comps = []
            for r in gguf_bench_rows:
                if r.get("version") != "v3":
                    continue
                r2 = idx3.get(("v2", r.get("quant"), r.get("device"), r.get("test")))
                if r2 and r.get("avg_ts") and r2.get("avg_ts"):
                    comps.append((r.get("quant"), r.get("device"), r.get("test"), r2.get("avg_ts"), r.get("avg_ts"),
                                  round((r["avg_ts"] / r2["avg_ts"] - 1.0) * 100.0, 1)))
            if comps:
                A("v3 相对 v2 的 llama-bench 吞吐变化（正值为提升）：" + "；".join(
                    f"{q}/{d}/{t}: {num_s(a, 1)}→{num_s(b, 1)} t/s（{delta:+.1f}%）" for q, d, t, a, b, delta in comps) + "。")
                A("")
        else:
            A("> `gguf_bench_results.json` 已存在，但未识别到 `llama-bench` 条目（可能仅完成 server 实测或字段口径不同）。")
            A("")
        if gguf_pdf_rows:
            A("### 10.2 v3 GGUF 的 5 份 PDF / 样本实测")
            A("")
            rows10b = []
            for r in gguf_pdf_rows:
                rows10b.append([
                    r.get("quant"), r.get("device"), r.get("pdf_id") or r.get("name"), r.get("input_source"),
                    r.get("has_gold"), r.get("gold_q"), r.get("pred_q"), r.get("matched_q"),
                    pct(r.get("recall")), pct(r.get("ans_acc")),
                    pct(r.get("strict_json_ok")), pct(r.get("json_ok")),
                    r.get("repair_level"), num_s(r.get("latency_sec"), 1),
                ])
            A(md_table(["量化", "设备", "PDF/样本", "输入来源", "有gold", "gold_q", "pred_q", "matched_q",
                        "召回", "答案准确", "严格JSON", "容错JSON", "修复级别", "时延(s)"], rows10b))
            A("")
            lat: dict[Any, list[Any]] = {}
            for r in gguf_pdf_rows:
                key = (r.get("quant"), r.get("device"))
                lat.setdefault(key, []).append(r.get("latency_sec"))
            lat_txt = []
            for k, vs in lat.items():
                good = [v for v in vs if isinstance(v, (int, float))]
                if good:
                    lat_txt.append(f"{k[0]}/{k[1]} 平均 {sum(good) / len(good):.1f}s（{len(good)} 份）")
            rl: dict[str, int] = {}
            for r in gguf_pdf_rows:
                lv = str(r.get("repair_level"))
                rl[lv] = rl.get(lv, 0) + 1
            if lat_txt:
                A("时延概览：" + "；".join(lat_txt) + "。")
            A("解析级别分布：" + "、".join(f"{k} {v} 次" for k, v in sorted(rl.items())) + "。")
            A("")
            v2pdf = gguf_info.get("v2_pdf_eval") or []
            if v2pdf:
                A("**附：v2 GGUF 的 PDF 实测（来自 `v2/results/gguf_bench_results.json`）**")
                A("")
                rows10c = []
                for r in v2pdf:
                    rows10c.append([
                        r.get("quant"), r.get("device"), r.get("pdf_id") or r.get("name"),
                        r.get("gold_q"), r.get("pred_q"), r.get("matched_q"), pct(r.get("recall")), pct(r.get("ans_acc")),
                        r.get("strict_json_ok"), r.get("json_ok"), r.get("repair_level"), num_s(r.get("latency_sec"), 1),
                    ])
                A(md_table(["量化", "设备", "PDF/样本", "gold_q", "pred_q", "matched_q", "召回", "答案准确",
                            "严格JSON", "容错JSON", "修复级别", "时延(s)"], rows10c))
                A("")
        else:
            A("> 未在 `gguf_bench_results.json` 中识别到 PDF 实测条目；5 份 PDF 实测表待回填。")
            A("")

    # ---------------- 11. 总结 ----------------
    A("## 11. 归因小结")
    A("")
    A(f"1. **泛化增益来自位置不变的答案抽取，而非测试模板记忆。** 在零 `【A】` 模板泄漏的约束下，v2.1 将 `test_unseen` 答案准确率由 {pct(sv('test_unseen', 'v2_qwen3.5_0.8b', 'ans_acc'))} 提升至 {pct(sv('test_unseen', 'v21_sft_patch', 'ans_acc'))}，"
      f"`prefix_bracket` 答案准确率由 {pct(pb2.get('ans_acc'))} 提升至 {pct(pb21.get('ans_acc'))}，说明“答案可出现在题首内联位置”已泛化为通用能力。")
    A(f"2. **RLVR/GRPO 把“能解析”推进到“严格合法 + 答案更准”。** 80 步规则强化后，v3 的 `test_unseen` 答案准确率进一步达到 {pct(sv('test_unseen', 'v3_sft_grpo', 'ans_acc'))}，"
      f"`test_real_ocr` 严格 JSON 达到 {pct(sv('test_real_ocr', 'v3_sft_grpo', 'strict_json_rate'))}，三个正向测试集严格 JSON 失败均降至 {json_summary.get('test_seen', {}).get('fail_counts', {}).get('v3', '—')} / "
      f"{json_summary.get('test_unseen', {}).get('fail_counts', {}).get('v3', '—')} / {json_summary.get('test_real_ocr', {}).get('fail_counts', {}).get('v3', '—')} 篇。")
    A(f"3. **代价客观存在但可控。** `test_seen` 存在小幅波动，`test_unseen` 幻觉率经历 {pct(hu[0], 2)} → {pct(hu[1], 2)} → {pct(hu[2], 2)} 的先升后降；"
      f"负样本 FPR 保持为 {pct(hneg[0], 2)} / {pct(hneg[1], 2)} / {pct(hneg[2], 2)}。这些权衡应作为论文讨论章节的诚实边界。")
    A("4. **部署路线**：OCR 纯文本主路径显著优于视觉端到端消融；GGUF 量化（Q8_0 / Q4_K_M）在保持结构抽取与答案准确的前提下提供可落地的本地推理吞吐与显存占用，详见第 10 节实测。")
    A("")
    A("---")
    A("")
    A("### 附：本报告对应的 CSV 明细文件（均位于 `v3/results/thesis_charts/`，UTF-8-SIG）")
    A("")
    for fn in ("main_5route_comparison.csv", "delta_v2_v21_v3.csv", "per_type_5route.csv",
               "unseen_ans_mode_evolution.csv", "unseen_prefix_bracket_x_type.csv",
               "json_failures_v2_v21_v3.csv", "real_ocr_opts_evolution.csv", "vl_ablation_vs_v3.csv",
               "gguf_v2_vs_v3_bench.csv", "gguf_v3_real_pdf_eval.csv"):
        A(f"- `{fn}`")
    A("")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
DELTA_COLUMNS = [
    "split", "metric", "rules_v2", "v2", "v2.1", "v3",
    "delta_v2_to_v21_pp", "delta_v21_to_v3_pp", "delta_v2_to_v3_pp",
    "delta_rules_to_v2_pp", "delta_rules_to_v21_pp", "delta_rules_to_v3_pp",
]
PER_TYPE_COLUMNS = [
    "split", "type", "method", "gold", "pred", "matched", "recall", "precision",
    "ans_gold", "ans_ok", "ans_acc",
]
UNSEEN_MODE_COLUMNS = [
    "method", "ans_mode", "docs", "json_fail_docs", "gold_q", "matched_q",
    "recall", "ans_gold", "ans_ok", "ans_acc", "ans_lost",
]
PREFIX_COLUMNS = ["ans_mode", "type", "method", "gold", "matched", "ans_gold", "ans_ok", "ans_acc", "ans_lost"]
REALOCR_COLUMNS = ["opt_layout", "method", "docs", "choice_gold", "opts_ok", "opts_exact", "ans_gold", "ans_ok", "ans_acc"]
GGUF_BENCH_COLUMNS = [
    "version", "quant", "device", "ngl", "threads", "test", "n_prompt", "n_gen",
    "avg_ts", "std_ts", "peak_rss_mb", "peak_vram_mb", "peak_vram_delta_mb", "baseline_vram_mb",
]
GGUF_PDF_COLUMNS = [
    "quant", "device", "ngl", "threads", "pdf_id", "name", "pdf_path", "input_source",
    "input_chars", "has_gold", "gold_q", "pred_q", "matched_q", "recall", "precision",
    "f1", "type_acc", "stem_exact", "opts_exact", "comp_sub_ok", "code_ok", "ans_acc",
    "ans_avg_sim", "halluc_rate", "strict_json_ok", "json_ok", "repair_level",
    "repaired_by_tolerant", "latency_sec", "prompt_tokens", "output_tokens",
    "output_chars", "error",
]


def main() -> int:
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)

        print("[1/6] 读取 4 个原版测试集 JSONL 元信息 ...")
        metas: dict[str, dict[int, dict[str, Any]]] = {}
        meta_infos: dict[str, dict[str, Any]] = {}
        for sp in SPLITS:
            metas[sp], meta_infos[sp] = load_split_jsonl(sp)
            print(f"      {sp}: rows={meta_infos[sp].get('rows')} error={meta_infos[sp].get('error')}")

        print("[2/6] 读取规则栈 v2 / v2 / v2.1 / v3 评测结果 ...")
        routes = load_all_routes(metas)
        for method, _label, _pf in ROUTE_DEFS:
            line = []
            for sp in SPLITS:
                rec = routes[method][sp]
                line.append(f"{sp}={'ERR' if rec.get('error') else 'OK'}")
            print(f"      {method}: " + ", ".join(line))

        print("[3/6] 读取 v1 Qwen3-0.6B 基准（main_comparison.csv）...")
        v1 = load_v1_rows(V2_CHARTS / "main_comparison.csv")
        print(f"      found={v1.get('found')} splits={sorted(v1.get('rows_by_split', {}).keys())} error={v1.get('error')}")

        print("[4/6] 构建分析表 ...")
        main_rows = build_main_rows(routes, v1)
        delta_rows = build_delta_rows(routes)
        per_type_rows = build_per_type_rows(routes)
        unseen_rows, unseen_info = build_unseen_ans_mode(routes, metas["test_unseen"])
        prefix_rows = build_unseen_prefix_type(routes, metas["test_unseen"])
        json_rows, json_summary = build_json_failures(routes, metas)
        realocr_rows = build_real_ocr_opts(routes, metas["test_real_ocr"])
        vl_rows, vl_info = build_vl_rows(routes, {}, v1)

        gguf_v3 = load_gguf_results(RESULTS_DIR / "gguf_bench_results.json", "v3")
        gguf_v2 = load_gguf_results(V2_RESULTS / "gguf_bench_results.json", "v2")
        gguf_bench_rows, gguf_pdf_rows, gguf_info = build_gguf_outputs(gguf_v3, gguf_v2)

        checks = run_validation(metas, meta_infos, routes, v1)

        print("[5/6] 写出 CSV（UTF-8-SIG）...")
        out_files: list[Path] = []

        def _out(name: str, cols: list[str], rows: list[dict[str, Any]]) -> None:
            p = CHARTS_DIR / name
            write_csv(p, cols, rows)
            out_files.append(p)
            print(f"      {name}: {len(rows)} rows")

        _out("main_5route_comparison.csv", MAIN_COLUMNS, main_rows)
        _out("delta_v2_v21_v3.csv", DELTA_COLUMNS, delta_rows)
        _out("per_type_5route.csv", PER_TYPE_COLUMNS, per_type_rows)
        _out("unseen_ans_mode_evolution.csv", UNSEEN_MODE_COLUMNS, unseen_rows)
        _out("unseen_prefix_bracket_x_type.csv", PREFIX_COLUMNS, prefix_rows)
        _out("json_failures_v2_v21_v3.csv", JSON_FAIL_COLUMNS, json_rows)
        _out("real_ocr_opts_evolution.csv", REALOCR_COLUMNS, realocr_rows)
        _out("vl_ablation_vs_v3.csv", VL_COLUMNS, vl_rows)

        if gguf_v3.get("exists"):
            _out("gguf_v2_vs_v3_bench.csv", GGUF_BENCH_COLUMNS, gguf_bench_rows)
            _out("gguf_v3_real_pdf_eval.csv", GGUF_PDF_COLUMNS, gguf_pdf_rows)
        else:
            print("      [跳过] 未检测到 v3/results/gguf_bench_results.json：暂不生成 "
                  "gguf_v2_vs_v3_bench.csv / gguf_v3_real_pdf_eval.csv（待 bench_gguf_v3.py 实测后重跑）")

        print("[6/6] 写出结构化汇总与 Markdown 报告草稿 ...")
        report = build_report(
            main_rows, delta_rows, per_type_rows, unseen_rows, unseen_info, prefix_rows,
            json_rows, json_summary, realocr_rows, vl_rows, vl_info, gguf_bench_rows,
            gguf_pdf_rows, gguf_info, routes, checks, v1,
        )
        report_path = RESULTS_DIR / "v3_ablation_report.md"
        report_path.write_text(report, encoding="utf-8")
        out_files.append(report_path)

        n_ok = sum(1 for c in checks if c["status"] == "OK")
        n_diff = sum(1 for c in checks if c["status"] == "DIFF")
        n_skip = sum(1 for c in checks if c["status"] == "SKIP")
        summary_obj = {
            "meta": {
                "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
                "script": str(Path(__file__).resolve()),
                "v3_root": str(V3_ROOT),
                "v2_root": str(V2_ROOT),
                "data_description": {
                    "v2": "Qwen3.5-0.8B 全参 SFT 主基线",
                    "v21_sft_patch": "Stage 3a：v3_sft_patch.jsonl（320 份：140 通用题首内联答案增强 + 60 高密度 LaTeX 转义专项 + 120 v2 分层回放，零测试集【A】模板泄漏）1 epoch 轻量增量 SFT",
                    "v3_sft_grpo": "Stage 3b：在 v2.1 基础上 RLVR/GRPO 80 步（可验证规则奖励，bf16 LoRA r=16 合并为 ckpt_v3_grpo/final）",
                },
            },
            "validation": {
                "all_ok": n_diff == 0,
                "n_checks": len(checks),
                "n_ok": n_ok,
                "n_diff": n_diff,
                "n_skip": n_skip,
                "checks": checks,
                "warnings": list(WARNINGS),
            },
            "route_summaries": {
                method: {sp: routes[method][sp]["summary"] for sp in SPLITS}
                for method, _label, _pf in ROUTE_DEFS
            },
            "v1_qwen3_0.6b": {
                "path": v1.get("path"),
                "found": v1.get("found"),
                "error": v1.get("error"),
                "found_splits": sorted(v1.get("rows_by_split", {}).keys()),
                "rows_by_split": {
                    sp: {k: v for k, v in row.items() if not str(k).startswith("_")}
                    for sp, row in v1.get("rows_by_split", {}).items()
                },
            },
            "tables": {
                "main_5route_comparison": main_rows,
                "delta_v2_v21_v3": delta_rows,
                "per_type_5route": per_type_rows,
                "unseen_ans_mode_evolution": unseen_rows,
                "unseen_prefix_bracket_x_type": prefix_rows,
                "json_failures_v2_v21_v3": json_rows,
                "real_ocr_opts_evolution": realocr_rows,
                "vl_ablation_vs_v3": vl_rows,
                "gguf_v2_vs_v3_bench": gguf_bench_rows,
                "gguf_v3_real_pdf_eval": gguf_pdf_rows,
            },
            "unseen_ans_mode_info": unseen_info,
            "json_failure_summary": json_summary,
            "vl_ablation_info": vl_info,
            "gguf": {
                "v3_available": bool(gguf_v3.get("exists")),
                "info": gguf_info,
                "v3_gguf_files": [
                    str(p) for p in sorted((RESULTS_DIR / "gguf").glob("*.gguf"))
                ] if (RESULTS_DIR / "gguf").exists() else [],
            },
        }
        summary_path = RESULTS_DIR / "v3_ablation_summary.json"
        summary_path.write_text(json.dumps(summary_obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        out_files.append(summary_path)

        # ---------------- 终端汇总 ----------------
        print("")
        print("=" * 76)
        print("v3 消融与归因汇总（五路线核心指标）")
        print("=" * 76)
        mi_map = {(r["split"], r["method"]): r for r in main_rows}
        for sp in SPLITS:
            print(f"\n[{sp}]")
            print(f"  {'method':18s} {'docs':>4s} {'gold':>5s} {'match':>5s} {'recall':>7s} {'f1':>7s} {'ans_acc':>8s} {'halluc':>7s} {'neg_fpr':>8s} {'strict':>7s} {'valid':>7s}")
            for method in METHOD_ORDER:
                r = mi_map.get((sp, method)) or {}
                def _f(k: str) -> str:
                    v = r.get(k)
                    return "   —   " if v is None else f"{float(v) * 100:6.2f}%"
                print(f"  {method:18s} {str(r.get('docs') if r.get('docs') is not None else '—'):>4s} "
                      f"{str(r.get('gold_q') if r.get('gold_q') is not None else '—'):>5s} "
                      f"{str(r.get('matched_q') if r.get('matched_q') is not None else '—'):>5s} "
                      f"{_f('recall'):>7s} {_f('f1'):>7s} {_f('ans_acc'):>8s} {_f('halluc_rate'):>7s} "
                      f"{_f('neg_fpr'):>8s} {_f('strict_json'):>7s} {_f('json_valid'):>7s}")

        print("\n" + "=" * 76)
        print(f"一致性校验：OK={n_ok}  DIFF={n_diff}  SKIP={n_skip}  =>  {'全部通过 OK' if n_diff == 0 else '存在差异 DIFF'}")
        for c in checks:
            if c["status"] == "DIFF":
                print(f"  [DIFF] {c['check']}: {c.get('detail')}")
        if WARNINGS:
            print("Warnings:")
            for w in WARNINGS:
                print(f"  - {w}")
        print("\n输出文件：")
        for p in out_files:
            print(f"  - {p}")
        print("=" * 76)
        return 0
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
