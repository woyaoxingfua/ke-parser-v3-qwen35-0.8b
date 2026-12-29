#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3 GGUF 量化部署实测脚本（纯 Python 标准库，独立实现，不写入 v2 任何文件）。

功能：
  1. `llama-bench.exe` 吞吐矩阵：Q8_0 / Q4_K_M × (GPU ngl=99, CPU-4T ngl=0, CPU-8T ngl=0)
     GPU 配置跑 pp512/pp2048/tg128/tg512；CPU 配置只跑 pp512/tg128（与 v2 对齐，省时间）。
  2. `llama.exe serve` 实测：本目录的 llama.cpp 1.2.0-dev build 13741 没有 llama-server.exe，
     必须使用统一入口 `llama.exe serve ...`（脚本启动前会先探测 `serve --help`）。
     请求走 OpenAI 兼容接口 /v1/chat/completions，系统提示词取自 v3 训练数据首条 system message。
  3. 内存/显存采样：进程树 RSS（psutil 可用时优先，否则 ctypes API 兜底）+ nvidia-smi 显存。
  4. 5 份 PDF / 样本实测与四级容错 JSON 解析：
       L1_strict -> L2_strict_false -> L3_latex_escape -> L4_truncated_tail
     有 gold 时按与 eval_v2.py 相同的口径计算 recall / precision / f1 / ans_acc 等。
  5. 输出：
       v3/results/gguf_bench_results.json
       v3/results/thesis_charts/gguf_v3_deploy_bench.csv   (UTF-8-SIG)
       v3/results/thesis_charts/gguf_v3_real_pdf_eval.csv  (UTF-8-SIG)
       v3/results/logs/llama_serve_{quant}_{device}.log

用法示例：
  python bench_gguf_v3.py                 # 完整 benchmark + server 实测
  python bench_gguf_v3.py --skip-bench    # 只跑 llama.exe serve
  python bench_gguf_v3.py --skip-server   # 只跑 llama-bench
  python bench_gguf_v3.py --help
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as _dt
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------
# 路径常量（v3 专用）
# ----------------------------------------------------------------------------
# 跨平台路径约定：
#   KE_LAB_ROOT       实验根目录，其下包含 v2/ 与 v3/ 工作区（默认为仓库根目录）
#   KE_WORKSPACE_ROOT 外部知识引擎工作区根目录（默认 ~/Downloads/knowledge-engine-v10-cognitive-graph-studio）
LAB_ROOT = Path(os.environ.get("KE_LAB_ROOT") or Path(__file__).resolve().parents[2])
WORKSPACE_ROOT = Path(
    os.environ.get("KE_WORKSPACE_ROOT")
    or (Path.home() / "Downloads" / "knowledge-engine-v10-cognitive-graph-studio")
)
V3_ROOT = LAB_ROOT / "v3"
V2_ROOT = LAB_ROOT / "v2"
BIN_DIR = V2_ROOT / "tools" / "llama_bin"
LLAMA_BENCH = BIN_DIR / "llama-bench.exe"
LLAMA_EXE = BIN_DIR / "llama.exe"
GGUF_MAP = {
    "Q8_0": V3_ROOT / "results" / "gguf" / "ke-parser-v3-qwen35-0.8b-Q8_0.gguf",
    "Q4_K_M": V3_ROOT / "results" / "gguf" / "ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf",
}
QA_DIR = WORKSPACE_ROOT / "qa-fix"
V2_DS = V2_ROOT / "ds"
RESULTS_DIR = V3_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "thesis_charts"
LOGS_DIR = RESULTS_DIR / "logs"
JSON_OUT = RESULTS_DIR / "gguf_bench_results.json"
CSV_BENCH_OUT = CHARTS_DIR / "gguf_v3_deploy_bench.csv"
CSV_PDF_OUT = CHARTS_DIR / "gguf_v3_real_pdf_eval.csv"
DEFAULT_PORT = 18089
CTX_SIZE = 8192

ALL_TYPES = ("single_choice", "multi_choice", "true_false", "fill_blank", "short_answer", "composite", "coding")

PDF_CASES = [
    {"id": "digital", "name": "digital.pdf", "pdf": QA_DIR / "digital.pdf", "split": None, "idx": None},
    {"id": "true_double_digital", "name": "true-double-digital.pdf", "pdf": QA_DIR / "true-double-digital.pdf", "split": None, "idx": None},
    {"id": "long_6", "name": "long-6.pdf", "pdf": QA_DIR / "long-6.pdf", "split": None, "idx": None},
    {"id": "unseen_0000", "name": "test_unseen/0000.pdf", "pdf": V2_DS / "test_unseen" / "pdf" / "0000.pdf", "split": "test_unseen", "idx": 0},
    {"id": "real_ocr_0000", "name": "test_real_ocr/0000.pdf", "pdf": V2_DS / "test_real_ocr" / "pdf" / "0000.pdf", "split": "test_real_ocr", "idx": 0},
]

BENCH_MATRIX = [
    {"quant": "Q8_0", "device": "GPU", "ngl": 99, "threads": None, "tests": ["pp512", "pp2048", "tg128", "tg512"]},
    {"quant": "Q4_K_M", "device": "GPU", "ngl": 99, "threads": None, "tests": ["pp512", "pp2048", "tg128", "tg512"]},
    {"quant": "Q8_0", "device": "CPU-4T", "ngl": 0, "threads": 4, "tests": ["pp512", "tg128"]},
    {"quant": "Q4_K_M", "device": "CPU-4T", "ngl": 0, "threads": 4, "tests": ["pp512", "tg128"]},
    {"quant": "Q8_0", "device": "CPU-8T", "ngl": 0, "threads": 8, "tests": ["pp512", "tg128"]},
    {"quant": "Q4_K_M", "device": "CPU-8T", "ngl": 0, "threads": 8, "tests": ["pp512", "tg128"]},
]

SERVER_MATRIX = [
    {"quant": "Q8_0", "device": "GPU", "ngl": 99, "threads": 8,
     "pdf_ids": ["digital", "true_double_digital", "long_6", "unseen_0000", "real_ocr_0000"]},
    {"quant": "Q4_K_M", "device": "GPU", "ngl": 99, "threads": 8,
     "pdf_ids": ["digital", "true_double_digital", "long_6", "unseen_0000", "real_ocr_0000"]},
    {"quant": "Q4_K_M", "device": "CPU-8T", "ngl": 0, "threads": 8,
     "pdf_ids": ["digital", "unseen_0000", "real_ocr_0000"]},
    {"quant": "Q8_0", "device": "CPU-8T", "ngl": 0, "threads": 8,
     "pdf_ids": ["digital"]},
]

WARNINGS: list[str] = []
ERRORS: list[dict[str, Any]] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"[WARN] {msg}", flush=True)


def log(msg: str) -> None:
    print(msg, flush=True)


def _creationflags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


# ----------------------------------------------------------------------------
# 四级容错 JSON 解析：L1_strict -> L2_strict_false -> L3_latex_escape -> L4_truncated_tail
# ----------------------------------------------------------------------------
def _strip_fences(txt: str) -> str:
    txt = str(txt or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    return txt


def _fix_latex_backslashes(s: str) -> str:
    # 修复未转义 LaTeX 反斜杠（如 \frac, \lim, \tan, \sum 等）
    return re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", s)


def _close_json_brackets(prefix: str) -> Any:
    """对截断的 JSON 前缀补齐引号与右括号；成功返回修复后的字符串，否则 None。"""
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in prefix:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            if not stack:
                return None
            opener = stack.pop()
            if (opener == "[" and ch != "]") or (opener == "{" and ch != "}"):
                return None
        # 其余字符忽略
    if not stack or stack[0] != "[":
        return None
    out = prefix
    if in_str:
        if esc:
            out = out[:-1]  # 去掉悬挂的反斜杠转义
        out += '"'
    # 去掉对象/数组末尾悬挂的逗号/冒号
    out = re.sub(r"[,:]\s*$", "", out.rstrip())
    for opener in reversed(stack):
        out += "]" if opener == "[" else "}"
    return out


def _try_loads_array(s: str) -> Any:
    s2 = re.sub(r",\s*([}\]])", r"\1", s)
    for cand in (s2, _fix_latex_backslashes(s2)):
        try:
            obj = json.loads(cand, strict=False)
            if isinstance(obj, list) and len(obj) > 0:
                return obj
        except Exception:
            pass
    return None


def _repair_truncated_tail(cand: str) -> Any:
    start = cand.find("[")
    if start < 0:
        return None
    s = cand[start:]
    positions = [i for i, ch in enumerate(s) if ch in "}]"]
    if not positions:
        return None
    # 从右往左尝试，优先保留尽量多的完整元素
    for pos in reversed(positions[-900:]):
        prefix = s[: pos + 1]
        fixed = _close_json_brackets(prefix)
        if not fixed:
            continue
        arr = _try_loads_array(fixed)
        if arr is not None:
            return arr
    return None


def parse_tolerant_json(raw: str) -> tuple[list[dict[str, Any]], str, bool, bool]:
    """返回 (arr, repair_level, strict_ok, json_ok)。"""
    txt = _strip_fences(raw)
    # L1: 严格解析
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)], "L1_strict", True, True
    except Exception:
        pass
    cand = txt
    m = re.search(r"\[[\s\S]*\]", txt)
    if m:
        cand = m.group(0)
    elif "[" in txt:
        cand = txt[txt.find("["):]
    # L2: 容忍裸控制字符
    try:
        obj = json.loads(cand, strict=False)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)], "L2_strict_false", False, True
    except Exception:
        pass
    # L3: 修复未转义 LaTeX 反斜杠
    try:
        obj = json.loads(_fix_latex_backslashes(cand), strict=False)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)], "L3_latex_escape", False, True
    except Exception:
        pass
    # L4: 截断尾修复（输出达到 max_tokens 或网络截断时尽力恢复完整前缀）
    arr = _repair_truncated_tail(cand)
    if arr is not None:
        return [x for x in arr if isinstance(x, dict)], "L4_truncated_tail", False, True
    return [], "FAIL", False, False


# ----------------------------------------------------------------------------
# 评测口径（与 v3/scripts/eval_v2.py 完全一致的单文档重算）
# ----------------------------------------------------------------------------
def norm(s: Any) -> str:
    return re.sub(r"[\W_]+", "", str(s or "")).lower()


def sim(x: Any, y: Any) -> float:
    nx, ny = norm(x), norm(y)
    if not nx and not ny:
        return 1.0
    if not nx or not ny:
        return 0.0
    return difflib.SequenceMatcher(None, nx, ny).ratio()


def _norm_ans_for_type(qtype: str, ans: Any) -> str:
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


def score_doc(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> dict[str, Any]:
    is_neg = len(gold) == 0
    if is_neg:
        return {
            "is_negative": True, "neg_fp": int(len(pred) > 0), "gold": 0, "pred": len(pred),
            "matched": 0, "type_ok": 0, "stem_ok": 0, "choice_gold": 0, "opts_ok": 0,
            "comp_gold": 0, "comp_sub_ok": 0, "code_gold": 0, "code_ok": 0,
            "ans_gold": 0, "ans_ok": 0, "ans_sim_sum": 0.0, "noans_gold": 0,
            "halluc_cnt": 0, "by_type": {},
        }
    used: set[int] = set()
    by_type: dict[str, dict[str, int]] = {}

    def bt(t: str) -> dict[str, int]:
        return by_type.setdefault(t, {"gold": 0, "pred": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0})

    for p in pred:
        pt = str(p.get("type", "") or "unknown")
        bt(pt)["pred"] += 1
    r: dict[str, Any] = {
        "is_negative": False, "neg_fp": 0, "gold": len(gold), "pred": len(pred),
        "matched": 0, "type_ok": 0, "stem_ok": 0, "choice_gold": 0, "opts_ok": 0,
        "comp_gold": 0, "comp_sub_ok": 0, "code_gold": 0, "code_ok": 0,
        "ans_gold": 0, "ans_ok": 0, "ans_sim_sum": 0.0, "noans_gold": 0,
        "halluc_cnt": 0, "by_type": by_type,
    }
    for g in gold:
        gt = g.get("type", "unknown")
        bt(gt)["gold"] += 1
        if gt in ("single_choice", "multi_choice"):
            r["choice_gold"] += 1
        elif gt == "composite":
            r["comp_gold"] += 1
        elif gt == "coding":
            r["code_gold"] += 1
        g_ans = _norm_ans_for_type(gt, g.get("answer", ""))
        if g_ans:
            r["ans_gold"] += 1
            bt(gt)["ans_gold"] += 1
        else:
            r["noans_gold"] += 1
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
            r["matched"] += 1
            bt(gt)["matched"] += 1
            pt = str(p.get("type", "") or "")
            if pt == gt:
                r["type_ok"] += 1
            if best_s >= 0.95:
                r["stem_ok"] += 1
            if gt in ("single_choice", "multi_choice"):
                go = g.get("options", {}) or {}
                po = p.get("options", {}) or {}
                if go and all(norm(go.get(k)) == norm(po.get(k)) for k in go):
                    r["opts_ok"] += 1
            if gt == "composite":
                gsubs = g.get("sub_questions", []) or []
                psubs = p.get("sub_questions", []) or []
                if len(psubs) == len(gsubs) and all(
                    sim(gs.get("stem", ""), ps.get("stem", "")) >= 0.75
                    for gs, ps in zip(gsubs, psubs)
                ):
                    r["comp_sub_ok"] += 1
            if gt == "coding":
                if ("```" in str(g.get("stem", ""))) == ("```" in str(p.get("stem", ""))) and best_s >= 0.85:
                    r["code_ok"] += 1
            p_ans = _norm_ans_for_type(gt, p.get("answer", ""))
            if g_ans:
                if gt in ("single_choice", "multi_choice", "true_false"):
                    ok = int(g_ans == p_ans)
                    a_sim = 1.0 if ok else 0.0
                else:
                    a_sim = sim(g_ans, p_ans)
                    ok = int(a_sim >= 0.80)
                r["ans_ok"] += ok
                bt(gt)["ans_ok"] += ok
                r["ans_sim_sum"] += a_sim
            else:
                if p_ans:
                    r["halluc_cnt"] += 1
    return r


def summarize_details(res: list[dict[str, Any]], label: str, total_sec: float) -> dict[str, Any]:
    n = len(res)
    pos = [r for r in res if not r["is_negative"]]
    neg = [r for r in res if r["is_negative"]]
    g = sum(r["gold"] for r in pos)
    p = sum(r["pred"] for r in pos)
    m = sum(r["matched"] for r in pos)
    rec = m / max(g, 1)
    prec = m / max(p, 1)
    f1 = 2 * rec * prec / max(rec + prec, 1e-9)
    ag = sum(r["ans_gold"] for r in pos)
    ao = sum(r["ans_ok"] for r in pos)
    asim = sum(r["ans_sim_sum"] for r in pos)
    noag = sum(r["noans_gold"] for r in pos)
    hall = sum(r["halluc_cnt"] for r in pos)
    cg = sum(r["choice_gold"] for r in pos)
    compg = sum(r["comp_gold"] for r in pos)
    codeg = sum(r["code_gold"] for r in pos)
    j_strict = sum(int(r.get("strict_json_ok", r.get("json_ok", True))) for r in res)
    j_ok = sum(int(r.get("json_ok", True)) for r in res)
    return {
        "label": label, "docs": n, "pos_docs": len(pos), "neg_docs": len(neg),
        "gold_q": g, "pred_q": p, "matched_q": m,
        "recall": round(rec, 4), "precision": round(prec, 4), "f1": round(f1, 4),
        "type_acc": round(sum(r["type_ok"] for r in pos) / max(m, 1), 4),
        "stem_exact": round(sum(r["stem_ok"] for r in pos) / max(g, 1), 4),
        "opts_exact": round(sum(r["opts_ok"] for r in pos) / max(cg, 1), 4) if cg else None,
        "comp_sub_ok": round(sum(r["comp_sub_ok"] for r in pos) / max(compg, 1), 4) if compg else None,
        "code_ok": round(sum(r["code_ok"] for r in pos) / max(codeg, 1), 4) if codeg else None,
        "ans_acc": round(ao / max(ag, 1), 4) if ag else None,
        "ans_avg_sim": round(asim / max(ag, 1), 4) if ag else None,
        "halluc_rate": round(hall / max(noag, 1), 4) if noag else None,
        "neg_fpr": round(sum(r["neg_fp"] for r in neg) / max(len(neg), 1), 4) if neg else None,
        "strict_json_rate": round(j_strict / max(n, 1), 4),
        "json_valid_rate": round(j_ok / max(n, 1), 4),
        "total_sec": round(total_sec, 2),
        "sec_per_doc": round(total_sec / max(n, 1), 2),
    }


def evaluate_output(raw: str, gold: Any, has_gold: bool, label: str, elapsed: float) -> dict[str, Any]:
    arr, level, strict_ok, json_ok = parse_tolerant_json(raw)
    out: dict[str, Any] = {
        "repair_level": level,
        "strict_json_ok": strict_ok,
        "json_ok": json_ok,
        "repaired_by_tolerant": bool((not strict_ok) and json_ok),
        "pred_q": len(arr),
        "output_chars": len(raw or ""),
        "output_head": (raw or "")[:200],
    }
    if has_gold and isinstance(gold, list) and len(gold) > 0:
        sc = score_doc(gold, arr)
        sc["strict_json_ok"] = strict_ok
        sc["json_ok"] = json_ok
        s = summarize_details([sc], label, elapsed)
        for k in ("gold_q", "matched_q", "recall", "precision", "f1", "type_acc", "stem_exact",
                  "opts_exact", "comp_sub_ok", "code_ok", "ans_acc", "ans_avg_sim", "halluc_rate"):
            out[k] = s.get(k)
    else:
        out.update({
            "gold_q": None, "matched_q": None, "recall": None, "precision": None, "f1": None,
            "type_acc": None, "stem_exact": None, "opts_exact": None, "comp_sub_ok": None,
            "code_ok": None, "ans_acc": None, "ans_avg_sim": None, "halluc_rate": None,
        })
    return out


# ----------------------------------------------------------------------------
# JSONL / SYSTEM_PROMPT / PDF 案例准备
# ----------------------------------------------------------------------------
def load_gold_row(split: str, idx: int) -> Any:
    """按行号读取 v2/ds/test_*.jsonl 的行；返回 dict(user_text, gold_text, gold_list)。"""
    path = V2_DS / f"{split}.jsonl"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        n = -1
        for line in f:
            if not line.strip():
                continue
            n += 1
            if n != idx:
                continue
            try:
                row = json.loads(line)
            except Exception:
                return None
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
            try:
                gold_list = json.loads(gold_text)
            except Exception:
                gold_list = None
            return {"user_text": user_text, "gold_text": gold_text, "gold_list": gold_list}
    return None


def load_system_prompt() -> Any:
    """优先从 v3 训练数据首条 system message 读取 SYSTEM_PROMPT，保证与训练/评测提示词一致。"""
    for p in (V3_ROOT / "ds" / "v3_sft_patch.jsonl", V3_ROOT / "ds" / "v3_grpo_pool.jsonl", V2_ROOT / "ds" / "train.jsonl"):
        if not p.exists():
            continue
        try:
            with open(p, "r", encoding="utf-8-sig", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    msgs = row.get("messages") if isinstance(row, dict) else None
                    if isinstance(msgs, list):
                        for m in msgs:
                            if isinstance(m, dict) and m.get("role") == "system" and m.get("content"):
                                return m.get("content")
                    break
        except Exception as e:  # noqa: BLE001
            warn(f"从 {p} 读取 SYSTEM_PROMPT 失败: {e}")
    # 兜底：尝试从 v2/scripts/gen_v2.py 导入
    try:
        if str(V2_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(V2_ROOT / "scripts"))
        from gen_v2 import SYSTEM_PROMPT  # type: ignore

        return SYSTEM_PROMPT
    except Exception as e:  # noqa: BLE001
        warn(f"从 gen_v2 导入 SYSTEM_PROMPT 失败: {e}")
    return None


def extract_pdf_text(pdf_path: Path) -> tuple[str, str, str]:
    """返回 (text, source_name, error)。优先 pdftotext -layout，其次 PyMuPDF/pypdf。"""
    if not pdf_path.exists():
        return "", "", f"PDF 不存在: {pdf_path}"
    exe = shutil.which("pdftotext") or "pdftotext"
    last_err = ""
    for args in (["-layout", "-enc", "UTF-8", str(pdf_path), "-"], ["-enc", "UTF-8", str(pdf_path), "-"]):
        try:
            r = subprocess.run([exe] + args, capture_output=True, timeout=180)
            if r.returncode == 0:
                txt = r.stdout.decode("utf-8", errors="replace").strip()
                if txt:
                    return txt, "pdftotext" + ("-layout" if args[0] == "-layout" else ""), ""
                last_err = "pdftotext 输出为空"
            else:
                last_err = f"pdftotext rc={r.returncode}: {r.stderr.decode('utf-8', errors='replace')[:200]}"
        except Exception as e:  # noqa: BLE001
            last_err = f"pdftotext 异常: {e}"
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        txt = "\n".join(pg.get_text() for pg in doc).strip()
        if txt:
            return txt, "pymupdf", ""
        last_err = "pymupdf 输出为空"
    except Exception as e:  # noqa: BLE001
        last_err = f"pymupdf 不可用/失败: {e}"
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        txt = "\n".join((pg.extract_text() or "") for pg in reader.pages).strip()
        if txt:
            return txt, "pypdf", ""
        last_err = "pypdf 输出为空"
    except Exception as e:  # noqa: BLE001
        last_err = f"pypdf 不可用/失败: {e}"
    return "", "", last_err or "PDF 文本提取失败"


def _coerce_gold_list(obj: Any) -> Any:
    if isinstance(obj, list):
        if all(isinstance(x, dict) for x in obj) and (not obj or any(("stem" in x or "type" in x or "answer" in x) for x in obj)):
            return obj
        return None
    if isinstance(obj, dict):
        for k in ("gold", "questions", "items", "data", "results", "questions_list", "gold_list", "list"):
            if isinstance(obj.get(k), list):
                g = _coerce_gold_list(obj[k])
                if g is not None:
                    return g
        # 形如 {"0": {...}, "1": {...}} 的索引字典
        vals = list(obj.values())
        if vals and all(isinstance(v, dict) for v in vals) and any("stem" in v or "type" in v for v in vals):
            out = []
            for k in sorted(obj.keys(), key=lambda x: (len(str(x)), str(x))):
                out.append(obj[k])
            return out
    return None


def load_backend_gold(pdf_path: Path) -> tuple[Any, str]:
    """尝试从 PDF 同目录的 sidecar JSON（{stem}.json / {stem}.gold.json / gold/{stem}.json / gold.json 等）读取 gold。"""
    if not pdf_path.exists():
        return None, ""
    stem = pdf_path.stem
    stem_norm = re.sub(r"[^a-z0-9]+", "", stem.lower())
    name_cands = [
        f"{stem}.json", f"{stem}.gold.json", f"{stem}_gold.json",
        f"{stem}.expected.json", f"{stem}_expected.json", f"gold_{stem}.json",
        f"{stem}.gold.txt", f"{stem}_gold.txt",
    ]
    dirs = [pdf_path.parent, pdf_path.parent / "gold", pdf_path.parent / "gold_json", pdf_path.parent / "expected", pdf_path.parent / "json"]
    for d in dirs:
        if not d.exists():
            continue
        for nm in name_cands:
            p = d / nm
            if not p.exists() or not p.is_file():
                continue
            try:
                obj = json.loads(p.read_text(encoding="utf-8-sig", errors="replace"))
                gold = _coerce_gold_list(obj)
                if gold is not None:
                    return gold, str(p)
            except Exception:
                continue

    def _name_matches(v: Any) -> bool:
        s = str(v or "").strip()
        if not s:
            return False
        base = Path(s).name.lower()
        sn = re.sub(r"[^a-z0-9]+", "", Path(s).stem.lower())
        return base == pdf_path.name.lower() or sn == stem_norm

    def _search(obj: Any, depth: int = 0) -> Any:
        if depth > 6:
            return None
        if isinstance(obj, dict):
            for k, v in obj.items():
                if _name_matches(k) or str(k) == stem:
                    g = _coerce_gold_list(v)
                    if g is not None:
                        return g
            for k, v in obj.items():
                if isinstance(v, dict):
                    fn = v.get("file") or v.get("name") or v.get("pdf") or v.get("filename") or v.get("doc") or v.get("id")
                    if _name_matches(fn):
                        for gk in ("gold", "questions", "items", "answers", "expected", "label", "content", "data"):
                            if gk in v:
                                g = _coerce_gold_list(v[gk])
                                if g is not None:
                                    return g
                        g = _coerce_gold_list(v)
                        if g is not None:
                            return g
                if isinstance(v, (dict, list)):
                    g = _search(v, depth + 1)
                    if g is not None:
                        return g
        elif isinstance(obj, list):
            for it in obj:
                if isinstance(it, dict):
                    fn = it.get("file") or it.get("name") or it.get("pdf") or it.get("filename") or it.get("doc") or it.get("id")
                    if _name_matches(fn):
                        for gk in ("gold", "questions", "items", "answers", "expected", "label", "content", "data"):
                            if gk in it:
                                g = _coerce_gold_list(it[gk])
                                if g is not None:
                                    return g
                        g = _coerce_gold_list(it)
                        if g is not None:
                            return g
                    g = _search(it, depth + 1)
                    if g is not None:
                        return g
        return None

    # 扫描同目录及一级子目录中的 JSON 清单（限制文件大小）
    json_files: list[Path] = []
    for d in [pdf_path.parent] + [x for x in dirs[1:] if x.exists()]:
        try:
            json_files.extend(sorted(d.glob("*.json")))
        except Exception:
            pass
    seen_p: set[str] = set()
    for p in json_files:
        sp_set = str(p)
        if sp_set in seen_p:
            continue
        seen_p.add(sp_set)
        try:
            if p.stat().st_size > 8 * 1024 * 1024:
                continue
            obj = json.loads(p.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception:
            continue
        g = _search(obj)
        if g is not None:
            return g, str(p)
    return None, ""


def prepare_cases() -> list[dict[str, Any]]:
    prepared = []
    for case in PDF_CASES:
        info = dict(case)
        err = ""
        input_text = ""
        input_source = ""
        gold = None
        has_gold = False
        if case.get("split") is not None:
            row = load_gold_row(str(case["split"]), int(case.get("idx") or 0))
            if row is not None:
                input_text = row["user_text"]
                input_source = f"jsonl:{case['split']}#{case.get('idx')}"
                gl = row.get("gold_list")
                if isinstance(gl, list) and len(gl) > 0:
                    gold = gl
                    has_gold = True
            if not input_text:
                txt, src, e = extract_pdf_text(case["pdf"])
                if txt:
                    input_text, input_source = txt, f"pdf:{src}"
                else:
                    err = e
        else:
            txt, src, e = extract_pdf_text(case["pdf"])
            if txt:
                input_text, input_source = txt, f"pdf:{src}"
            else:
                err = e
            gold, gsrc = load_backend_gold(case["pdf"])
            if gold is not None and len(gold) > 0:
                has_gold = True
                info["gold_source"] = gsrc
        info.update({
            "input_text": input_text,
            "input_source": input_source,
            "input_chars": len(input_text),
            "gold": gold if has_gold else None,
            "gold_available": bool(has_gold),
            "gold_q": len(gold) if has_gold and isinstance(gold, list) else None,
            "prepare_error": err,
        })
        prepared.append(info)
    return prepared


# ----------------------------------------------------------------------------
# 内存 / 显存采样
# ----------------------------------------------------------------------------
def _rss_mb(pid: int) -> Any:
    try:
        import psutil  # type: ignore

        try:
            p = psutil.Process(pid)
            total = p.memory_info().rss
            for ch in p.children(recursive=True):
                try:
                    total += ch.memory_info().rss
                except Exception:
                    pass
            return total / 1048576.0
        except Exception:
            return None
    except ImportError:
        pass
    if os.name == "nt":
        try:
            import ctypes.wintypes as wt

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            PROCESS_VM_READ = 0x0010
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid))
            if not h:
                return None

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            ok = psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
            kernel32.CloseHandle(h)
            if ok:
                return max(pmc.WorkingSetSize, pmc.PeakWorkingSetSize) / 1048576.0
        except Exception:
            return None
    else:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return float(line.split()[1]) / 1024.0
        except Exception:
            return None
    return None


def gpu_mem_used_mb() -> Any:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, errors="replace",
        )
        if r.returncode != 0:
            return None
        vals = []
        for line in r.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                vals.append(float(line.split(",")[0].strip()))
            except Exception:
                pass
        return sum(vals) if vals else None
    except Exception:
        return None


class MemSampler(threading.Thread):
    def __init__(self, pid: int, baseline_vram_mb: Any, interval: float = 0.35):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self._stop_evt = threading.Event()
        self.baseline_vram_mb = baseline_vram_mb
        self.peak_rss_mb = 0.0
        self.peak_vram_mb: Any = None
        self.samples = 0

    def sample(self) -> None:
        rss = _rss_mb(self.pid)
        if rss is not None:
            self.peak_rss_mb = max(self.peak_rss_mb, rss)
        g = gpu_mem_used_mb()
        if g is not None:
            self.peak_vram_mb = g if self.peak_vram_mb is None else max(self.peak_vram_mb, g)
        self.samples += 1

    def run(self) -> None:
        self.sample()
        while not self._stop_evt.wait(self.interval):
            self.sample()

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=2.0)

    def result(self) -> dict[str, Any]:
        base = self.baseline_vram_mb
        peak = self.peak_vram_mb
        delta = None
        if isinstance(base, (int, float)) and isinstance(peak, (int, float)):
            delta = round(max(0.0, float(peak) - float(base)), 1)
        return {
            "peak_rss_mb": round(self.peak_rss_mb, 1) if self.peak_rss_mb else None,
            "peak_vram_mb": round(float(peak), 1) if isinstance(peak, (int, float)) else None,
            "baseline_vram_mb": round(float(base), 1) if isinstance(base, (int, float)) else None,
            "peak_vram_delta_mb": delta,
            "samples": self.samples,
        }


# ----------------------------------------------------------------------------
# llama-bench
# ----------------------------------------------------------------------------
def _to_float_or_none(v: Any) -> Any:
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def _to_int_or_none(v: Any) -> Any:
    if v is None:
        return None
    try:
        return int(round(float(v)))
    except Exception:
        return None


def _parse_llama_bench_output(stdout: str) -> Any:
    s = (stdout or "").strip()
    if not s:
        return None
    cands = [s]
    if "[" in s and "]" in s:
        cands.append(s[s.find("[") : s.rfind("]") + 1])
    for cand in cands:
        try:
            obj = json.loads(cand)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            pass
    # 回退：解析 llama-bench 默认 Markdown 表格
    lines = [ln.strip() for ln in s.splitlines() if ln.strip().startswith("|")]
    if len(lines) >= 3:
        headers = [h.strip().lower() for h in lines[0].strip("|").split("|")]
        out = []
        for ln in lines[2:]:
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) != len(headers):
                continue
            row: dict[str, Any] = {}
            for h, cell in zip(headers, cells):
                if h == "test":
                    row["test"] = cell
                elif h in ("n_prompt", "n_gen", "n_threads", "ngl"):
                    iv = _to_int_or_none(cell)
                    row["n_prompt" if h == "n_prompt" else h] = iv
                elif "t/s" in h or h in ("avg_ts", "tokens/s", "tokens_per_second"):
                    parts = cell.split("±")
                    row["avg_ts"] = _to_float_or_none(re.sub(r"[^0-9eE.+\-]", "", parts[0]))
                    if len(parts) > 1:
                        row["std_ts"] = _to_float_or_none(re.sub(r"[^0-9eE.+\-]", "", parts[1]))
                elif h in ("model", "backend", "size", "params"):
                    row[h] = cell
            if "test" in row:
                out.append(row)
        if out:
            return out
    return None


def _normalize_bench_row(row: dict[str, Any], cfg: dict[str, Any], model_path: Path) -> dict[str, Any]:
    test = row.get("test")
    n_prompt = _to_int_or_none(row.get("n_prompt"))
    n_gen = _to_int_or_none(row.get("n_gen"))
    test_s = str(test) if test is not None else None
    if not test_s:
        if n_prompt and not n_gen:
            test_s = f"pp{n_prompt}"
        elif n_gen and not n_prompt:
            test_s = f"tg{n_gen}"
        elif n_prompt and n_gen:
            test_s = f"pp{n_prompt}+tg{n_gen}"
    if n_prompt is None and test_s:
        m = re.match(r"pp(\d+)", test_s)
        if m:
            n_prompt = int(m.group(1))
    if n_gen is None and test_s:
        m = re.match(r"tg(\d+)", test_s)
        if m:
            n_gen = int(m.group(1))
    if n_prompt is None:
        n_prompt = 0
    if n_gen is None:
        n_gen = 0
    avg_ts = _to_float_or_none(row.get("avg_ts"))
    std_ts = _to_float_or_none(row.get("std_ts"))
    avg_ns = _to_float_or_none(row.get("avg_ns"))
    std_ns = _to_float_or_none(row.get("std_ns"))
    n_threads = _to_int_or_none(row.get("n_threads"))
    return {
        "quant": cfg["quant"],
        "device": cfg["device"],
        "ngl": cfg["ngl"],
        "threads": n_threads if n_threads is not None else cfg.get("threads"),
        "model": str(model_path),
        "test": test_s,
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "avg_ts": round(avg_ts, 2) if avg_ts is not None else None,
        "std_ts": round(std_ts, 2) if std_ts is not None else None,
        "avg_ns": round(avg_ns, 1) if avg_ns is not None else None,
        "std_ns": round(std_ns, 1) if std_ns is not None else None,
        "raw": row,
    }


def run_bench_matrix(timeout: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    mem_entries: list[dict[str, Any]] = []
    if not LLAMA_BENCH.exists():
        msg = f"未找到 llama-bench.exe: {LLAMA_BENCH}"
        warn(msg)
        ERRORS.append({"stage": "llama-bench", "error": msg})
        return entries, mem_entries
    for cfg in BENCH_MATRIX:
        quant = cfg["quant"]
        model = GGUF_MAP.get(quant)
        if model is None or not model.exists():
            msg = f"GGUF 不存在，跳过 llama-bench: {model}"
            warn(msg)
            ERRORS.append({"stage": "llama-bench", "quant": quant, "device": cfg["device"], "error": msg})
            continue
        pp = "512,2048" if "pp2048" in cfg["tests"] else "512"
        tg = "128,512" if "tg512" in cfg["tests"] else "128"
        cmd = [
            str(LLAMA_BENCH), "-m", str(model), "-ngl", str(cfg["ngl"]),
            "-p", pp, "-n", tg, "-o", "json",
        ]
        if cfg.get("threads") is not None:
            cmd += ["-t", str(cfg["threads"])]
        log(f"[llama-bench] {quant} | {cfg['device']} | ngl={cfg['ngl']} | pp={pp} tg={tg}")
        baseline_vram = gpu_mem_used_mb()
        t0 = time.time()
        stdout = stderr = ""
        rc = None
        timed_out = False
        proc = None
        sampler = None
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", creationflags=_creationflags(),
            )
            sampler = MemSampler(proc.pid, baseline_vram)
            sampler.start()
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    stdout, stderr = proc.communicate(timeout=15)
                except Exception:
                    pass
                rc = proc.returncode if proc is not None else None
        except Exception as e:  # noqa: BLE001
            msg = f"llama-bench 启动/执行失败: {e}"
            warn(msg)
            ERRORS.append({"stage": "llama-bench", "quant": quant, "device": cfg["device"], "error": msg})
            if sampler is not None:
                sampler.stop()
            continue
        elapsed = time.time() - t0
        if sampler is not None:
            sampler.stop()
            mem = sampler.result()
        else:
            mem = {"peak_rss_mb": None, "peak_vram_mb": None, "baseline_vram_mb": None, "peak_vram_delta_mb": None, "samples": 0}
        mem_entry = {
            "quant": quant, "device": cfg["device"], "ngl": cfg["ngl"], "threads": cfg.get("threads"),
            "phase": "llama-bench", "command": subprocess.list2cmdline(cmd),
            "elapsed_sec": round(elapsed, 2), **mem,
        }
        mem_entries.append(mem_entry)
        if timed_out:
            msg = f"llama-bench 超时（>{timeout:.0f}s）: {quant}/{cfg['device']}"
            warn(msg)
            ERRORS.append({"stage": "llama-bench", "quant": quant, "device": cfg["device"], "error": msg})
            log(stdout[-800:] if stdout else "")
            continue
        if rc != 0:
            msg = f"llama-bench rc={rc}: {stderr[-400:] if stderr else ''}"
            warn(msg)
            ERRORS.append({"stage": "llama-bench", "quant": quant, "device": cfg["device"], "error": msg})
            continue
        rows = _parse_llama_bench_output(stdout)
        if rows is None:
            # 部分版本对 -o json 不可用：去掉输出格式参数重试默认表格输出
            cmd2 = [c for c in cmd if c not in ("-o", "json")]
            try:
                log("[llama-bench] -o json 输出解析失败，回退默认表格输出重试 ...")
                r2 = subprocess.run(cmd2, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
                rows = _parse_llama_bench_output((r2.stdout or "") + "\n" + (r2.stderr or ""))
            except Exception as e:  # noqa: BLE001
                warn(f"llama-bench 回退重试失败: {e}")
        if not rows:
            msg = f"llama-bench 输出无法解析: {quant}/{cfg['device']}"
            warn(msg)
            ERRORS.append({"stage": "llama-bench", "quant": quant, "device": cfg["device"], "error": msg,
                           "stdout_head": (stdout or "")[:500], "stderr_head": (stderr or "")[:300]})
            continue
        norm_rows = [_normalize_bench_row(r, cfg, model) for r in rows]
        # 只保留本配置要求的测试类型
        want = set(cfg["tests"])
        norm_rows = [r for r in norm_rows if r.get("test") in want] or norm_rows
        entries.extend(norm_rows)
        mem_entry["elapsed_sec"] = round(elapsed, 2)
        for r in norm_rows:
            log(f"    {r['test']:>6s}: avg_ts={r['avg_ts']} std_ts={r['std_ts']} | peak_rss={mem.get('peak_rss_mb')}MB peak_vram={mem.get('peak_vram_mb')}MB")
    return entries, mem_entries


# ----------------------------------------------------------------------------
# llama.exe serve
# ----------------------------------------------------------------------------
def probe_llama_serve() -> dict[str, Any]:
    info: dict[str, Any] = {
        "ok": False, "error": None, "returncode": None, "supports_reasoning_budget": False,
        "help_head": "", "llama_exe": str(LLAMA_EXE),
    }
    if not LLAMA_EXE.exists():
        info["error"] = f"未找到 llama.exe: {LLAMA_EXE}"
        return info
    try:
        r = subprocess.run(
            [str(LLAMA_EXE), "serve", "--help"], capture_output=True, timeout=40,
            text=True, encoding="utf-8", errors="replace",
        )
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        info["returncode"] = r.returncode
        info["help_head"] = out[:1500]
        info["supports_reasoning_budget"] = "--reasoning-budget" in out
        has_serve_flags = ("--port" in out and "--host" in out and "--model" in out)
        info["ok"] = bool(has_serve_flags and (r.returncode == 0 or "serve" in out.lower()))
        if not info["ok"]:
            info["error"] = f"`llama.exe serve --help` 探测失败（rc={r.returncode}，flags_found={has_serve_flags}）"
    except Exception as e:  # noqa: BLE001
        info["error"] = f"`llama.exe serve --help` 异常: {e}"
    return info


def _http_get_status(url: str, timeout: float = 3.0) -> tuple[Any, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(200).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def _stop_llama_service() -> None:
    """停掉 llama.exe serve 在后台拉起的 router service，防止残留或串模型。"""
    try:
        subprocess.run(
            [str(LLAMA_EXE), "service", "stop"],
            capture_output=True, timeout=20,
            text=True, encoding="utf-8", errors="replace",
            creationflags=_creationflags(),
        )
    except Exception:
        pass


def _models_ready(base_url: str, model_name: str) -> bool:
    try:
        st, body = _http_get_status(base_url + "/v1/models", timeout=3.0)
        if st != 200:
            return False
        req = urllib.request.Request(base_url + "/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            obj = json.loads(resp.read().decode("utf-8", "replace"))
        for item in (obj.get("data") or []):
            mid = str(item.get("id") or "")
            if mid == model_name or model_name in mid:
                return True
        return False
    except Exception:
        return False


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout: float, model_name: str = "") -> tuple[bool, str]:
    t0 = time.time()
    last = ""
    while time.time() - t0 < timeout:
        rc = proc.poll()
        if rc is not None:
            return False, f"llama.exe serve 提前退出（rc={rc}）"
        st, body = _http_get_status(base_url + "/health", timeout=3.0)
        if st == 200:
            if not model_name or _models_ready(base_url, model_name):
                return True, f"服务就绪，用时 {time.time() - t0:.1f}s"
            last = f"health=200 but model '{model_name}' not ready yet"
        else:
            last = f"status={st} {body[:80]}"
        time.sleep(0.8)
    return False, f"等待服务就绪超时（{timeout:.0f}s，最后状态: {last}）"


def _http_json_post(url: str, payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", "replace")[:600]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code}: {body}") from None
    elapsed = time.time() - t0
    return json.loads(txt), elapsed


def count_prompt_tokens(base_url: str, text: str) -> Any:
    if not text:
        return None
    try:
        obj, _ = _http_json_post(base_url + "/tokenize", {"content": text, "add_special": False}, timeout=60.0)
        toks = obj.get("tokens") if isinstance(obj, dict) else None
        if isinstance(toks, list):
            return len(toks)
    except Exception:
        pass
    return None


def call_chat(base_url: str, system_prompt: str, user_text: str, max_tokens: int, timeout: float, model_name: str = "ke-parser-v3") -> tuple[str, dict[str, Any], Any, float]:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_text})
    payload = {
        "model": model_name, "messages": msgs,
        "temperature": 0.0, "top_p": 1.0, "max_tokens": int(max_tokens), "stream": False,
    }
    obj, elapsed = _http_json_post(base_url + "/v1/chat/completions", payload, timeout=timeout)
    usage = obj.get("usage") or {} if isinstance(obj, dict) else {}
    choices = obj.get("choices") or [] if isinstance(obj, dict) else []
    content = ""
    finish = None
    if choices:
        c0 = choices[0] or {}
        finish = c0.get("finish_reason")
        msg = c0.get("message") or {}
        content = msg.get("content") or ""
        if not content and isinstance(c0.get("text"), str):
            content = c0["text"]
    return content, usage, finish, elapsed


def _terminate_process(proc: Any, timeout: float = 10.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
    except Exception:
        pass


def _error_pdf_row(cfg: dict[str, Any], case: dict[str, Any], err: str) -> dict[str, Any]:
    return {
        "quant": cfg["quant"], "device": cfg["device"], "ngl": cfg["ngl"], "threads": cfg.get("threads"),
        "pdf_id": case.get("id"), "name": case.get("name"), "pdf_path": str(case.get("pdf")),
        "input_source": case.get("input_source"), "input_chars": case.get("input_chars"),
        "has_gold": bool(case.get("gold_available")), "gold_q": case.get("gold_q"),
        "pred_q": None, "matched_q": None, "recall": None, "precision": None, "f1": None,
        "type_acc": None, "stem_exact": None, "opts_exact": None, "comp_sub_ok": None,
        "code_ok": None, "ans_acc": None, "ans_avg_sim": None, "halluc_rate": None,
        "strict_json_ok": None, "json_ok": None, "repair_level": None, "repaired_by_tolerant": None,
        "latency_sec": None, "prompt_tokens": None, "output_tokens": None, "output_chars": None,
        "finish_reason": None, "error": err,
    }


def run_server_matrix(
    prepared: list[dict[str, Any]],
    system_prompt: str,
    port: int,
    max_tokens_cap: int,
    server_timeout: float,
    probe: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases_by_id = {c["id"]: c for c in prepared}
    rows: list[dict[str, Any]] = []
    server_memory: list[dict[str, Any]] = []
    base_url = f"http://127.0.0.1:{port}"
    supports_rb = bool(probe.get("supports_reasoning_budget"))
    if not supports_rb:
        warn("`llama.exe serve --help` 未显示 --reasoning-budget，实测时将省略该参数（请检查 llama.cpp 版本）")

    for cfg in SERVER_MATRIX:
        quant = cfg["quant"]
        device = cfg["device"]
        log_path = LOGS_DIR / f"llama_serve_{quant}_{device}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        model = GGUF_MAP.get(quant)
        cmd = [
            str(LLAMA_EXE), "serve",
            "--model", str(model) if model is not None else "<missing>",
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(CTX_SIZE), "-ngl", str(cfg["ngl"]), "-t", str(cfg["threads"]),
        ]
        if supports_rb:
            cmd += ["--reasoning-budget", "0"]
        log(f"[llama.exe serve] {quant} | {device} | ngl={cfg['ngl']} | threads={cfg['threads']} | pdfs={cfg['pdf_ids']} -> {log_path.name}")
        if model is None or not model.exists():
            msg = f"GGUF 不存在，跳过 server 配置: {model}"
            warn(msg)
            ERRORS.append({"stage": "llama-serve", "quant": quant, "device": device, "error": msg})
            try:
                log_path.write_text(f"CMD: {subprocess.list2cmdline(cmd)}\n[SKIP] {msg}\n", encoding="utf-8")
            except Exception:
                pass
            for pid in cfg["pdf_ids"]:
                rows.append(_error_pdf_row(cfg, cases_by_id.get(pid, {"id": pid, "name": pid, "pdf": ""}), msg))
            continue

        logf = open(log_path, "w", encoding="utf-8", errors="replace")
        logf.write(f"CMD: {subprocess.list2cmdline(cmd)}\n")
        logf.write(f"START: {_dt.datetime.now().isoformat(timespec='seconds')}\n")
        logf.flush()
        model_name = model.stem
        _stop_llama_service()
        time.sleep(0.8)
        proc = None
        sampler = None
        ok = False
        msg = ""
        baseline_vram = gpu_mem_used_mb()
        try:
            proc = subprocess.Popen(
                cmd, stdout=logf, stderr=subprocess.STDOUT, creationflags=_creationflags(),
            )
            sampler = MemSampler(proc.pid, baseline_vram)
            sampler.start()
            ok, msg = wait_for_server(base_url, proc, timeout=server_timeout, model_name=model_name)
            logf.write(f"[WAIT] ok={ok} msg={msg}\n")
            logf.flush()
            log(f"    {msg} (model={model_name})")
            if not ok:
                ERRORS.append({"stage": "llama-serve", "quant": quant, "device": device, "error": msg})
                for pid in cfg["pdf_ids"]:
                    case = cases_by_id.get(pid, {"id": pid, "name": pid, "pdf": ""})
                    rows.append(_error_pdf_row(cfg, case, f"服务启动失败: {msg}"))
            else:
                for pid in cfg["pdf_ids"]:
                    case = cases_by_id.get(pid)
                    if case is None:
                        continue
                    pdf_path_str = str(case.get("pdf"))
                    if case.get("prepare_error") and not case.get("input_text"):
                        err = f"输入准备失败: {case.get('prepare_error')}"
                        rows.append(_error_pdf_row(cfg, case, err))
                        ERRORS.append({"stage": "prepare", "pdf_id": pid, "error": err})
                        continue
                    try:
                        est_tokens = count_prompt_tokens(base_url, (system_prompt or "") + "\n" + case.get("input_text", ""))
                        if est_tokens is None:
                            est_tokens = int(len(case.get("input_text", "")) / 2.2) + 128
                        max_new = min(int(max_tokens_cap), max(512, CTX_SIZE - int(est_tokens) - 96))
                        content, usage, finish, gen_elapsed = call_chat(
                            base_url, system_prompt, case.get("input_text", ""), max_new, timeout=3600.0, model_name=model_name,
                        )
                        ev = evaluate_output(content, case.get("gold"), bool(case.get("gold_available")), pid, gen_elapsed)
                        row = {
                            "quant": quant, "device": device, "ngl": cfg["ngl"], "threads": cfg["threads"],
                            "pdf_id": pid, "name": case.get("name"), "pdf_path": pdf_path_str,
                            "input_source": case.get("input_source"), "input_chars": case.get("input_chars"),
                            "has_gold": bool(case.get("gold_available")), "gold_q": case.get("gold_q"),
                            **ev,
                            "latency_sec": round(gen_elapsed, 2),
                            "prompt_tokens": (usage or {}).get("prompt_tokens", est_tokens),
                            "output_tokens": (usage or {}).get("completion_tokens"),
                            "finish_reason": finish,
                            "error": None,
                        }
                        rows.append(row)
                        log(f"    {pid:16s} len={case.get('input_chars')} chars -> {ev.get('pred_q')} q, "
                            f"{ev.get('repair_level')}, {gen_elapsed:.1f}s"
                            + (f", recall={ev.get('recall')}, ans_acc={ev.get('ans_acc')}" if case.get("gold_available") else ""))
                    except Exception as e:  # noqa: BLE001
                        err = f"推理/解析失败: {e}"
                        warn(f"[{quant}/{device}/{pid}] {err}")
                        ERRORS.append({"stage": "llama-serve", "quant": quant, "device": device, "pdf_id": pid, "error": err})
                        rows.append(_error_pdf_row(cfg, case, err))
        except Exception as e:  # noqa: BLE001
            msg = f"llama.exe serve 启动/运行失败: {e}"
            warn(msg)
            ERRORS.append({"stage": "llama-serve", "quant": quant, "device": device, "error": msg})
            for pid in cfg["pdf_ids"]:
                case = cases_by_id.get(pid, {"id": pid, "name": pid, "pdf": ""})
                rows.append(_error_pdf_row(cfg, case, msg))
        finally:
            _terminate_process(proc)
            _stop_llama_service()
            if sampler is not None:
                sampler.stop()
                mem = sampler.result()
            else:
                mem = {"peak_rss_mb": None, "peak_vram_mb": None, "baseline_vram_mb": None, "peak_vram_delta_mb": None, "samples": 0}
            server_memory.append({
                "quant": quant, "device": device, "ngl": cfg["ngl"], "threads": cfg["threads"],
                "phase": "serve", "command": subprocess.list2cmdline(cmd), "startup_ok": ok,
                "pdf_ids": list(cfg["pdf_ids"]), **mem,
            })
            try:
                logf.write(f"END: {_dt.datetime.now().isoformat(timespec='seconds')}\n")
                logf.write(f"MEM: {json.dumps(mem, ensure_ascii=False)}\n")
                logf.flush()
                logf.close()
            except Exception:
                pass
            time.sleep(1.5)
    return rows, server_memory


# ----------------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------------
DEPLOY_COLUMNS = [
    "quant", "device", "ngl", "threads", "test", "n_prompt", "n_gen", "avg_ts", "std_ts",
    "elapsed_sec", "peak_rss_mb", "peak_vram_mb", "peak_vram_delta_mb", "baseline_vram_mb", "samples", "command",
]
PDF_COLUMNS = [
    "quant", "device", "ngl", "threads", "pdf_id", "name", "pdf_path", "input_source", "input_chars",
    "has_gold", "gold_q", "pred_q", "matched_q", "recall", "precision", "f1", "type_acc", "stem_exact",
    "opts_exact", "comp_sub_ok", "code_ok", "ans_acc", "ans_avg_sim", "halluc_rate", "strict_json_ok",
    "json_ok", "repair_level", "repaired_by_tolerant", "latency_sec", "prompt_tokens", "output_tokens",
    "output_chars", "finish_reason", "error",
]


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})


def parse_args(argv: Any = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="bench_gguf_v3.py",
        description="v3 GGUF 量化部署实测：llama-bench 吞吐矩阵 + llama.exe serve 5 份 PDF 实测（纯标准库）。",
        epilog="输出：v3/results/gguf_bench_results.json；v3/results/thesis_charts/gguf_v3_deploy_bench.csv；"
               "v3/results/thesis_charts/gguf_v3_real_pdf_eval.csv；v3/results/logs/llama_serve_{quant}_{device}.log",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--skip-bench", action="store_true", help="跳过 llama-bench 吞吐矩阵（只跑 server 实测时使用）")
    ap.add_argument("--skip-server", action="store_true", help="跳过 llama.exe serve 实测（只跑 llama-bench 时使用）")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"llama.exe serve 监听端口（默认 {DEFAULT_PORT}）")
    ap.add_argument("--max-tokens", type=int, default=6144, help="单次 chat 生成的最大 token 上限（默认 6144，会按 8192 上下文自适应收缩）")
    ap.add_argument("--server-timeout", type=float, default=300.0, help="每次启动 llama.exe serve 等待就绪的超时秒数（默认 300）")
    ap.add_argument("--bench-timeout", type=float, default=1800.0, help="单个 llama-bench 配置的超时秒数（默认 1800）")
    return ap.parse_args(argv)


def main(argv: Any = None) -> int:
    args = parse_args(argv)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    log("=" * 78)
    log("v3 GGUF 量化部署实测（llama-bench + llama.exe serve）")
    log(f"  V3_ROOT = {V3_ROOT}")
    log(f"  BIN_DIR = {BIN_DIR}")
    log(f"  flags: skip_bench={args.skip_bench} skip_server={args.skip_server} port={args.port} max_tokens={args.max_tokens}")
    log("=" * 78)

    log("[1/5] 探测环境与 llama.exe serve 子命令 ...")
    models_meta = {}
    for q, p in GGUF_MAP.items():
        models_meta[q] = {"path": str(p), "exists": p.exists(), "size_bytes": p.stat().st_size if p.exists() else None}
        log(f"    GGUF {q}: {'OK' if p.exists() else 'MISSING'} {p}")
    log(f"    llama-bench.exe: {'OK' if LLAMA_BENCH.exists() else 'MISSING'} {LLAMA_BENCH}")
    log(f"    llama.exe      : {'OK' if LLAMA_EXE.exists() else 'MISSING'} {LLAMA_EXE}")
    probe = probe_llama_serve()
    log(f"    llama.exe serve 探测: ok={probe.get('ok')} supports_reasoning_budget={probe.get('supports_reasoning_budget')} error={probe.get('error')}")
    if probe.get("error"):
        warn(str(probe.get("error")))

    log("[2/5] 读取 SYSTEM_PROMPT 并准备 5 份 PDF / 样本 ...")
    system_prompt = load_system_prompt()
    if not system_prompt:
        warn("未能加载 SYSTEM_PROMPT（将仅发送 user 消息）")
    else:
        log(f"    SYSTEM_PROMPT 长度: {len(system_prompt)} chars")
    prepared = prepare_cases()
    for c in prepared:
        log(f"    - {c['id']:16s} pdf={'OK' if Path(c['pdf']).exists() else 'MISSING'} "
            f"input_source={c.get('input_source') or '—'} input_chars={c.get('input_chars')} "
            f"gold={'OK' if c.get('gold_available') else 'NO'}({c.get('gold_q')}) err={c.get('prepare_error') or '—'}")

    log("[3/5] llama-bench 吞吐矩阵 ...")
    if args.skip_bench:
        log("    [skip] --skip-bench")
        bench_entries: list[dict[str, Any]] = []
        bench_memory: list[dict[str, Any]] = []
        if JSON_OUT.exists():
            try:
                prev = json.loads(JSON_OUT.read_text(encoding="utf-8"))
                bench_entries = prev.get("llama_bench") or []
                bench_memory = prev.get("memory") or []
                log(f"    [reuse] 已保留已有 llama_bench={len(bench_entries)} 条, memory={len(bench_memory)} 条")
            except Exception as e:  # noqa: BLE001
                warn(f"读取已有 llama_bench 失败: {e}")
    else:
        bench_entries, bench_memory = run_bench_matrix(timeout=args.bench_timeout)

    log("[4/5] llama.exe serve 5 份 PDF / 样本实测 ...")
    if args.skip_server:
        log("    [skip] --skip-server")
        pdf_rows: list[dict[str, Any]] = []
        server_memory: list[dict[str, Any]] = []
    elif not probe.get("ok"):
        msg = f"llama.exe serve 不可用，跳过 server 实测: {probe.get('error')}"
        warn(msg)
        ERRORS.append({"stage": "llama-serve", "error": msg})
        pdf_rows, server_memory = [], []
    else:
        pdf_rows, server_memory = run_server_matrix(
            prepared, system_prompt or "", args.port, args.max_tokens, args.server_timeout, probe,
        )

    log("[5/5] 写出 JSON / CSV ...")
    mem_by: dict[Any, dict[str, Any]] = {}
    for m in bench_memory:
        mem_by[(m.get("quant"), m.get("device"))] = m
    deploy_rows: list[dict[str, Any]] = []
    for b in bench_entries:
        m = mem_by.get((b.get("quant"), b.get("device")), {})
        deploy_rows.append({
            **{k: b.get(k) for k in ("quant", "device", "ngl", "threads", "test", "n_prompt", "n_gen", "avg_ts", "std_ts")},
            "elapsed_sec": m.get("elapsed_sec"),
            "peak_rss_mb": m.get("peak_rss_mb"),
            "peak_vram_mb": m.get("peak_vram_mb"),
            "peak_vram_delta_mb": m.get("peak_vram_delta_mb"),
            "baseline_vram_mb": m.get("baseline_vram_mb"),
            "samples": m.get("samples"),
            "command": m.get("command"),
        })

    prepared_meta = [{
        "id": c.get("id"), "name": c.get("name"), "pdf_path": str(c.get("pdf")),
        "split": c.get("split"), "idx": c.get("idx"),
        "input_source": c.get("input_source"), "input_chars": c.get("input_chars"),
        "gold_available": bool(c.get("gold_available")), "gold_q": c.get("gold_q"),
        "gold_source": c.get("gold_source"), "prepare_error": c.get("prepare_error"),
    } for c in prepared]

    results = {
        "meta": {
            "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "script": str(Path(__file__).resolve()),
            "v3_root": str(V3_ROOT), "v2_root": str(V2_ROOT),
            "llama_bin_dir": str(BIN_DIR), "llama_bench": str(LLAMA_BENCH), "llama_exe": str(LLAMA_EXE),
            "gguf_map": {k: str(v) for k, v in GGUF_MAP.items()},
            "port": args.port, "ctx_size": CTX_SIZE,
            "flags": {
                "skip_bench": args.skip_bench, "skip_server": args.skip_server,
                "max_tokens": args.max_tokens, "server_timeout": args.server_timeout, "bench_timeout": args.bench_timeout,
            },
            "serve_probe": probe,
            "system_prompt_chars": len(system_prompt or ""),
            "platform": sys.platform,
            "total_elapsed_sec": round(time.time() - t_start, 1),
        },
        "models": models_meta,
        "bench_configs": BENCH_MATRIX,
        "llama_bench": bench_entries,
        "memory": bench_memory,
        "server_matrix": SERVER_MATRIX,
        "server_memory": server_memory,
        "real_pdf_eval": pdf_rows,
        "prepared_cases": prepared_meta,
        "errors": ERRORS,
        "warnings": WARNINGS,
    }
    try:
        JSON_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        warn(f"写 JSON 失败: {e}")
    write_csv(CSV_BENCH_OUT, DEPLOY_COLUMNS, deploy_rows)
    write_csv(CSV_PDF_OUT, PDF_COLUMNS, pdf_rows)

    log("")
    log("=" * 78)
    log(f"完成：llama_bench {len(bench_entries)} 条，PDF 实测 {len(pdf_rows)} 条，errors={len(ERRORS)}，warnings={len(WARNINGS)}，"
        f"耗时 {time.time() - t_start:.1f}s")
    log(f"  - {JSON_OUT}")
    log(f"  - {CSV_BENCH_OUT}")
    log(f"  - {CSV_PDF_OUT}")
    log(f"  - {LOGS_DIR} / llama_serve_*.log")
    for e in ERRORS[:20]:
        log(f"  [ERROR] {e}")
    log("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
