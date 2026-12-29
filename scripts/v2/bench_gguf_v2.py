#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GGUF 量化模型部署基准 + 真实 PDF 端到端实测脚本（v2）。

功能:
  1. llama-bench.exe 吞吐基准: Q8_0 / Q4_K_M × (GPU -ngl 99, CPU-4T, CPU-8T)
     采集 pp512 / pp2048 / tg128 / tg512 (tok/s)。
  2. llama-server.exe 端到端真实推理 (127.0.0.1:18089):
     - 启动参数: --model <gguf> --host 127.0.0.1 --port 18089 -c 8192 -ngl <99|0> -t <4|8>
       [--reasoning-budget 0]（若 help 支持则加，否则自动省略）
     - 等待 GET /health 返回 200
     - 采样空闲/峰值 GPU 显存 (nvidia-smi) 与进程 RSS (psutil / ctypes / PowerShell)
     - 对 5 份 PDF 实测（qa-fix 3 份 + test_unseen/0000 + test_real_ocr/0000）
     - 四级容错 JSON 解析: L1 strict -> L2 strict=False -> L3 LaTeX escape -> L4 truncated_tail
     - 对带 gold 样本计算 matched / recall / ans_gold / ans_ok / ans_acc
  3. 输出 results/gguf_bench_results.json 与两张 UTF-8-SIG CSV。

用法:
  python bench_gguf_v2.py                  # 全量
  python bench_gguf_v2.py --skip-bench     # 只跑 server 端到端（保留已有 bench）
  python bench_gguf_v2.py --skip-server    # 只跑 llama-bench

仅依赖 Python 标准库；pymupdf / psutil 为可选项（缺失时自动回退）。
"""
from __future__ import annotations

import argparse
import ast
import atexit
import collections
import csv
import ctypes
import difflib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import psutil  # 可选
except Exception:  # pragma: no cover
    psutil = None

# ============================== 路径常量 ==============================

# 跨平台路径约定：
#   KE_LAB_ROOT       实验根目录，其下包含 v2/ 与 v3/ 工作区（默认为仓库根目录）
#   KE_WORKSPACE_ROOT 外部知识引擎工作区根目录（默认 ~/Downloads/knowledge-engine-v10-cognitive-graph-studio）
LAB_ROOT = Path(os.environ.get("KE_LAB_ROOT") or Path(__file__).resolve().parents[2])
WORKSPACE_ROOT = Path(
    os.environ.get("KE_WORKSPACE_ROOT")
    or (Path.home() / "Downloads" / "knowledge-engine-v10-cognitive-graph-studio")
)
V2_ROOT = LAB_ROOT / "v2"
GGUF_DIR = V2_ROOT / "results" / "gguf"
BIN_DIR = V2_ROOT / "tools" / "llama_bin"
DS_DIR = V2_ROOT / "ds"

Q8_PATH = GGUF_DIR / "ke-parser-v2-qwen35-0.8b-Q8_0.gguf"
Q4_PATH = GGUF_DIR / "ke-parser-v2-qwen35-0.8b-Q4_K_M.gguf"

OUT_JSON = V2_ROOT / "results" / "gguf_bench_results.json"
OUT_CSV = V2_ROOT / "results" / "thesis_charts" / "gguf_deploy_bench.csv"
OUT_PDF_CSV = V2_ROOT / "results" / "thesis_charts" / "gguf_real_pdf_eval.csv"
LOG_DIR = V2_ROOT / "results" / "logs"

QA_DIR = WORKSPACE_ROOT / "qa-fix"
BACKEND_ROOT = WORKSPACE_ROOT / "knowledge-engine" / "backend"
BACKEND_PY = BACKEND_ROOT / ".venv" / "Scripts" / "python.exe"

# 让可选的 pymupdf 在极端情况下可从 backend 路径导入（无副作用）
try:
    if str(BACKEND_ROOT) not in sys.path and BACKEND_ROOT.exists():
        sys.path.insert(0, str(BACKEND_ROOT))
except Exception:
    pass

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

GGUF_MAP = {
    "Q8_0": Q8_PATH,
    "Q4_K_M": Q4_PATH,
}

# llama-bench 设备矩阵: (device, ngl, threads)
BENCH_DEVICES = [
    ("GPU", 99, 8),
    ("CPU-4T", 0, 4),
    ("CPU-8T", 0, 8),
]

ALL_SPEC_IDS = [
    "digital",
    "true_double_digital",
    "long_6",
    "unseen_0000",
    "real_ocr_0000",
]

# llama-server 配置矩阵（按需求顺序）
SERVER_CONFIGS = [
    {"quant": "Q8_0", "device": "GPU", "ngl": 99, "threads": 8, "specs": ALL_SPEC_IDS},
    {"quant": "Q4_K_M", "device": "GPU", "ngl": 99, "threads": 8, "specs": ALL_SPEC_IDS},
    {"quant": "Q4_K_M", "device": "CPU-8T", "ngl": 0, "threads": 8, "specs": ["digital", "unseen_0000"]},
    {"quant": "Q8_0", "device": "CPU-8T", "ngl": 0, "threads": 8, "specs": ["digital"]},
]

# ============================== SYSTEM_PROMPT ==============================

BUILTIN_SYSTEM_PROMPT = (
    "你是高精度试卷与学习资料结构化解析器。将输入的文档文本解析为严格合法的 JSON 数组；"
    "若输入为教材正文、技术讲义、实验指导书、README、教学大纲、目录或空白答题卡等非试题内容，必须严格输出空数组 []。\n"
    "每道题必须包含且仅包含以下字段：\n"
    "- no: 整数题号（按出现顺序从 1 递增或沿用原题号）\n"
    '- type: 题型，七选一："single_choice"|"multi_choice"|"true_false"|"fill_blank"|"short_answer"|"composite"|"coding"\n'
    "- stem: 完整题干文本（剔除题号前缀、页眉页脚、页码与答案；代码题保留缩进与代码块）\n"
    '- options: 选择题为 {"A":"...","B":"..."} 映射；非选择题为 {}\n'
    '- sub_questions: 仅 composite（带子问综合大题）为 [{"sub_no":"(1)","stem":"...","answer":"..."}]；其余为 []\n'
    '- answer: 原文标准答案（多选如 "ACD"，判断统一 "对" 或 "错"，无答案必须为 ""，严禁编造）\n'
    '- explanation: 原文解析文本（无解析则为 ""）\n'
    "忽略页眉、页脚、页码、标题、考生须知与分值说明；答案与解析不要混入题干。只输出 JSON，不要输出任何额外文字或 Markdown 代码围栏。"
)


def load_system_prompt() -> tuple[str, str]:
    """从 gen_v2.py 源码 AST 提取 SYSTEM_PROMPT（避免其重依赖 import），失败则用内置副本。"""
    gen_path = V2_ROOT / "scripts" / "gen_v2.py"
    try:
        src = gen_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "SYSTEM_PROMPT":
                        val = ast.literal_eval(node.value)
                        if isinstance(val, str) and val.strip():
                            return val, f"gen_v2.py:{gen_path}"
    except Exception:
        pass
    return BUILTIN_SYSTEM_PROMPT, "builtin"


SYSTEM_PROMPT, SYSTEM_PROMPT_SRC = load_system_prompt()

# ============================== 子进程 / 内存工具 ==============================

_ACTIVE_PROCS: set[subprocess.Popen] = set()
_ACTIVE_PROCS_LOCK = threading.Lock()


def register_proc(proc: subprocess.Popen) -> None:
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)


def unregister_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.discard(proc)


def kill_proc_tree(proc: subprocess.Popen | None) -> None:
    """强制结束子进程（Windows 下 taskkill /F /T 连同子进程树）。"""
    if proc is None:
        return
    pid = getattr(proc, "pid", None)
    try:
        if os.name == "nt" and pid:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                creationflags=CREATE_NO_WINDOW,
            )
        else:
            try:
                proc.terminate()
            except Exception:
                pass
    except Exception:
        pass
    try:
        if proc.poll() is None:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    unregister_proc(proc)


@atexit.register
def _cleanup_all_procs() -> None:
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for p in procs:
        kill_proc_tree(p)


def _win_rss_bytes(pid: int) -> int | None:
    """Windows 下用 ctypes 读取进程 WorkingSetSize（标准库，无需 psutil）。"""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return None
        return int(pmc.WorkingSetSize)
    finally:
        kernel32.CloseHandle(handle)


def get_rss_mb(pid: int | None) -> float | None:
    """读取进程（含 psutil 可见子进程）RSS，单位 MB。"""
    if not pid:
        return None
    if psutil is not None:
        try:
            p = psutil.Process(pid)
            total = int(p.memory_info().rss)
            try:
                for c in p.children(recursive=True):
                    try:
                        total += int(c.memory_info().rss)
                    except Exception:
                        pass
            except Exception:
                pass
            return total / (1024 * 1024)
        except Exception:
            pass
    if os.name == "nt":
        try:
            val = _win_rss_bytes(pid)
            if val:
                return val / (1024 * 1024)
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-Process -Id {int(pid)}).WorkingSet64",
                ],
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=CREATE_NO_WINDOW,
                text=True,
            )
            return float(out.strip()) / (1024 * 1024)
        except Exception:
            pass
    return None


def get_vram_mb() -> float | None:
    """nvidia-smi 查询当前 GPU 已用显存（MB，整卡口径）。"""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
            text=True,
        )
        vals = []
        for line in out.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                vals.append(float(line.split(",")[0].strip()))
            except Exception:
                pass
        return max(vals) if vals else None
    except Exception:
        return None


class MemSampler(threading.Thread):
    """后台每 interval 秒采样一次 GPU 显存与进程 RSS。"""

    def __init__(self, pid: int, interval: float = 0.2):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self.samples: list[tuple[float, float | None, float | None]] = []

    def sample_once(self) -> tuple[float, float | None, float | None]:
        v = get_vram_mb()
        r = get_rss_mb(self.pid)
        t = time.time()
        with self._lock:
            self.samples.append((t, v, r))
        return t, v, r

    def run(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            try:
                self.sample_once()
            except Exception:
                pass
            spent = time.perf_counter() - t0
            self._stop_evt.wait(max(0.0, self.interval - spent))

    def stop(self) -> None:
        self._stop_evt.set()
        try:
            self.join(timeout=5)
        except Exception:
            pass

    def snapshot(self, since_ts: float = 0.0) -> list[tuple[float, float | None, float | None]]:
        with self._lock:
            return [s for s in self.samples if s[0] >= since_ts]


def peak_of(samples: list[tuple[float, float | None, float | None]]) -> tuple[float | None, float | None]:
    vs = [s[1] for s in samples if s[1] is not None]
    rs = [s[2] for s in samples if s[2] is not None]
    return (max(vs) if vs else None, max(rs) if rs else None)


# ============================== 四级容错 JSON 解析 ==============================

_LATEX_FIX_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')


def _strip_fences(raw: str) -> str:
    txt = str(raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()
    return txt


def _salvage_objects(scan: str) -> list[dict[str, Any]]:
    """从（可能截断的）JSON 数组文本中顺序抢救完整的顶层对象。"""
    dec = json.JSONDecoder(strict=False)
    objs: list[dict[str, Any]] = []
    n = len(scan)
    i = 0
    while i < n:
        while i < n and scan[i] in " \t\r\n,":
            i += 1
        if i >= n or scan[i] == "]":
            break
        if scan[i] != "{":
            j = scan.find("{", i + 1)
            if j < 0:
                break
            i = j
        try:
            obj, end = dec.raw_decode(scan, i)
        except Exception:
            break
        if isinstance(obj, dict):
            objs.append(obj)
        i = end
    return objs


def parse_json_four_level(raw: str) -> tuple[list[dict[str, Any]], int, str, bool]:
    """四级容错 JSON 解析。

    返回 (arr, repair_level, repair_level_name, json_ok)
      L1: 严格 json.loads
      L2: json.loads(..., strict=False)（容忍裸控制字符）
      L3: 修复未转义 LaTeX 反斜杠后解析
      L4: truncated_tail（输出被截断，抢救完整的对象）
      level=0 表示彻底失败；json_ok=True 仅当 L1~L3 得到完整合法数组。
    """
    txt = _strip_fences(raw)

    # Level 1: 严格解析
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            arr = [x for x in obj if isinstance(x, dict)]
            return arr, 1, "L1_strict", True
    except Exception:
        pass

    # 提取候选数组文本
    m = re.search(r"\[[\s\S]*\]", txt)
    cand = m.group(0) if m else txt

    # Level 2: 容忍裸控制字符
    try:
        obj = json.loads(cand, strict=False)
        if isinstance(obj, list):
            arr = [x for x in obj if isinstance(x, dict)]
            return arr, 2, "L2_nonstrict", True
    except Exception:
        pass

    # Level 3: 修复未转义的 LaTeX 反斜杠（如 \frac, \lim, \sum 等）
    repaired = _LATEX_FIX_RE.sub(r"\\\\", cand)
    try:
        obj = json.loads(repaired, strict=False)
        if isinstance(obj, list):
            arr = [x for x in obj if isinstance(x, dict)]
            return arr, 3, "L3_latex_escape", True
    except Exception:
        pass

    # Level 4: truncated_tail 抢救完整对象（含清理/LaTeX 修复两个视图）
    start = txt.find("[")
    scan = txt[start + 1 :] if start >= 0 else txt
    best: list[dict[str, Any]] = []
    for view in (scan, _LATEX_FIX_RE.sub(r"\\\\", scan)):
        got = _salvage_objects(view)
        if len(got) > len(best):
            best = got
    if best:
        return best, 4, "L4_truncated_tail", False

    return [], 0, "FAIL", False


# ============================== 打分逻辑（与 eval_v2.py 口径一致） ==============================


def norm_text(s: Any) -> str:
    return re.sub(r"[\W_]+", "", str(s or "")).lower()


def text_sim(x: Any, y: Any) -> float:
    nx, ny = norm_text(x), norm_text(y)
    if not nx and not ny:
        return 1.0
    if not nx or not ny:
        return 0.0
    return difflib.SequenceMatcher(None, nx, ny).ratio()


def norm_answer_for_type(qtype: str, ans: Any) -> str:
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


def score_against_gold(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> dict[str, Any]:
    """与 eval_v2.score_doc 同口径：题干相似度 >= 0.72 记 matched；答案阈值 0.80 / 选择判断精确匹配。"""
    used: set[int] = set()
    matched = 0
    ans_gold = 0
    ans_ok = 0
    for g in gold:
        if not isinstance(g, dict):
            continue
        gt = str(g.get("type", "") or "")
        g_ans = norm_answer_for_type(gt, g.get("answer", ""))
        if g_ans:
            ans_gold += 1

        best_s = 0.0
        best_j: int | None = None
        for j, p in enumerate(pred):
            if j in used or not isinstance(p, dict):
                continue
            s = text_sim(g.get("stem", ""), p.get("stem", ""))
            if s > best_s:
                best_s, best_j = s, j

        if best_j is not None and best_s >= 0.72:
            used.add(best_j)
            matched += 1
            if g_ans:
                p_ans = norm_answer_for_type(gt, pred[best_j].get("answer", ""))
                if gt in ("single_choice", "multi_choice", "true_false"):
                    ok = int(g_ans == p_ans)
                else:
                    ok = int(text_sim(g_ans, p_ans) >= 0.80)
                ans_ok += ok

    gold_n = len(gold)
    return {
        "matched": matched,
        "recall": round(matched / max(gold_n, 1), 4) if gold_n else None,
        "ans_gold": ans_gold,
        "ans_ok": ans_ok,
        "ans_acc": round(ans_ok / ans_gold, 4) if ans_gold else None,
    }


def summarize_pred(p: dict[str, Any]) -> dict[str, str]:
    return {
        "stem": re.sub(r"\s+", " ", str(p.get("stem", "") or "")).strip()[:60],
        "type": str(p.get("type", "") or ""),
        "answer": re.sub(r"\s+", " ", str(p.get("answer", "") or "")).strip()[:60],
    }


# ============================== llama-bench ==============================


def locate_exe(name: str) -> Path | None:
    if not BIN_DIR.exists():
        return None
    hits = sorted(BIN_DIR.rglob(name))
    return hits[0] if hits else None


def file_mb(path: Path) -> float | None:
    try:
        return round(path.stat().st_size / (1024 * 1024), 2)
    except Exception:
        return None


def parse_llama_bench_output(text: str) -> dict[str, dict[str, Any]]:
    """解析 llama-bench -o json 输出（失败则回退到 Markdown/文本表格解析）。"""
    want = {"pp512", "pp2048", "tg128", "tg512"}
    metrics: dict[str, dict[str, Any]] = {}

    idx = text.find("[")
    if idx >= 0:
        try:
            dec = json.JSONDecoder()
            data, _ = dec.raw_decode(text[idx:])
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    try:
                        n_prompt = int(item.get("n_prompt", 0) or 0)
                        n_gen = int(item.get("n_gen", 0) or 0)
                    except Exception:
                        continue
                    ts = item.get("avg_ts")
                    if ts is None:
                        continue
                    key = None
                    if n_prompt > 0 and n_gen == 0:
                        key = f"pp{n_prompt}"
                    elif n_prompt == 0 and n_gen > 0:
                        key = f"tg{n_gen}"
                    if key in want:
                        metrics[key] = {
                            "tps": round(float(ts), 2),
                            "stddev": round(float(item.get("stddev_ts") or 0.0), 2),
                        }
                if metrics:
                    return metrics
        except Exception:
            pass

    # 表格回退解析（| ... | pp 512 | 123.45 ± 0.1 |）
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        key = None
        test_idx = -1
        m = None
        for i, c in enumerate(cells):
            m = re.match(r"^(pp|tg)\s*(\d+)$", c)
            if m:
                key = f"{m.group(1)}{m.group(2)}"
                test_idx = i
                break
        if not key or key not in want:
            continue
        for c in cells[test_idx + 1 :]:
            mm = re.match(r"^([0-9]+(?:\.[0-9]+)?)", c)
            if mm:
                metrics[key] = {"tps": round(float(mm.group(1)), 2), "stddev": None}
                break
    return metrics


def run_bench_config(
    bench_exe: Path,
    gguf_path: Path,
    quant: str,
    device: str,
    ngl: int,
    threads: int,
    reps: int,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    cmd = [
        str(bench_exe),
        "-m",
        str(gguf_path),
        "-ngl",
        str(ngl),
        "-t",
        str(threads),
        "-p",
        "512,2048",
        "-n",
        "128,512",
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    row: dict[str, Any] = {
        "quant": quant,
        "device": device,
        "ngl": ngl,
        "threads": threads,
        "model_path": str(gguf_path),
        "file_mb": file_mb(gguf_path),
        "pp512": None,
        "pp2048": None,
        "tg128": None,
        "tg512": None,
        "elapsed_sec": None,
        "cmd": cmd,
        "error": None,
    }
    print(f"  [bench] {quant} @ {device} (ngl={ngl}, t={threads}) ...", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NO_WINDOW,
    )
    register_proc(proc)
    try:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_proc_tree(proc)
            row["error"] = f"timeout after {timeout}s"
            row["elapsed_sec"] = round(time.time() - t0, 2)
            return row
    finally:
        unregister_proc(proc)

    row["elapsed_sec"] = round(time.time() - t0, 2)
    metrics = parse_llama_bench_output(out or "")
    for k in ("pp512", "pp2048", "tg128", "tg512"):
        if k in metrics:
            row[k] = metrics[k]["tps"]
    if not metrics:
        tail = ((out or "") + "\n" + (err or "")).strip()[-500:]
        row["error"] = f"no metrics parsed (rc={proc.returncode}); tail={tail}"
    elif proc.returncode != 0:
        row["error"] = f"rc={proc.returncode}: {(err or '')[-300:]}"
    print(
        f"    -> pp512={row['pp512']} pp2048={row['pp2048']} "
        f"tg128={row['tg128']} tg512={row['tg512']} ({row['elapsed_sec']}s)",
        flush=True,
    )
    return row


# ============================== PDF 文本提取 ==============================


def _get_pymupdf_module():
    for name in ("pymupdf", "fitz"):
        try:
            mod = __import__(name)
            if hasattr(mod, "open"):
                return mod
        except Exception:
            continue
    return None


_PDF_SUBPROC_CODE = (
    "import sys\n"
    "try:\n"
    "    import pymupdf as fitz\n"
    "except Exception:\n"
    "    import fitz\n"
    "sys.stdout.reconfigure(encoding='utf-8', errors='replace')\n"
    "d = fitz.open(sys.argv[1])\n"
    "try:\n"
    "    sys.stdout.write('\\n'.join(p.get_text('text') for p in d))\n"
    "finally:\n"
    "    d.close()\n"
)


def extract_pdf_text(pdf_path: Path) -> str:
    """优先当前进程 pymupdf/fitz；缺失则用 backend venv python 子进程提取。"""
    mod = _get_pymupdf_module()
    if mod is not None:
        doc = mod.open(str(pdf_path))
        try:
            return "\n".join(page.get_text("text") for page in doc)
        finally:
            try:
                doc.close()
            except Exception:
                pass

    candidates: list[str] = []
    if BACKEND_PY.exists():
        candidates.append(str(BACKEND_PY))
    candidates.append(sys.executable)

    last_err = ""
    for py in candidates:
        try:
            r = subprocess.run(
                [py, "-c", _PDF_SUBPROC_CODE, str(pdf_path)],
                capture_output=True,
                timeout=180,
                creationflags=CREATE_NO_WINDOW,
            )
        except Exception as e:
            last_err = f"{py}: {e}"
            continue
        txt = (r.stdout or b"").decode("utf-8", errors="replace")
        if r.returncode == 0 and txt.strip():
            return txt
        err = (r.stderr or b"").decode("utf-8", errors="replace")[-300:]
        last_err = f"{py} rc={r.returncode}: {err}"
    raise RuntimeError(f"PDF 文本提取失败 ({pdf_path}): {last_err}")


# ============================== 数据集与测试样本 ==============================


def load_dataset_line0(name: str) -> dict[str, Any] | None:
    p = DS_DIR / f"{name}.jsonl"
    try:
        with open(p, "r", encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    return json.loads(line)
    except Exception as e:
        print(f"  [warn] 读取 {p} 失败: {e}", flush=True)
    return None


def build_pdf_specs() -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {
        "digital": {
            "id": "digital",
            "label": "digital.pdf",
            "path": QA_DIR / "digital.pdf",
            "input_mode": "pdf_text",
            "text": None,
            "gold": None,
        },
        "true_double_digital": {
            "id": "true_double_digital",
            "label": "true-double-digital.pdf",
            "path": QA_DIR / "true-double-digital.pdf",
            "input_mode": "pdf_text",
            "text": None,
            "gold": None,
        },
        "long_6": {
            "id": "long_6",
            "label": "long-6.pdf",
            "path": QA_DIR / "long-6.pdf",
            "input_mode": "pdf_text",
            "text": None,
            "gold": None,
        },
    }

    # test_unseen/0000.pdf: 输入=PDF 提取文本; gold 来自 test_unseen.jsonl 第 0 行
    row_u = load_dataset_line0("test_unseen")
    gold_u: list[dict[str, Any]] | None = None
    if row_u is not None:
        try:
            g = json.loads(row_u["messages"][2]["content"])
            gold_u = g if isinstance(g, list) else []
        except Exception:
            gold_u = []
    specs["unseen_0000"] = {
        "id": "unseen_0000",
        "label": "test_unseen/0000.pdf",
        "path": DS_DIR / "test_unseen" / "pdf" / "0000.pdf",
        "input_mode": "pdf_text",
        "text": None,
        "gold": gold_u,
    }

    # test_real_ocr/0000.pdf: 输入直接使用 jsonl 第 0 行 messages[1].content（已过 RapidOCR+XY-Cut++）
    row_r = load_dataset_line0("test_real_ocr")
    gold_r: list[dict[str, Any]] | None = None
    direct_text = None
    if row_r is not None:
        try:
            direct_text = row_r["messages"][1]["content"]
        except Exception:
            direct_text = None
        try:
            g = json.loads(row_r["messages"][2]["content"])
            gold_r = g if isinstance(g, list) else []
        except Exception:
            gold_r = []
    specs["real_ocr_0000"] = {
        "id": "real_ocr_0000",
        "label": "test_real_ocr/0000.pdf",
        "path": DS_DIR / "test_real_ocr" / "pdf" / "0000.pdf",
        "input_mode": "dataset_ocr_text",
        "text": direct_text,
        "gold": gold_r,
    }
    return specs


# ============================== llama-server ==============================

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def wait_port_closed(port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not port_in_use(port):
            return
        time.sleep(0.3)


def tail_text(path: Path, n: int = 800) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = f.read()
        return data[-n:]
    except Exception:
        return ""


def check_reasoning_budget_support(server_exe: Path) -> bool:
    try:
        r = subprocess.run(
            [str(server_exe), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=CREATE_NO_WINDOW,
        )
        txt = (r.stdout or "") + "\n" + (r.stderr or "")
        return "reasoning-budget" in txt
    except Exception:
        return False


def wait_health(proc: subprocess.Popen, port: int, timeout: float = 300.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            return False
        try:
            with _OPENER.open(url, timeout=2.0) as resp:
                if getattr(resp, "status", 200) == 200:
                    resp.read(256)
                    return True
        except urllib.error.HTTPError as e:
            # 503 = 模型仍在加载
            try:
                e.read(256)
            except Exception:
                pass
        except Exception:
            pass
        time.sleep(0.5)
    return False


def launch_server(
    server_exe: Path,
    gguf_path: Path,
    ngl: int,
    threads: int,
    port: int,
    log_path: Path,
    reasoning_supported: bool,
    load_timeout: float = 300.0,
) -> tuple[subprocess.Popen, list[str], bool, Any]:
    if port_in_use(port):
        raise RuntimeError(f"端口 {port} 已被占用，请先关闭占用进程")
    attempts = [True, False] if reasoning_supported else [False]
    last_err = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for use_budget in attempts:
        if port_in_use(port):
            wait_port_closed(port, 10.0)
            if port_in_use(port):
                raise RuntimeError(f"端口 {port} 已被占用")
        cmd = [
            str(server_exe),
            "--model",
            str(gguf_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "8192",
            "-ngl",
            str(ngl),
            "-t",
            str(threads),
        ]
        if use_budget:
            cmd += ["--reasoning-budget", "0"]
        log_f = open(log_path, "w", encoding="utf-8", errors="replace")
        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                cwd=str(server_exe.parent),
                creationflags=CREATE_NO_WINDOW,
            )
            register_proc(proc)
            ok = wait_health(proc, port, timeout=load_timeout)
            if ok:
                return proc, cmd, use_budget, log_f
            last_err = (
                f"健康检查失败 (rc={proc.poll()}); cmd={cmd}; "
                f"日志尾部: {tail_text(log_path)}"
            )
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}; cmd={cmd}"
        kill_proc_tree(proc)
        try:
            log_f.close()
        except Exception:
            pass
        wait_port_closed(port, 5.0)
    raise RuntimeError(f"llama-server 启动失败: {last_err}")


def post_chat(port: int, payload: dict[str, Any], timeout: float) -> tuple[int, str]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        return int(e.code), body
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def run_one_request(
    port: int,
    quant: str,
    device: str,
    gguf_path: Path,
    spec: dict[str, Any],
    timeout: float,
    sampler: MemSampler,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "quant": quant,
        "device": device,
        "pdf": spec["label"],
        "pdf_id": spec["id"],
        "path": str(spec["path"]),
        "input_mode": spec.get("input_mode"),
        "input_chars": None,
        "elapsed_sec": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "tok_per_sec": None,
        "repair_level": 0,
        "repair_level_name": "FAIL",
        "json_ok": False,
        "pred_count": 0,
        "types_dist": {},
        "gold_count": None,
        "matched": None,
        "recall": None,
        "ans_gold": None,
        "ans_ok": None,
        "ans_acc": None,
        "top2": [],
        "peak_vram_mb": None,
        "peak_rss_mb": None,
        "max_tokens_used": 4096,
        "reasoning_budget_flag": None,
        "raw_len": 0,
        "raw_head": "",
        "error": None,
    }

    # 1) 准备输入文本
    try:
        text = spec.get("text")
        if text is None:
            text = extract_pdf_text(spec["path"])
            spec["text"] = text  # 缓存
        if not isinstance(text, str):
            text = str(text or "")
    except Exception as e:
        row["error"] = f"input_text_error: {type(e).__name__}: {e}"
        return row
    row["input_chars"] = len(text)

    # 2) 请求体（与训练一致的 SYSTEM_PROMPT、temperature=0、max_tokens=4096、关闭 thinking）
    payload: dict[str, Any] = {
        "model": gguf_path.stem,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    t_req = time.time()
    t0 = time.perf_counter()
    status, raw = post_chat(port, payload, timeout=timeout)

    # 兼容旧版 server：不支持 chat_template_kwargs 时去掉重试
    if status != 200 and "chat_template_kwargs" in payload and (
        "chat_template_kwargs" in raw or "enable_thinking" in raw or status == 400
    ):
        payload.pop("chat_template_kwargs", None)
        status, raw = post_chat(port, payload, timeout=timeout)

    # 若 prompt+max_tokens 超出 -c 8192，降 max_tokens 重试一次
    if status == 400 and "context" in raw.lower() and payload.get("max_tokens", 0) > 512:
        payload["max_tokens"] = 512
        status, raw = post_chat(port, payload, timeout=timeout)
    row["max_tokens_used"] = payload.get("max_tokens", 4096)

    elapsed = time.perf_counter() - t0
    row["elapsed_sec"] = round(elapsed, 3)

    sampler.sample_once()
    pv, pr = peak_of(sampler.snapshot(t_req - 0.05))
    row["peak_vram_mb"] = round(pv, 1) if pv is not None else None
    row["peak_rss_mb"] = round(pr, 1) if pr is not None else None

    if status != 200:
        row["error"] = f"HTTP {status}: {raw[:400]}"
        return row

    try:
        resp = json.loads(raw)
    except Exception as e:
        row["error"] = f"response_not_json: {e}; raw_head={raw[:200]}"
        return row

    msg = {}
    try:
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
    except Exception:
        msg = {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if content is None:
        content = ""
    content = str(content)

    usage = resp.get("usage") or {}
    timings = resp.get("timings") or {}
    pt = usage.get("prompt_tokens", timings.get("prompt_n"))
    ct = usage.get("completion_tokens", timings.get("predicted_n"))
    row["prompt_tokens"] = int(pt) if pt is not None else None
    row["completion_tokens"] = int(ct) if ct is not None else None
    if ct is not None and elapsed > 0:
        row["tok_per_sec"] = round(float(ct) / elapsed, 2)
    elif timings.get("predicted_per_second") is not None:
        row["tok_per_sec"] = round(float(timings["predicted_per_second"]), 2)
    if timings.get("predicted_per_second") is not None:
        row["server_decode_tps"] = round(float(timings["predicted_per_second"]), 2)
    if timings.get("prompt_per_second") is not None:
        row["server_prompt_tps"] = round(float(timings["prompt_per_second"]), 2)

    row["raw_len"] = len(content)
    row["raw_head"] = re.sub(r"\s+", " ", content[:300])

    # 3) 四级容错 JSON 解析
    pred, level, level_name, json_ok = parse_json_four_level(content)
    row["repair_level"] = level
    row["repair_level_name"] = level_name
    row["json_ok"] = json_ok
    row["pred_count"] = len(pred)
    row["types_dist"] = dict(
        collections.Counter(str(p.get("type", "") or "unknown") for p in pred)
    )
    row["top2"] = [summarize_pred(p) for p in pred[:2]]

    # 4) 有 gold 则打分
    gold = spec.get("gold")
    if isinstance(gold, list):
        row["gold_count"] = len(gold)
        sc = score_against_gold(gold, pred)
        row.update(sc)

    return row


def run_server_config(
    cfg: dict[str, Any],
    gguf_path: Path,
    server_exe: Path,
    specs: dict[str, dict[str, Any]],
    port: int,
    polling_port: int,
    reasoning_supported: bool,
    settle: float,
    request_timeout: float,
    load_timeout: float = 300.0,
    on_update=None,
) -> dict[str, Any]:
    quant = cfg["quant"]
    device = cfg["device"]
    ngl = cfg["ngl"]
    threads = cfg["threads"]
    key = f"{quant}|{device}"

    res: dict[str, Any] = {
        "key": key,
        "quant": quant,
        "device": device,
        "ngl": ngl,
        "threads": threads,
        "model_path": str(gguf_path),
        "file_mb": file_mb(gguf_path),
        "cmd": None,
        "reasoning_budget_flag": None,
        "load_sec": None,
        "idle_vram_mb": None,
        "peak_vram_mb": None,
        "idle_rss_mb": None,
        "peak_rss_mb": None,
        "peak_vram_mb_sampled": None,
        "peak_rss_mb_sampled": None,
        "requests": [],
        "error": None,
    }

    log_path = LOG_DIR / f"llama_server_{quant}_{device}.log"
    proc: subprocess.Popen | None = None
    log_f = None
    sampler: MemSampler | None = None
    t_load = time.time()
    try:
        print(
            f"  [server] {quant} @ {device} (ngl={ngl}, t={threads}, port={polling_port}) 启动中 ...",
            flush=True,
        )
        proc, cmd, used_budget, log_f = launch_server(
            server_exe, gguf_path, ngl, threads, polling_port, log_path,
            reasoning_supported, load_timeout=load_timeout,
        )
        res["cmd"] = cmd
        res["reasoning_budget_flag"] = used_budget
        res["load_sec"] = round(time.time() - t_load, 2)
        print(f"    -> 加载完成 {res['load_sec']}s (reasoning-budget={used_budget})", flush=True)

        time.sleep(max(0.0, settle))
        idle_v = get_vram_mb()
        idle_r = get_rss_mb(proc.pid)
        res["idle_vram_mb"] = round(idle_v, 1) if idle_v is not None else None
        res["idle_rss_mb"] = round(idle_r, 1) if idle_r is not None else None
        print(
            f"    -> 空闲显存={res['idle_vram_mb']}MB 空闲RSS={res['idle_rss_mb']}MB",
            flush=True,
        )

        sampler = MemSampler(proc.pid, interval=0.2)
        sampler.sample_once()
        sampler.start()

        for sid in cfg["specs"]:
            spec = specs[sid]
            print(f"    [req] {spec['label']} ({spec['input_mode']}) ...", flush=True)
            r = run_one_request(
                polling_port, quant, device, gguf_path, spec, request_timeout, sampler
            )
            r["reasoning_budget_flag"] = used_budget
            res["requests"].append(r)
            if r.get("error"):
                print(f"      -> ERROR: {r['error'][:200]}", flush=True)
            else:
                print(
                    f"      -> {r['elapsed_sec']}s pt={r['prompt_tokens']} "
                    f"ct={r['completion_tokens']} {r['tok_per_sec']}tok/s "
                    f"L{r['repair_level']}({r['repair_level_name']}) json_ok={r['json_ok']} "
                    f"pred={r['pred_count']} "
                    + (
                        f"recall={r['recall']} ans_acc={r['ans_acc']}"
                        if r.get("gold_count") is not None
                        else ""
                    ),
                    flush=True,
                )
            if on_update is not None:
                try:
                    on_update(res)
                except Exception:
                    pass
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        if sampler is not None:
            sampler.stop()
            pv, pr = peak_of(sampler.snapshot())
            res["peak_vram_mb_sampled"] = round(pv, 1) if pv is not None else None
            res["peak_rss_mb_sampled"] = round(pr, 1) if pr is not None else None
        # 兜底：若采样线程没拿到峰值，用空闲值兜底
        if res["peak_vram_mb_sampled"] is None and res["idle_vram_mb"] is not None:
            res["peak_vram_mb_sampled"] = res["idle_vram_mb"]
        if res["peak_rss_mb_sampled"] is None and res["idle_rss_mb"] is not None:
            res["peak_rss_mb_sampled"] = res["idle_rss_mb"]
        res["peak_vram_mb"] = res["peak_vram_mb_sampled"]
        res["peak_rss_mb"] = res["peak_rss_mb_sampled"]
        if proc is not None:
            kill_proc_tree(proc)
        if log_f is not None:
            try:
                log_f.close()
            except Exception:
                pass
        if proc is not None:
            wait_port_closed(polling_port, 10.0)
    return res


# ============================== 持久化与 CSV ==============================


def load_state() -> dict[str, Any]:
    if OUT_JSON.exists():
        try:
            data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception as e:
            print(f"  [warn] 读取已有结果失败（忽略）: {e}", flush=True)
    return {}


def save_state(state: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    state["system_prompt_source"] = SYSTEM_PROMPT_SRC
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, OUT_JSON)


def _fmt_num(v: Any, nd: int = 2) -> Any:
    if v is None:
        return ""
    try:
        return round(float(v), nd)
    except Exception:
        return v


BENCH_CSV_HEADER = [
    "模型量化",
    "设备",
    "文件MB",
    "pp512",
    "pp2048",
    "tg128",
    "tg512",
    "空闲显存MB",
    "峰值显存MB",
    "空闲RSS_MB",
    "峰值RSS_MB",
]


def write_bench_csv(state: dict[str, Any]) -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    bench_map = {}
    for r in state.get("bench", []) or []:
        if isinstance(r, dict):
            bench_map[(r.get("quant"), r.get("device"))] = r
    server_map = {}
    for _k, r in (state.get("server") or {}).items():
        if isinstance(r, dict):
            server_map[(r.get("quant"), r.get("device"))] = r

    rows = []
    for quant in ("Q8_0", "Q4_K_M"):
        for device in ("GPU", "CPU-4T", "CPU-8T"):
            b = bench_map.get((quant, device), {})
            s = server_map.get((quant, device), {})
            fmb = b.get("file_mb")
            if fmb is None:
                fmb = s.get("file_mb")
            if fmb is None and GGUF_MAP.get(quant) is not None:
                fmb = file_mb(GGUF_MAP[quant])
            rows.append(
                [
                    quant,
                    device,
                    _fmt_num(fmb, 2),
                    _fmt_num(b.get("pp512"), 2),
                    _fmt_num(b.get("pp2048"), 2),
                    _fmt_num(b.get("tg128"), 2),
                    _fmt_num(b.get("tg512"), 2),
                    _fmt_num(s.get("idle_vram_mb"), 1),
                    _fmt_num(s.get("peak_vram_mb"), 1),
                    _fmt_num(s.get("idle_rss_mb"), 1),
                    _fmt_num(s.get("peak_rss_mb"), 1),
                ]
            )
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(BENCH_CSV_HEADER)
        w.writerows(rows)


PDF_CSV_HEADER = [
    "quant",
    "device",
    "pdf",
    "input_mode",
    "input_chars",
    "elapsed_sec",
    "prompt_tokens",
    "completion_tokens",
    "tok_per_sec",
    "repair_level",
    "repair_level_name",
    "json_ok",
    "pred_count",
    "types_dist",
    "gold_count",
    "matched",
    "recall",
    "ans_gold",
    "ans_ok",
    "ans_acc",
    "peak_vram_mb",
    "peak_rss_mb",
    "q1_stem",
    "q1_type",
    "q1_answer",
    "q2_stem",
    "q2_type",
    "q2_answer",
    "error",
]


def write_pdf_csv(state: dict[str, Any]) -> None:
    OUT_PDF_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for _key, sres in (state.get("server") or {}).items():
        if not isinstance(sres, dict):
            continue
        for r in sres.get("requests", []) or []:
            top2 = r.get("top2") or []

            def q(i: int, field: str) -> str:
                return str(top2[i].get(field, "")) if len(top2) > i else ""

            rows.append(
                [
                    r.get("quant", ""),
                    r.get("device", ""),
                    r.get("pdf", ""),
                    r.get("input_mode", ""),
                    r.get("input_chars", ""),
                    _fmt_num(r.get("elapsed_sec"), 3),
                    r.get("prompt_tokens", ""),
                    r.get("completion_tokens", ""),
                    _fmt_num(r.get("tok_per_sec"), 2),
                    r.get("repair_level", 0),
                    r.get("repair_level_name", ""),
                    1 if r.get("json_ok") else 0,
                    r.get("pred_count", 0),
                    json.dumps(r.get("types_dist", {}), ensure_ascii=False, sort_keys=True),
                    "" if r.get("gold_count") is None else r.get("gold_count"),
                    "" if r.get("matched") is None else r.get("matched"),
                    "" if r.get("recall") is None else r.get("recall"),
                    "" if r.get("ans_gold") is None else r.get("ans_gold"),
                    "" if r.get("ans_ok") is None else r.get("ans_ok"),
                    "" if r.get("ans_acc") is None else r.get("ans_acc"),
                    _fmt_num(r.get("peak_vram_mb"), 1),
                    _fmt_num(r.get("peak_rss_mb"), 1),
                    q(0, "stem"),
                    q(0, "type"),
                    q(0, "answer"),
                    q(1, "stem"),
                    q(1, "type"),
                    q(1, "answer"),
                    str(r.get("error") or "")[:300],
                ]
            )
    with open(OUT_PDF_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(PDF_CSV_HEADER)
        w.writerows(rows)


# ============================== 汇总打印 ==============================


def _fmt_cell(v: Any, nd: int = 2, width: int = 0) -> str:
    if v is None:
        s = "-"
    elif isinstance(v, float):
        s = f"{v:.{nd}f}"
    else:
        s = str(v)
    return s.ljust(width) if width else s


def print_summary(state: dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("GGUF 部署实测汇总")
    print("=" * 78)

    bench = state.get("bench") or []
    if bench:
        print("\n[1] llama-bench 吞吐 (tok/s)")
        hdr = f"{'量化':<8}{'设备':<9}{'文件MB':>8}{'pp512':>10}{'pp2048':>10}{'tg128':>10}{'tg512':>10}"
        print(hdr)
        print("-" * len(hdr))
        for r in bench:
            print(
                f"{str(r.get('quant')):<8}{str(r.get('device')):<9}"
                f"{_fmt_cell(r.get('file_mb'), 1):>8}"
                f"{_fmt_cell(r.get('pp512'), 1):>10}"
                f"{_fmt_cell(r.get('pp2048'), 1):>10}"
                f"{_fmt_cell(r.get('tg128'), 1):>10}"
                f"{_fmt_cell(r.get('tg512'), 1):>10}"
                + (f"  ! {str(r.get('error'))[:60]}" if r.get("error") else "")
            )

    server = state.get("server") or {}
    if server:
        print("\n[2] llama-server 内存占用 (MB)")
        hdr = (
            f"{'量化':<8}{'设备':<9}{'加载s':>7}{'空闲VRAM':>10}{'峰值VRAM':>10}"
            f"{'空闲RSS':>10}{'峰值RSS':>10}"
        )
        print(hdr)
        print("-" * len(hdr))
        for sres in server.values():
            print(
                f"{str(sres.get('quant')):<8}{str(sres.get('device')):<9}"
                f"{_fmt_cell(sres.get('load_sec'), 1):>7}"
                f"{_fmt_cell(sres.get('idle_vram_mb'), 1):>10}"
                f"{_fmt_cell(sres.get('peak_vram_mb'), 1):>10}"
                f"{_fmt_cell(sres.get('idle_rss_mb'), 1):>10}"
                f"{_fmt_cell(sres.get('peak_rss_mb'), 1):>10}"
                + (f"  ! {str(sres.get('error'))[:60]}" if sres.get("error") else "")
            )

        print("\n[3] 真实 PDF 端到端结果")
        hdr = (
            f"{'量化':<7}{'设备':<8}{'PDF':<24}{'耗时s':>7}{'ptok':>7}{'ctok':>6}"
            f"{'tok/s':>8}{'Lvl':>4}{'JSON':>5}{'题数':>5}{'召回':>7}{'答准':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        for sres in server.values():
            for r in sres.get("requests", []) or []:
                rec = "-" if r.get("recall") is None else f"{float(r['recall']):.1%}"
                acc = "-" if r.get("ans_acc") is None else f"{float(r['ans_acc']):.1%}"
                print(
                    f"{str(r.get('quant')):<7}{str(r.get('device')):<8}"
                    f"{str(r.get('pdf'))[:23]:<24}"
                    f"{_fmt_cell(r.get('elapsed_sec'), 1):>7}"
                    f"{_fmt_cell(r.get('prompt_tokens'), 0):>7}"
                    f"{_fmt_cell(r.get('completion_tokens'), 0):>6}"
                    f"{_fmt_cell(r.get('tok_per_sec'), 1):>8}"
                    f"{str(r.get('repair_level')):>4}"
                    f"{('Y' if r.get('json_ok') else 'N'):>5}"
                    f"{_fmt_cell(r.get('pred_count'), 0):>5}"
                    f"{rec:>7}{acc:>7}"
                    + (f"  ! {str(r.get('error'))[:50]}" if r.get("error") else "")
                )

    print(f"\nJSON: {OUT_JSON}")
    print(f"CSV : {OUT_CSV}")
    print(f"CSV : {OUT_PDF_CSV}")


# ============================== 主流程 ==============================


def main() -> None:
    ap = argparse.ArgumentParser(description="GGUF llama-bench + llama-server 真实 PDF 端到端实测")
    ap.add_argument("--skip-bench", action="store_true", help="跳过 llama-bench 基准")
    ap.add_argument("--skip-server", action="store_true", help="跳过 llama-server 端到端测试")
    ap.add_argument("--bench-reps", type=int, default=3, help="llama-bench 重复次数 (-r)")
    ap.add_argument("--port", type=int, default=18089, help="llama-server 端口（默认 18089）")
    ap.add_argument("--settle", type=float, default=2.0, help="服务就绪后等待秒数再测空闲显存")
    ap.add_argument("--load-timeout", type=float, default=300.0, help="模型加载健康检查超时秒数")
    ap.add_argument("--request-timeout", type=float, default=1800.0, help="单次推理请求超时秒数")
    args = ap.parse_args()

    if args.skip_bench and args.skip_server:
        print("--skip-bench 与 --skip-server 同时指定，无事可做。")
        return

    existing_models = [q for q, p in GGUF_MAP.items() if p.exists()]
    if not existing_models:
        print(f"[error] 未找到 GGUF 模型文件，请先完成量化并放到 {GGUF_DIR}：")
        print(f"  - {Q8_PATH}")
        print(f"  - {Q4_PATH}")
        sys.exit(1)

    print(f"SYSTEM_PROMPT 来源: {SYSTEM_PROMPT_SRC} (len={len(SYSTEM_PROMPT)})")
    print(f"gguf 目录: {GGUF_DIR} (可用: {', '.join(existing_models)})")

    # 载入已有结果（分步重跑时保留未重跑的部分）
    state = load_state() if (args.skip_bench or args.skip_server) else {}
    state.setdefault("bench", [])
    state.setdefault("server", {})
    state.setdefault("started_at", datetime.now().isoformat(timespec="seconds"))
    state["system_prompt_source"] = SYSTEM_PROMPT_SRC

    # ---------- 1) llama-bench ----------
    if not args.skip_bench:
        bench_exe = locate_exe("llama-bench.exe")
        if bench_exe is None:
            print(f"[warn] 未在 {BIN_DIR} 找到 llama-bench.exe，跳过基准测试")
            state["bench"] = []
        else:
            print(f"llama-bench: {bench_exe}")
            bench_results: list[dict[str, Any]] = []
            any_model = False
            for quant, gguf_path in GGUF_MAP.items():
                if not gguf_path.exists():
                    print(f"[warn] 缺少模型文件，跳过 bench: {gguf_path}")
                    continue
                any_model = True
                for device, ngl, threads in BENCH_DEVICES:
                    try:
                        row = run_bench_config(
                            bench_exe, gguf_path, quant, device, ngl, threads, args.bench_reps
                        )
                    except Exception as e:
                        traceback.print_exc()
                        row = {
                            "quant": quant,
                            "device": device,
                            "ngl": ngl,
                            "threads": threads,
                            "model_path": str(gguf_path),
                            "file_mb": file_mb(gguf_path),
                            "pp512": None,
                            "pp2048": None,
                            "tg128": None,
                            "tg512": None,
                            "elapsed_sec": None,
                            "error": f"{type(e).__name__}: {e}",
                        }
                    bench_results.append(row)
                    state["bench"] = bench_results
                    save_state(state)
            if not any_model:
                print(f"[error] GGUF 模型均不存在（{GGUF_DIR}），无法运行 bench")
            state["bench"] = bench_results
            save_state(state)

    # ---------- 2) llama-server 端到端 ----------
    if not args.skip_server:
        server_exe = locate_exe("llama-server.exe")
        if server_exe is None:
            print(f"[error] 未在 {BIN_DIR} 找到 llama-server.exe，跳过端到端测试")
        else:
            print(f"llama-server: {server_exe}")
            reasoning_supported = check_reasoning_budget_support(server_exe)
            print(f"--reasoning-budget 支持: {reasoning_supported}")
            specs = build_pdf_specs()
            print(
                "PDF 样本: "
                + ", ".join(f"{s['label']}(gold={len(s['gold']) if isinstance(s.get('gold'), list) else '-'})"
                            for s in specs.values())
            )
            for cfg in SERVER_CONFIGS:
                gguf_path = GGUF_MAP.get(cfg["quant"])
                if gguf_path is None or not gguf_path.exists():
                    print(f"[warn] 缺少模型文件，跳过 server 配置 {cfg['quant']}@{cfg['device']}: {gguf_path}")
                    continue
                key = f"{cfg['quant']}|{cfg['device']}"

                def on_update(res: dict[str, Any], _key: str = key) -> None:
                    state["server"][_key] = res
                    save_state(state)
                    write_pdf_csv(state)

                sres = run_server_config(
                    cfg=cfg,
                    gguf_path=gguf_path,
                    server_exe=server_exe,
                    specs=specs,
                    port=args.port,
                    polling_port=args.port,
                    reasoning_supported=reasoning_supported,
                    settle=args.settle,
                    request_timeout=args.request_timeout,
                    load_timeout=args.load_timeout,
                    on_update=on_update,
                )
                state["server"][key] = sres
                save_state(state)
                write_pdf_csv(state)
                print(
                    f"    == {key} 完成: 空闲VRAM={sres.get('idle_vram_mb')}MB "
                    f"峰值VRAM={sres.get('peak_vram_mb')}MB "
                    f"空闲RSS={sres.get('idle_rss_mb')}MB "
                    f"峰值RSS={sres.get('peak_rss_mb')}MB"
                    + (f" ERROR={sres.get('error')}" if sres.get("error") else ""),
                    flush=True,
                )

    save_state(state)
    write_bench_csv(state)
    write_pdf_csv(state)
    print_summary(state)


if __name__ == "__main__":
    main()
