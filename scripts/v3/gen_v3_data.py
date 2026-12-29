"""v3 训练数据生成：通用题首内联答案增强 SFT + RLVR/GRPO 在线 rollout 题池。

输出（写入 v3/ds/）:
  1. v3_sft_patch.jsonl  (320 条)
       - 140 份通用题首内联答案增强卷（4 种通用题首标记，覆盖 7 类题型）
       -  60 份高密度 LaTeX 公式转义专项回放卷
       - 120 份 v2/ds/train.jsonl 分层回放样本
            25 难负样本 + 30 真实 RapidOCR 样本 + 65 其余常规正样本
  2. v3_grpo_pool.jsonl  (260 条)
       -  90 高密度 LaTeX 公式卷
       -  60 通用题首内联答案卷（短中卷，4-7 题）
       -  50 复杂答案/多题型/跨页/OCR 难卷
       -  60 难负样本

零泄漏约束:
  - 仅从 load_pools() 的 q_pools["train"] 以及 v2/ds/train.jsonl 采样；
  - 绝不使用 test_unseen 的 prefix_bracket（如「【A】」紧跟题号）字面模板；
  - 脚本末尾 verify() 会强制断言与 4 个 test_*.jsonl 无题干/负样本重叠、
    无裸 \t 与控制字符、gold_json 可严格解析为 list、无题首【A】泄漏模板。

用法:
  python v3/scripts/gen_v3_data.py
"""
from __future__ import annotations

import bisect
import collections
import copy
import json
import pathlib
import random
import re
import sys
import time
from typing import Any

V3_ROOT = pathlib.Path(__file__).resolve().parents[1]
LAB_ROOT = V3_ROOT.parent
V2_ROOT = LAB_ROOT / "v2"
V2_DS = V2_ROOT / "ds"
V3_DS = V3_ROOT / "ds"
V2_SCRIPTS = V2_ROOT / "scripts"
if str(V2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(V2_SCRIPTS))

import gen_v2  # noqa: E402
from gen_v2 import (  # noqa: E402
    CN_NUMS,
    NUM_SEEN,
    OPT_SEEN,
    SCHOOLS,
    SECTION_TITLE,
    SYSTEM_PROMPT,
    TITLES,
    FastTextCanvas,
    _clip_natural,
    _format_code_aware_block,
    _gold_entry,
    _sanitize_obj,
    _sanitize_str,
    load_pools,
    norm_key,
    split_of,
    synthetic_ocr_noise,
    to_sft_record,
)

SEED = 20261229
LIMIT_STRICT = 2400
LIMIT_RELAX = 2800

# 与 test_unseen 的 prefix_bracket（【A】/【AC】/【对】）完全不同的 4 种通用题首答案标记
GENERIC_MARKERS = [
    "（答：{a}）",
    "[Ans:{a}]",
    "<答:{a}>",
    "★{a}★",
]
MARKER_TOKENS = ["（答：", "[Ans:", "<答:", "★"]

TYPE_ORDER = [
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "coding",
    "composite",
]

TEST_FILES = [
    "test_seen.jsonl",
    "test_unseen.jsonl",
    "test_real_ocr.jsonl",
    "test_negative.jsonl",
]

# 识别 test_unseen 的 prefix_bracket 字面模板（题号前缀后紧跟【A】/【AC】/【对】等）
LEAK_PREFIX_RE = re.compile(
    r"(?:^|\n)\s*(?:例\d+|（\d+）|\[\d+\]|\d+:)\s*【[A-H对错]{1,6}】"
)
LEAK_PREFIX_STRICT_RE = re.compile(
    r"(?:^|\n)\s*(?:例\d+|（\d+）|\[\d+\]|\d+:)\s*【[A-H]{1,6}】"
)
# 除 \n 外的 ASCII < 32 控制字符（\t 单独统计）
CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f]")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _clean_str(s: str) -> bool:
    """不含裸 \\t，且除 \\n 外不含 ASCII < 32 控制字符。"""
    return ("\t" not in s) and (CTRL_RE.search(s) is None)


def _has_leak_pattern(text: str) -> bool:
    return bool(LEAK_PREFIX_RE.search(text) or LEAK_PREFIX_STRICT_RE.search(text))


def _raw_q_cost(q: dict[str, Any]) -> int:
    """估计一道题在 gold JSON 中占用的字符预算。"""
    c = len(str(q.get("stem") or "")) + len(str(q.get("answer") or "")) + 140
    opts = q.get("options") or {}
    if isinstance(opts, dict):
        c += sum(len(str(k)) + len(str(v)) for k, v in opts.items())
    if q.get("type") == "composite":
        for sq in q.get("sub_questions") or []:
            c += len(str(sq.get("stem") or "")) + len(str(sq.get("answer") or "")) + 40
    return c


def _inline_ans(q: dict[str, Any], clip_chars: int) -> str:
    """生成嵌入题首标记内的答案文本；gold.answer 必须与渲染文本严格一致。"""
    ans = str(q.get("answer") or "").strip()
    if not ans:
        return ""
    if q.get("type") in ("single_choice", "multi_choice", "true_false"):
        return re.sub(r"\s+", " ", ans).strip()
    a = _clip_natural(ans, clip_chars)
    # 题首内联不放代码围栏与换行，统一压缩为单行
    a = a.replace("```", " ")
    a = re.sub(r"\s+", " ", a).strip()
    return a


def _fmt_stat(vals: list[int]) -> str:
    if not vals:
        return "0.0 / 0"
    return f"{sum(vals) / len(vals):.1f} / {max(vals)}"


# ---------------------------------------------------------------------------
# 测试集泄漏基线（只读，仅用于过滤与校验）
# ---------------------------------------------------------------------------
def load_test_leak_sets() -> tuple[set[str], set[str]]:
    """提取 4 个 test_*.jsonl 的全部正向题干 norm_key 与负样本 user[:400] norm_key。"""
    stems: set[str] = set()
    neg_keys: set[str] = set()
    for name in TEST_FILES:
        path = V2_DS / name
        if not path.exists():
            raise FileNotFoundError(f"缺少测试集文件: {path}")
        for rec in _load_jsonl(path):
            layout = rec.get("meta", {}).get("layout", {})
            user_text = rec["messages"][1]["content"]
            if layout.get("is_negative"):
                k = norm_key(user_text[:400])
                if k:
                    neg_keys.add(k)
            else:
                gold = json.loads(rec["messages"][-1]["content"])
                for q in gold:
                    if isinstance(q, dict):
                        k = norm_key(q.get("stem", ""))
                        if k:
                            stems.add(k)
    return stems, neg_keys


# ---------------------------------------------------------------------------
# 题池构造（严格仅来自 q_pools["train"]）
# ---------------------------------------------------------------------------
def _build_pool(q_train: dict[str, list[dict]], hard_exclude: set[str]) -> dict[str, Any]:
    by_type: dict[str, list[dict]] = {t: [] for t in TYPE_ORDER}
    dropped = 0
    for qt in TYPE_ORDER:
        for q in q_train.get(qt, []):
            stem = str(q.get("stem") or "").strip()
            if not stem:
                dropped += 1
                continue
            nk = norm_key(stem)
            if not nk or nk in hard_exclude:
                dropped += 1
                continue
            if split_of(stem) != "train":
                dropped += 1
                continue
            if qt in ("single_choice", "multi_choice") and not (q.get("options") or {}):
                dropped += 1
                continue
            if qt == "composite" and not (q.get("sub_questions") or []):
                dropped += 1
                continue
            q2 = dict(q)
            q2["_nk"] = nk
            q2["_cost"] = _raw_q_cost(q)
            by_type[qt].append(q2)
    sorted_by_type: dict[str, list[dict]] = {}
    costs_by_type: dict[str, list[int]] = {}
    for t in TYPE_ORDER:
        arr = sorted(by_type[t], key=lambda x: (x["_cost"], x["_nk"]))
        sorted_by_type[t] = arr
        costs_by_type[t] = [x["_cost"] for x in arr]
    print(
        "  [POOL] train 题池可用数量: "
        + str({t: len(by_type[t]) for t in TYPE_ORDER})
        + f"  (过滤 {dropped} 条)"
    )
    return {"by_type": by_type, "sorted": sorted_by_type, "costs": costs_by_type}


def _pick_one(
    rng: random.Random,
    pool: dict[str, Any],
    qt: str,
    used_keys: set[str],
    hard_exclude: set[str] | frozenset[str],
    prefer_exclude: set[str] | frozenset[str],
    max_cost: int | None,
    prefer_cheap: bool,
) -> dict[str, Any] | None:
    arr = pool["sorted"].get(qt, [])
    costs = pool["costs"].get(qt, [])
    if not arr:
        return None
    if max_cost is not None and max_cost > 0:
        hi = bisect.bisect_right(costs, max_cost)
        base = arr[:hi]
    else:
        base = arr

    def filt(seq: list[dict], use_prefer: bool) -> list[dict]:
        out = []
        for q in seq:
            k = q["_nk"]
            if k in used_keys or k in hard_exclude:
                continue
            if use_prefer and k in prefer_exclude:
                continue
            out.append(q)
        return out

    cand = filt(base, True)
    if not cand:
        cand = filt(base, False)
    if not cand:
        cand = filt(arr, True)
    if not cand:
        cand = filt(arr, False)
    if not cand:
        return None
    if prefer_cheap:
        cand = cand[: min(5, len(cand))]
    return rng.choice(cand)


def _mixed_plan(rng: random.Random, k: int) -> list[tuple[str, int]]:
    n_types = rng.randint(3, min(5, k))
    picked: list[str] = []
    if rng.random() < 0.85:
        picked.append("single_choice")
    others = [t for t in TYPE_ORDER if t not in picked]
    rng.shuffle(others)
    picked.extend(others[: max(0, n_types - len(picked))])
    counts: dict[str, int] = {t: 1 for t in picked}
    for _ in range(k - len(picked)):
        t = rng.choice(picked)
        counts[t] += 1
    return list(counts.items())


def _coverage_plan(rng: random.Random, k: int, force_one_type: str) -> dict[str, int]:
    plan_counts: dict[str, int] = {force_one_type: 1}
    if force_one_type == "single_choice":
        fill_seq = ["multi_choice", "true_false", "fill_blank", "multi_choice"]
    elif force_one_type == "multi_choice":
        fill_seq = ["single_choice", "true_false", "fill_blank", "single_choice"]
    elif force_one_type == "true_false":
        fill_seq = ["single_choice", "multi_choice", "fill_blank", "single_choice"]
    elif force_one_type == "fill_blank":
        fill_seq = ["single_choice", "multi_choice", "true_false", "single_choice"]
    else:
        # coding / composite / short_answer 等重题仅放 1 道，其余用短客观题压低长度
        fill_seq = ["single_choice", "single_choice", "true_false", "fill_blank"]
    idx = 0
    while sum(plan_counts.values()) < k:
        t = fill_seq[idx % len(fill_seq)]
        plan_counts[t] = plan_counts.get(t, 0) + 1
        idx += 1
    return plan_counts


def build_prefix_doc(
    rng: random.Random,
    pool: dict[str, Any],
    *,
    k_min: int,
    k_max: int,
    ans_clip: int,
    focus_type: str | None = None,
    force_one_type: str | None = None,
    max_q_cost: int | None = None,
    type_caps: dict[str, int] | None = None,
    total_cost_cap: int | None = None,
    hard_exclude: set[str] | frozenset[str] = frozenset(),
    prefer_exclude: set[str] | frozenset[str] = frozenset(),
    ans_mode: str | None = None,
    allow_random_focus: bool = True,
    prefer_cheap: bool = False,
) -> tuple[str, list[dict], dict[str, Any], set[str], list[str]] | None:
    """生成一份通用题首内联答案卷，返回 (text, gold, layout, used_keys, markers_used)。"""
    k = rng.randint(k_min, k_max)
    if force_one_type is not None:
        plan = list(_coverage_plan(rng, k, force_one_type).items())
        paper_kind = f"coverage_{force_one_type}"
    elif focus_type is not None:
        plan = [(focus_type, k)]
        paper_kind = f"focused_{focus_type}"
    elif allow_random_focus and rng.random() < 0.30:
        t = rng.choice(TYPE_ORDER)
        plan = [(t, k)]
        paper_kind = f"focused_{t}"
    else:
        plan = _mixed_plan(rng, k)
        paper_kind = "mixed"

    paper_used: set[str] = set()
    chosen: list[dict] = []
    used_cost = 0

    def add_one(qt: str) -> bool:
        nonlocal used_cost
        if len(chosen) >= k:
            return False
        cap: int | None = None
        if type_caps is not None and qt in type_caps:
            cap = type_caps[qt]
        if max_q_cost is not None:
            cap = max_q_cost if cap is None else min(cap, max_q_cost)
        if total_cost_cap is not None:
            rem = total_cost_cap - used_cost
            if rem <= 0 and len(chosen) >= k_min:
                return False
            cap = rem if cap is None else min(cap, rem)
        q = _pick_one(
            rng, pool, qt, paper_used, hard_exclude, prefer_exclude,
            cap, prefer_cheap=prefer_cheap,
        )
        if q is None:
            return False
        c = q["_cost"]
        if total_cost_cap is not None and used_cost + c > total_cost_cap and len(chosen) >= k_min:
            return False
        chosen.append(q)
        paper_used.add(q["_nk"])
        used_cost += c
        return True

    for qt, cnt in plan:
        for _ in range(cnt):
            if not add_one(qt):
                break

    if len(chosen) < k:
        for qt in TYPE_ORDER:
            if len(chosen) >= k:
                break
            while len(chosen) < k:
                if not add_one(qt):
                    break

    if len(chosen) < k_min:
        return None

    qs = sorted(chosen, key=lambda q: TYPE_ORDER.index(q["type"]))
    if ans_mode is None:
        r = rng.random()
        ans_mode = "all" if r < 0.15 else ("none" if r < 0.30 else "partial")
    if ans_mode == "none":
        flags = [False] * len(qs)
    elif ans_mode == "all":
        flags = [bool(str(q.get("answer") or "").strip()) for q in qs]
    else:
        flags = [
            bool(str(q.get("answer") or "").strip()) and rng.random() < 0.65
            for q in qs
        ]
        answerable = [i for i, q in enumerate(qs) if str(q.get("answer") or "").strip()]
        if answerable and len(qs) >= 2:
            if not any(flags):
                flags[rng.choice(answerable)] = True
            if all(flags):
                flags[rng.randrange(len(qs))] = False

    cols = 1 if any(q["type"] in ("coding", "composite") for q in qs) else rng.choice([1, 1, 2])
    ns = rng.choice(NUM_SEEN)
    os_ = rng.choice(OPT_SEEN)
    opt_layout = rng.choice(["vertical", "vertical", "inline"])
    hf = rng.random() < 0.78
    title = f"{rng.choice(TITLES)}（{rng.choice(['A卷', 'B卷', '第一套', '综合卷'])}）"
    header = f"{title}  {rng.choice(SCHOOLS)}" if hf else None
    footer_fn = (lambda p: f"第 {p} 页") if hf else None

    cv = FastTextCanvas(cols, header, footer_fn, fs=9.8)
    cv.block(title, fs=14.0, gap=5)
    if rng.random() < 0.45:
        cv.block("姓名：________  学号：________  班级：________  得分：______", fs=9.2, gap=3)
        cv.block(
            f"注意事项：本卷共 {len(qs)} 题，满分 100 分，考试时间 120 分钟。请规范作答。",
            fs=9.0, gap=5,
        )

    marker_phase = rng.randrange(len(GENERIC_MARKERS))
    ans_counter = 0
    markers_used: list[str] = []
    gold: list[dict[str, Any]] = []
    prev_type: str | None = None
    sec_idx = 0

    for i, (q, has_a) in enumerate(zip(qs, flags), 1):
        qt = q["type"]
        if qt != prev_type:
            sec_title = f"{CN_NUMS[min(sec_idx, len(CN_NUMS) - 1)]}、{SECTION_TITLE[qt]}"
            cv.block(sec_title, fs=11.0, gap=3.5, keep_together=True)
            sec_idx += 1
            prev_type = qt

        a_inline = _inline_ans(q, ans_clip) if has_a else ""
        lab = ns.format(n=i)
        if a_inline:
            fmt = GENERIC_MARKERS[(marker_phase + ans_counter) % len(GENERIC_MARKERS)]
            marker = fmt.format(a=a_inline)
            markers_used.append(fmt)
            ans_counter += 1
            full_head = f"{lab} {marker} {q['stem']}"
        else:
            full_head = f"{lab} {q['stem']}"

        if qt == "coding":
            _format_code_aware_block(cv, full_head, indent=0.0, fs=9.5, gap=1.5)
        else:
            cv.block(full_head, gap=1.8)

        if qt in ("single_choice", "multi_choice"):
            opts = q.get("options") or {}
            vals = [str(v) for v in opts.values()]
            labs = [os_.format(k=k_) for k_ in opts.keys()]
            if vals:
                if opt_layout == "vertical" or max(len(v) for v in vals) > 22:
                    for l, v in zip(labs, vals):
                        cv.block(f"{l} {v}", indent=12.0, gap=0.3)
                else:
                    cv.block("    ".join(f"{l} {v}" for l, v in zip(labs, vals)), indent=12.0, gap=0.5)
        elif qt == "composite":
            for sq in q.get("sub_questions") or []:
                cv.block(f"{sq['sub_no']} {sq['stem']}", indent=10.0, gap=0.8)

        cv.y += 5.0
        gold.append(
            _gold_entry(i, q, ans_rendered=a_inline, exp_rendered="")
        )

    text = cv.get_text()
    layout = {
        "is_negative": False,
        "paper_kind": paper_kind,
        "cols": cols,
        "num": ns,
        "opt": os_,
        "opt_layout": opt_layout,
        "ans_mode": "generic_prefix_ans",
        "hf": hf,
        "pages": len(cv),
        "cross_page_forced": False,
        "types": dict(collections.Counter(q["type"] for q in qs)),
        "ocr_kind": "digital",
        "text_mode": "fast_virtual",
        "prefix_markers": sorted(set(markers_used)),
        "ans_plan": ans_mode,
    }
    return text, gold, layout, set(paper_used), markers_used


# ---------------------------------------------------------------------------
# v2/ds/train.jsonl 回放信息解析与记录构造
# ---------------------------------------------------------------------------
def load_train_infos(
    train_path: pathlib.Path,
    test_stem_keys: set[str],
    test_neg_keys: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = _load_jsonl(train_path)
    infos: list[dict[str, Any]] = []
    dropped: collections.Counter = collections.Counter()
    for idx, rec in enumerate(rows):
        msgs = rec.get("messages") or []
        if len(msgs) < 3:
            dropped["bad_msgs"] += 1
            continue
        layout = rec.get("meta", {}).get("layout", {})
        is_neg = bool(layout.get("is_negative", False))
        user_text = _sanitize_str(msgs[1]["content"])
        gold_json = _sanitize_str(msgs[-1]["content"])
        if not _clean_str(user_text) or not _clean_str(gold_json):
            dropped["dirty_ctrl"] += 1
            continue
        try:
            gold = json.loads(gold_json)
        except Exception:
            dropped["bad_json"] += 1
            continue
        if not isinstance(gold, list):
            dropped["not_list"] += 1
            continue
        if _has_leak_pattern(user_text):
            dropped["leak_pattern"] += 1
            continue
        if is_neg:
            nk = norm_key(user_text[:400])
            if nk in test_neg_keys:
                dropped["test_neg_overlap"] += 1
                continue
            stem_keys: tuple[str, ...] = ()
        else:
            stem_keys = tuple(
                norm_key(q.get("stem", "")) for q in gold if isinstance(q, dict)
            )
            if any(k and k in test_stem_keys for k in stem_keys):
                dropped["test_stem_overlap"] += 1
                continue
        infos.append(
            {
                "idx": idx,
                "rec": rec,
                "is_neg": is_neg,
                "ut": user_text,
                "gj": gold_json,
                "bs": gold_json.count("\\"),
                "layout": layout,
                "stem_keys": stem_keys,
                "neg_key": norm_key(user_text[:400]) if is_neg else "",
            }
        )
    return infos, dict(dropped)


def _clone_sft_with_source(rec: dict[str, Any], src: str) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    meta = out.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        out["meta"] = meta
    meta["v3_source"] = src
    return _sanitize_obj(out)


def make_grpo_record(
    user_text: str,
    gold_json: str,
    is_negative: bool,
    v3_source: str,
) -> dict[str, Any]:
    user_text = _sanitize_str(user_text)
    gold_json = _sanitize_str(gold_json)
    try:
        parsed = json.loads(gold_json)
    except Exception as exc:
        raise ValueError(f"gold_json 非严格 JSON: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError("gold_json 不是 JSON 数组")
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "gold_json": gold_json,
        "is_negative": bool(is_negative),
        "meta": {
            "v3_source": v3_source,
            "user_chars": len(user_text),
            "gold_chars": len(gold_json),
            "gold_backslashes": gold_json.count("\\"),
            "gold_q": len(parsed),
        },
    }


# ---------------------------------------------------------------------------
# SFT 通用题首内联答案增强卷
# ---------------------------------------------------------------------------
def generate_sft_generic(
    rng: random.Random,
    pool: dict[str, Any],
    hard_exclude: set[str],
    n_docs: int = 140,
) -> tuple[list[dict[str, Any]], set[str], collections.Counter, collections.Counter]:

    records: list[dict[str, Any]] = []
    used_persistent: set[str] = set()
    type_counter: collections.Counter = collections.Counter()
    marker_counter: collections.Counter = collections.Counter()

    n_noise = n_docs // 5  # 精确 20% 轻度 synthetic_ocr_noise
    noise_flags = [True] * n_noise + [False] * (n_docs - n_noise)
    rng.shuffle(noise_flags)

    for j in range(n_docs):
        # 前 14 份定向聚焦，保证 7 类题型各至少覆盖 2 份专项卷
        focus = TYPE_ORDER[j % 7] if j < 14 else None
        built = None
        for _attempt in range(60):
            built = build_prefix_doc(
                rng,
                pool,
                k_min=4,
                k_max=9,
                ans_clip=180,
                focus_type=focus,
                max_q_cost=1500,
                total_cost_cap=4600,
                hard_exclude=hard_exclude,
                prefer_exclude=used_persistent,
                ans_mode=None,
                allow_random_focus=True,
            )
            if built is not None:
                break
        if built is None:
            raise RuntimeError(f"SFT 通用题首卷 #{j} 采样失败")
        text, gold, layout, used_keys, markers_used = built

        if noise_flags[j]:
            text = synthetic_ocr_noise(text, rng)
            layout["ocr_kind"] = "synth_noise"
        else:
            layout["ocr_kind"] = "digital"

        rec = to_sft_record(text, gold, layout)
        rec["meta"]["v3_source"] = "generic_prefix_ans"
        records.append(rec)
        used_persistent.update(used_keys)
        for q in gold:
            type_counter[q["type"]] += 1
        marker_counter.update(markers_used)

    missing = [t for t in TYPE_ORDER if type_counter.get(t, 0) == 0]
    if missing:
        raise RuntimeError(f"SFT 通用题首卷未覆盖题型: {missing}")
    return records, used_persistent, type_counter, marker_counter


# ---------------------------------------------------------------------------
# SFT 分层回放选择
# ---------------------------------------------------------------------------
def select_sft_replay(
    rng: random.Random,
    infos: list[dict[str, Any]],
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    pos = [x for x in infos if not x["is_neg"]]
    neg = [x for x in infos if x["is_neg"]]

    # 1) 60 份高密度 LaTeX：按 gold_json 反斜杠数降序取前 150，随机抽 60
    pos_sorted = sorted(pos, key=lambda x: (-x["bs"], x["idx"]))
    top150 = pos_sorted[:150]
    latex_sel = rng.sample(top150, min(60, len(top150)))
    if len(latex_sel) < 60:
        raise RuntimeError(f"SFT latex 回放候选不足: {len(latex_sel)}")
    selected_idx = {x["idx"] for x in latex_sel}

    # 2) 25 份难负样本：按 category 轮转分层
    by_cat: dict[str, list[dict]] = collections.defaultdict(list)
    for x in neg:
        by_cat[str(x["layout"].get("category", "unknown"))].append(x)
    cats = sorted(by_cat)
    for c in cats:
        rng.shuffle(by_cat[c])
    neg_sel: list[dict] = []
    ptr = {c: 0 for c in cats}
    while len(neg_sel) < 25:
        progressed = False
        for c in cats:
            if len(neg_sel) >= 25:
                break
            arr = by_cat[c]
            if ptr[c] < len(arr):
                neg_sel.append(arr[ptr[c]])
                ptr[c] += 1
                progressed = True
        if not progressed:
            break
    if len(neg_sel) < 25:
        raise RuntimeError(f"SFT 负样本回放不足 25: {len(neg_sel)}")
    selected_idx.update(x["idx"] for x in neg_sel)

    # 3) 30 份真实 RapidOCR 正样本（不足则全部纳入，由常规正样本补齐）
    ocr_cands = [
        x for x in pos
        if x["layout"].get("ocr_kind") == "real_rapidocr" and x["idx"] not in selected_idx
    ]
    rng.shuffle(ocr_cands)
    ocr_sel = ocr_cands[:30]
    if len(ocr_sel) < 30:
        print(f"  [INFO] train real_rapidocr 正样本仅 {len(ocr_sel)} 条（不足 30），已全部纳入")
    selected_idx.update(x["idx"] for x in ocr_sel)

    # 4) 其余常规正样本（补齐至回放 120 份）：按 ans_mode 轮转分层
    need_reg = 120 - len(neg_sel) - len(ocr_sel)
    remaining = [x for x in pos if x["idx"] not in selected_idx]
    by_am: dict[str, list[dict]] = collections.defaultdict(list)
    for x in remaining:
        by_am[str(x["layout"].get("ans_mode", "unknown"))].append(x)
    ams = sorted(by_am)
    for a in ams:
        rng.shuffle(by_am[a])
    reg_sel: list[dict] = []
    ptr2 = {a: 0 for a in ams}
    while len(reg_sel) < need_reg:
        progressed = False
        for a in ams:
            if len(reg_sel) >= need_reg:
                break
            arr = by_am[a]
            if ptr2[a] < len(arr):
                reg_sel.append(arr[ptr2[a]])
                ptr2[a] += 1
                progressed = True
        if not progressed:
            break
    if len(reg_sel) < need_reg:
        raise RuntimeError(f"SFT 常规正样本回放不足 {need_reg}: {len(reg_sel)}")

    return latex_sel, neg_sel, ocr_sel, reg_sel


def build_sft_patch(
    rng: random.Random,
    q_pools: dict[str, dict[str, list[dict]]],
    infos: list[dict[str, Any]],
    test_stem_keys: set[str],
) -> dict[str, Any]:
    print("\n[STAGE 1] 生成 140 份通用题首内联答案增强卷（SFT）...")
    t0 = time.time()
    pool = _build_pool(q_pools["train"], test_stem_keys)
    generic_records, sft_generic_keys, type_counter, marker_counter = (
        generate_sft_generic(rng, pool, test_stem_keys, 140)
    )
    print(
        f"  [SFT] 通用题首卷 140 份完成，耗时 {time.time() - t0:.1f}s；"
        f"题型分布={ {t: type_counter.get(t, 0) for t in TYPE_ORDER} }；"
        f"标记使用={dict(marker_counter)}"
    )

    print("[STAGE 2] 选取 60 份高密度 LaTeX 专项回放卷 + 120 份分层回放样本...")
    latex_sel, neg_sel, ocr_sel, reg_sel = select_sft_replay(rng, infos)
    print(
        f"  [SFT] 回放: latex={len(latex_sel)} neg={len(neg_sel)} "
        f"real_ocr={len(ocr_sel)} regular={len(reg_sel)}"
    )

    records: list[dict[str, Any]] = list(generic_records)
    for x in latex_sel:
        records.append(_clone_sft_with_source(x["rec"], "latex_heavy_replay"))
    for x in neg_sel:
        records.append(_clone_sft_with_source(x["rec"], "negative_replay"))
    for x in ocr_sel:
        records.append(_clone_sft_with_source(x["rec"], "real_ocr_replay"))
    for x in reg_sel:
        records.append(_clone_sft_with_source(x["rec"], "regular_replay"))

    if len(records) != 320:
        raise RuntimeError(f"SFT 记录总数应为 320，实际 {len(records)}")
    rng.shuffle(records)
    records = [_sanitize_obj(r) for r in records]

    sft_all_stem_keys = set(sft_generic_keys)
    for x in list(latex_sel) + list(ocr_sel) + list(reg_sel):
        sft_all_stem_keys.update(x["stem_keys"])

    return {
        "records": records,
        "pool": pool,
        "sft_generic_keys": sft_generic_keys,
        "sft_all_stem_keys": sft_all_stem_keys,
        "type_counter": type_counter,
        "marker_counter": marker_counter,
        "latex": latex_sel,
        "neg": neg_sel,
        "ocr": ocr_sel,
        "regular": reg_sel,
    }


# ---------------------------------------------------------------------------
# GRPO 题池
# ---------------------------------------------------------------------------
def _complex_score(x: dict[str, Any]) -> int:
    layout = x["layout"]
    types = layout.get("types") or {}
    s = 0
    if layout.get("ocr_kind") == "real_rapidocr":
        s += 4
    if layout.get("ans_mode") in ("tail_by_section", "tail_chunk"):
        s += 4
    if layout.get("ans_mode") == "partial_answers":
        s += 3
    if layout.get("cross_page_forced"):
        s += 2
    if "composite" in types:
        s += 2
    if "coding" in types:
        s += 2
    if layout.get("ans_mode") in ("tail_dash", "tail_dot", "tail_grouped_exp"):
        s += 1
    return s


def select_grpo_replay(
    rng: random.Random,
    infos: list[dict[str, Any]],
) -> tuple[list[dict], list[dict], list[dict], list[str]]:
    pos = [x for x in infos if not x["is_neg"]]
    neg = [x for x in infos if x["is_neg"]]
    used_idx: set[int] = set()
    relax_log: list[str] = []

    # 1) 90 份高密度 LaTeX：gold_backslashes >= 45 优先，不足按反斜杠降序补齐
    def pick_latex(limit: int) -> list[dict]:
        cands = [
            x for x in pos
            if x["idx"] not in used_idx
            and len(x["ut"]) <= limit
            and len(x["gj"]) <= limit
        ]
        cands.sort(key=lambda x: (-x["bs"], x["idx"]))
        return cands[:90]

    latex_sel = pick_latex(LIMIT_STRICT)
    if len(latex_sel) < 90:
        print(
            f"  [INFO] GRPO latex_heavy 在 {LIMIT_STRICT} 下仅 {len(latex_sel)}/90，"
            f"放宽至 {LIMIT_RELAX}"
        )
        relax_log.append("latex_heavy")
        latex_sel = pick_latex(LIMIT_RELAX)
    if len(latex_sel) < 90:
        raise RuntimeError(f"GRPO latex_heavy 候选不足: {len(latex_sel)}")
    n_high = sum(1 for x in latex_sel if x["bs"] >= 45)
    print(f"  [GRPO] latex_heavy={len(latex_sel)}（其中 gold_backslashes>=45: {n_high}）")
    used_idx.update(x["idx"] for x in latex_sel)

    # 2) 50 份复杂答案/多题型/跨页/OCR 难卷
    def pick_complex(limit: int) -> list[dict]:
        cands = [
            x for x in pos
            if x["idx"] not in used_idx
            and len(x["ut"]) <= limit
            and len(x["gj"]) <= limit
        ]
        scored = [x for x in cands if _complex_score(x) > 0]
        rng.shuffle(scored)
        scored.sort(key=lambda x: -_complex_score(x))
        sel = scored[:50]
        if len(sel) < 50:
            chosen = {x["idx"] for x in sel}
            rest = [x for x in cands if x["idx"] not in chosen]
            rng.shuffle(rest)
            sel = sel + rest[: 50 - len(sel)]
        return sel

    complex_sel = pick_complex(LIMIT_STRICT)
    if len(complex_sel) < 50:
        print(
            f"  [INFO] GRPO complex_train 在 {LIMIT_STRICT} 下仅 {len(complex_sel)}/50，"
            f"放宽至 {LIMIT_RELAX}"
        )
        relax_log.append("complex_train")
        complex_sel = pick_complex(LIMIT_RELAX)
    if len(complex_sel) < 50:
        raise RuntimeError(f"GRPO complex_train 候选不足: {len(complex_sel)}")
    print(f"  [GRPO] complex_train={len(complex_sel)}")
    used_idx.update(x["idx"] for x in complex_sel)

    # 3) 60 份难负样本
    def pick_neg(limit: int) -> list[dict]:
        cands = [
            x for x in neg
            if len(x["ut"]) <= limit and len(x["gj"]) <= limit
        ]
        rng.shuffle(cands)
        return cands[:60]

    neg_sel = pick_neg(LIMIT_STRICT)
    if len(neg_sel) < 60:
        print(
            f"  [INFO] GRPO hard_negative 在 {LIMIT_STRICT} 下仅 {len(neg_sel)}/60，"
            f"放宽至 {LIMIT_RELAX}"
        )
        relax_log.append("hard_negative")
        neg_sel = pick_neg(LIMIT_RELAX)
    if len(neg_sel) < 60:
        raise RuntimeError(f"GRPO hard_negative 候选不足: {len(neg_sel)}")
    print(f"  [GRPO] hard_negative={len(neg_sel)}")

    return latex_sel, complex_sel, neg_sel, relax_log


def generate_grpo_generic(
    rng: random.Random,
    pool: dict[str, Any],
    hard_exclude: set[str],
    prefer_exclude: set[str],
    n_docs: int = 60,
) -> tuple[
    list[dict[str, Any]],
    set[str],
    collections.Counter,
    collections.Counter,
    list[str],
]:
    records: list[dict[str, Any]] = []
    used_persistent: set[str] = set(prefer_exclude)
    type_counter: collections.Counter = collections.Counter()
    marker_counter: collections.Counter = collections.Counter()
    relax_log: list[str] = []
    relaxed_docs = 0

    for j in range(n_docs):
        # 前 7 份强制覆盖 7 类题型（重题仅 1 道 + 短客观题，保证 <= 2400）
        force_t = TYPE_ORDER[j % 7] if j < 7 else None
        heavy = force_t in ("composite", "coding")
        selected: tuple[str, str, dict, set[str], list[str]] | None = None
        relaxed_here = False

        for limit, phase_tries in ((LIMIT_STRICT, 70), (LIMIT_RELAX, 70)):
            for attempt in range(phase_tries):
                use_force = force_t
                if use_force is not None and heavy:
                    total_cap = 2200 if limit == LIMIT_STRICT else 2600
                    caps = {
                        force_t: 1400,
                        "single_choice": 420,
                        "multi_choice": 420,
                        "true_false": 320,
                        "fill_blank": 420,
                    }
                    mqc = 1400
                    k_lo, k_hi = 4, 5
                elif use_force is not None:
                    total_cap = 1350 if limit == LIMIT_STRICT else 1700
                    caps = {
                        force_t: 420,
                        "single_choice": 420,
                        "multi_choice": 420,
                        "true_false": 320,
                        "fill_blank": 420,
                    }
                    mqc = 420
                    k_lo, k_hi = 4, 5
                else:
                    total_cap = 1350 if limit == LIMIT_STRICT else 1750
                    caps = None
                    mqc = 480 if limit == LIMIT_STRICT else 650
                    k_lo, k_hi = 4, 7

                built = build_prefix_doc(
                    rng,
                    pool,
                    k_min=k_lo,
                    k_max=k_hi,
                    ans_clip=110,
                    force_one_type=use_force,
                    max_q_cost=mqc,
                    type_caps=caps,
                    total_cost_cap=total_cap,
                    hard_exclude=hard_exclude,
                    prefer_exclude=used_persistent,
                    ans_mode=None,
                    allow_random_focus=False,
                    prefer_cheap=(attempt >= 8),
                )
                if built is None:
                    continue
                text, gold, layout, used_keys, markers_used = built
                user_text = _sanitize_str(text)
                gold_json = json.dumps(
                    _sanitize_obj(gold), ensure_ascii=False, separators=(",", ":")
                )
                if len(user_text) <= limit and len(gold_json) <= limit:
                    selected = (user_text, gold_json, layout, used_keys, markers_used)
                    relaxed_here = limit > LIMIT_STRICT
                    break
            if selected is not None:
                break

        if selected is None:
            # 最后兜底：不问答案、只取 4 道最便宜的题（含强制覆盖题型）
            built = build_prefix_doc(
                rng,
                pool,
                k_min=4,
                k_max=4,
                ans_clip=110,
                force_one_type=force_t,
                max_q_cost=None,
                type_caps=None,
                total_cost_cap=None,
                hard_exclude=hard_exclude,
                prefer_exclude=used_persistent,
                ans_mode="none",
                allow_random_focus=False,
                prefer_cheap=True,
            )
            if built is None:
                raise RuntimeError(f"GRPO 通用题首卷 #{j} 生成失败")
            text, gold, layout, used_keys, markers_used = built
            user_text = _sanitize_str(text)
            gold_json = json.dumps(
                _sanitize_obj(gold), ensure_ascii=False, separators=(",", ":")
            )
            if len(user_text) > LIMIT_RELAX or len(gold_json) > LIMIT_RELAX:
                raise RuntimeError(
                    f"GRPO 通用题首卷 #{j} 兜底仍超长: "
                    f"user={len(user_text)} gold={len(gold_json)}"
                )
            selected = (user_text, gold_json, layout, used_keys, markers_used)
            relaxed_here = True

        user_text, gold_json, layout, used_keys, markers_used = selected
        if relaxed_here:
            relaxed_docs += 1
        rec = make_grpo_record(user_text, gold_json, False, "generic_prefix_ans")
        records.append(rec)
        used_persistent.update(used_keys)
        for q in json.loads(gold_json):
            type_counter[q["type"]] += 1
        marker_counter.update(markers_used)

    missing = [t for t in TYPE_ORDER if type_counter.get(t, 0) == 0]
    if missing:
        raise RuntimeError(f"GRPO 通用题首卷未覆盖题型: {missing}")
    if relaxed_docs:
        relax_log.append("generic_prefix_ans")
        print(f"  [INFO] GRPO 通用题首卷有 {relaxed_docs} 份放宽至 {LIMIT_RELAX} 字符")
    return records, used_persistent, type_counter, marker_counter, relax_log


def build_grpo_pool(
    rng: random.Random,
    pool: dict[str, Any],
    infos: list[dict[str, Any]],
    sft_all_stem_keys: set[str],
    test_stem_keys: set[str],
) -> dict[str, Any]:
    print("\n[STAGE 3] 构建 v3_grpo_pool.jsonl（260 条，控长 <= 2400/2800）...")
    latex_sel, complex_sel, neg_sel, replay_relax = select_grpo_replay(rng, infos)

    print("  [GRPO] 生成 60 份通用题首内联答案短中卷...")
    t0 = time.time()
    gen_records, gen_keys, gen_types, gen_markers, gen_relax = generate_grpo_generic(
        rng, pool, test_stem_keys, sft_all_stem_keys, 60
    )
    overlap = len(gen_keys & sft_all_stem_keys)
    print(
        f"  [GRPO] 通用题首卷 60 份完成，耗时 {time.time() - t0:.1f}s；"
        f"题型分布={ {t: gen_types.get(t, 0) for t in TYPE_ORDER} }；"
        f"与 SFT 题干 norm_key 重叠={overlap}；标记使用={dict(gen_markers)}"
    )

    records: list[dict[str, Any]] = []
    for x in latex_sel:
        records.append(make_grpo_record(x["ut"], x["gj"], False, "latex_heavy"))
    for x in complex_sel:
        records.append(make_grpo_record(x["ut"], x["gj"], False, "complex_train"))
    for x in neg_sel:
        records.append(make_grpo_record(x["ut"], x["gj"], True, "hard_negative"))
    records.extend(gen_records)

    if len(records) != 260:
        raise RuntimeError(f"GRPO 记录总数应为 260，实际 {len(records)}")
    rng.shuffle(records)
    records = [_sanitize_obj(r) for r in records]
    return {
        "records": records,
        "latex": latex_sel,
        "complex": complex_sel,
        "neg": neg_sel,
        "generic": gen_records,
        "gen_types": gen_types,
        "gen_markers": gen_markers,
        "relax_log": replay_relax + gen_relax,
        "overlap_sft": overlap,
    }


# ---------------------------------------------------------------------------
# 强制防泄漏与质量校验
# ---------------------------------------------------------------------------
def verify() -> None:
    sft_path = V3_DS / "v3_sft_patch.jsonl"
    grpo_path = V3_DS / "v3_grpo_pool.jsonl"
    if not sft_path.exists() or not grpo_path.exists():
        raise FileNotFoundError("输出文件不存在，无法执行校验")

    test_stem_keys, test_neg_keys = load_test_leak_sets()
    print("\n" + "=" * 80)
    print("开始执行零泄漏与数据质量强制校验")
    print("=" * 80)
    print(
        f"测试集基线：正向题干唯一 norm_key={len(test_stem_keys)}，"
        f"负样本前缀唯一 norm_key={len(test_neg_keys)}（来自 4 个 test_*.jsonl）"
    )

    sft_rows = _load_jsonl(sft_path)
    grpo_rows = _load_jsonl(grpo_path)

    # ---------------- SFT 校验 ----------------
    sft_stats: dict[str, dict[str, Any]] = {}

    def _new_stat() -> dict[str, Any]:
        return {
            "n": 0,
            "neg": 0,
            "u": [],
            "g": [],
            "bs": [],
            "q": [],
            "types": collections.Counter(),
            "relaxed": 0,
        }

    sft_stem_overlap = 0
    sft_neg_overlap = 0
    sft_tabs = 0
    sft_ctrl = 0
    sft_json_bad = 0
    sft_leak = 0
    sft_meta_bad = 0
    sft_markers = {tok: 0 for tok in MARKER_TOKENS}

    for rec in sft_rows:
        msgs = rec.get("messages") or []
        if len(msgs) != 3 or [m.get("role") for m in msgs] != [
            "system", "user", "assistant",
        ]:
            raise AssertionError("SFT 消息结构非法（应为 system/user/assistant）")
        user_text = msgs[1]["content"]
        gold_json = msgs[2]["content"]
        meta = rec.get("meta") or {}
        layout = meta.get("layout") or {}
        is_neg = bool(layout.get("is_negative", False))
        src = str(meta.get("v3_source", "unknown"))
        st = sft_stats.setdefault(src, _new_stat())
        st["n"] += 1
        st["neg"] += int(is_neg)
        st["u"].append(len(user_text))
        st["g"].append(len(gold_json))
        st["bs"].append(gold_json.count("\\"))

        if (src == "negative_replay") != is_neg:
            sft_meta_bad += 1

        for s in (user_text, gold_json):
            sft_tabs += s.count("\t")
            sft_ctrl += len(CTRL_RE.findall(s))
        if _has_leak_pattern(user_text):
            sft_leak += 1

        if src == "generic_prefix_ans":
            for tok in MARKER_TOKENS:
                c = user_text.count(tok)
                if tok == "★":
                    c = c // 2
                sft_markers[tok] += c

        parsed: Any = None
        try:
            parsed = json.loads(gold_json)
        except Exception:
            parsed = None
        if not isinstance(parsed, list):
            sft_json_bad += 1
            parsed = []
        st["q"].append(len(parsed))

        if is_neg:
            if norm_key(user_text[:400]) in test_neg_keys:
                sft_neg_overlap += 1
        else:
            for q in parsed:
                if not isinstance(q, dict):
                    continue
                st["types"][q.get("type", "?")] += 1
                if norm_key(q.get("stem", "")) in test_stem_keys:
                    sft_stem_overlap += 1

    # ---------------- GRPO 校验 ----------------
    grpo_stats: dict[str, dict[str, Any]] = {}
    g_stem_overlap = 0
    g_neg_overlap = 0
    g_tabs = 0
    g_ctrl = 0
    g_json_bad = 0
    g_leak = 0
    g_meta_bad = 0
    g_len_violation = 0
    g_over_2400 = 0
    g_max_user = 0
    g_max_gold = 0
    g_markers = {tok: 0 for tok in MARKER_TOKENS}
    expected_meta_keys = {
        "v3_source", "user_chars", "gold_chars", "gold_backslashes", "gold_q",
    }

    for rec in grpo_rows:
        msgs = rec.get("messages") or []
        if len(msgs) != 2 or [m.get("role") for m in msgs] != ["system", "user"]:
            raise AssertionError("GRPO 消息结构非法（应为 system/user）")
        user_text = msgs[1]["content"]
        gold_json = rec.get("gold_json", "")
        is_neg = bool(rec.get("is_negative", False))
        meta = rec.get("meta") or {}
        src = str(meta.get("v3_source", "unknown"))
        st = grpo_stats.setdefault(src, _new_stat())
        st["n"] += 1
        st["neg"] += int(is_neg)
        st["u"].append(len(user_text))
        st["g"].append(len(gold_json))
        st["bs"].append(gold_json.count("\\"))
        g_max_user = max(g_max_user, len(user_text))
        g_max_gold = max(g_max_gold, len(gold_json))
        if len(user_text) > LIMIT_RELAX or len(gold_json) > LIMIT_RELAX:
            g_len_violation += 1
        if len(user_text) > LIMIT_STRICT or len(gold_json) > LIMIT_STRICT:
            g_over_2400 += 1
            st["relaxed"] += 1

        for s in (user_text, gold_json):
            g_tabs += s.count("\t")
            g_ctrl += len(CTRL_RE.findall(s))
        if _has_leak_pattern(user_text):
            g_leak += 1

        if src == "generic_prefix_ans":
            for tok in MARKER_TOKENS:
                c = user_text.count(tok)
                if tok == "★":
                    c = c // 2
                g_markers[tok] += c

        parsed: Any = None
        try:
            parsed = json.loads(gold_json)
        except Exception:
            parsed = None
        if not isinstance(parsed, list):
            g_json_bad += 1
            parsed = []
        st["q"].append(len(parsed))

        if (
            set(meta.keys()) != expected_meta_keys
            or meta.get("user_chars") != len(user_text)
            or meta.get("gold_chars") != len(gold_json)
            or meta.get("gold_backslashes") != gold_json.count("\\")
            or meta.get("gold_q") != len(parsed)
            or (src == "hard_negative") != is_neg
        ):
            g_meta_bad += 1

        if is_neg:
            if norm_key(user_text[:400]) in test_neg_keys:
                g_neg_overlap += 1
        else:
            for q in parsed:
                if not isinstance(q, dict):
                    continue
                st["types"][q.get("type", "?")] += 1
                if norm_key(q.get("stem", "")) in test_stem_keys:
                    g_stem_overlap += 1

    # ---------------- 统计输出 ----------------
    print("\n[统计 1] v3_sft_patch.jsonl 子集统计（总 %d 条）" % len(sft_rows))
    print(
        f"{'子集(v3_source)':<20}{'数量':>6}{'负样本':>7}"
        f"{'user均值/最大':>17}{'gold均值/最大':>17}{'反斜杠均值':>11}{'平均题数':>9}"
    )
    sft_order = [
        "generic_prefix_ans", "latex_heavy_replay", "negative_replay",
        "real_ocr_replay", "regular_replay",
    ]
    for src in sft_order + [s for s in sorted(sft_stats) if s not in sft_order]:
        st = sft_stats.get(src)
        if not st:
            continue
        n = st["n"]
        bs_mean = sum(st["bs"]) / n if n else 0.0
        q_mean = sum(st["q"]) / n if n else 0.0
        print(
            f"{src:<20}{n:>6}{st['neg']:>7}"
            f"{_fmt_stat(st['u']):>17}{_fmt_stat(st['g']):>17}"
            f"{bs_mean:>11.1f}{q_mean:>9.1f}"
        )
    sft_all_types: collections.Counter = collections.Counter()
    for st in sft_stats.values():
        sft_all_types.update(st["types"])
    sft_gen_types: collections.Counter = sft_stats.get(
        "generic_prefix_ans", {}
    ).get("types", collections.Counter())
    print("  全量题型分布:", dict(sft_all_types))
    print(
        "  通用题首卷 7 类题型分布:",
        {t: sft_gen_types.get(t, 0) for t in TYPE_ORDER},
    )
    print("  通用题首卷 4 种标记使用次数:", sft_markers)

    print("\n[统计 2] v3_grpo_pool.jsonl 子集统计（总 %d 条）" % len(grpo_rows))
    print(
        f"{'子集(v3_source)':<20}{'数量':>6}{'负样本':>7}"
        f"{'user均值/最大':>17}{'gold均值/最大':>17}{'反斜杠均值':>11}{'平均题数':>9}{'>2400':>7}"
    )
    grpo_order = ["latex_heavy", "generic_prefix_ans", "complex_train", "hard_negative"]
    for src in grpo_order + [s for s in sorted(grpo_stats) if s not in grpo_order]:
        st = grpo_stats.get(src)
        if not st:
            continue
        n = st["n"]
        bs_mean = sum(st["bs"]) / n if n else 0.0
        q_mean = sum(st["q"]) / n if n else 0.0
        print(
            f"{src:<20}{n:>6}{st['neg']:>7}"
            f"{_fmt_stat(st['u']):>17}{_fmt_stat(st['g']):>17}"
            f"{bs_mean:>11.1f}{q_mean:>9.1f}{st['relaxed']:>7}"
        )
    grpo_all_types: collections.Counter = collections.Counter()
    for st in grpo_stats.values():
        grpo_all_types.update(st["types"])
    grpo_gen_types: collections.Counter = grpo_stats.get(
        "generic_prefix_ans", {}
    ).get("types", collections.Counter())
    print("  全量题型分布:", dict(grpo_all_types))
    print(
        "  通用题首卷 7 类题型分布:",
        {t: grpo_gen_types.get(t, 0) for t in TYPE_ORDER},
    )
    print("  通用题首卷 4 种标记使用次数:", g_markers)
    print(
        f"  控长结果: user 最大={g_max_user}，gold 最大={g_max_gold}，"
        f"超过 {LIMIT_STRICT} 但 <= {LIMIT_RELAX} 的条数={g_over_2400}"
    )

    # ---------------- 强制断言 ----------------
    checks: list[tuple[str, Any, bool]] = [
        ("SFT 总数 == 320", len(sft_rows), len(sft_rows) == 320),
        (
            "SFT generic_prefix_ans == 140",
            sft_stats.get("generic_prefix_ans", {}).get("n", 0),
            sft_stats.get("generic_prefix_ans", {}).get("n", 0) == 140,
        ),
        (
            "SFT latex_heavy_replay == 60",
            sft_stats.get("latex_heavy_replay", {}).get("n", 0),
            sft_stats.get("latex_heavy_replay", {}).get("n", 0) == 60,
        ),
        (
            "SFT negative_replay == 25",
            sft_stats.get("negative_replay", {}).get("n", 0),
            sft_stats.get("negative_replay", {}).get("n", 0) == 25,
        ),
        (
            "SFT 通用题首卷覆盖全部 7 类题型",
            sorted(t for t in TYPE_ORDER if sft_gen_types.get(t, 0) > 0),
            all(sft_gen_types.get(t, 0) > 0 for t in TYPE_ORDER),
        ),
        ("SFT 正样本题干与 4 个测试集重叠数 == 0", sft_stem_overlap, sft_stem_overlap == 0),
        ("SFT 负样本前缀与 test_negative 重叠数 == 0", sft_neg_overlap, sft_neg_overlap == 0),
        ("SFT user/assistant 裸 \\t 数 == 0", sft_tabs, sft_tabs == 0),
        ("SFT ASCII<32 控制字符数（除 \\n） == 0", sft_ctrl, sft_ctrl == 0),
        ("SFT gold_json 严格解析为 list 失败数 == 0", sft_json_bad, sft_json_bad == 0),
        ("SFT test_unseen 题首【A】字面泄漏命中数 == 0", sft_leak, sft_leak == 0),
        ("SFT v3_source/is_negative 一致性错误数 == 0", sft_meta_bad, sft_meta_bad == 0),
        ("GRPO 总数 == 260", len(grpo_rows), len(grpo_rows) == 260),
        (
            "GRPO latex_heavy == 90",
            grpo_stats.get("latex_heavy", {}).get("n", 0),
            grpo_stats.get("latex_heavy", {}).get("n", 0) == 90,
        ),
        (
            "GRPO generic_prefix_ans == 60",
            grpo_stats.get("generic_prefix_ans", {}).get("n", 0),
            grpo_stats.get("generic_prefix_ans", {}).get("n", 0) == 60,
        ),
        (
            "GRPO complex_train == 50",
            grpo_stats.get("complex_train", {}).get("n", 0),
            grpo_stats.get("complex_train", {}).get("n", 0) == 50,
        ),
        (
            "GRPO hard_negative == 60",
            grpo_stats.get("hard_negative", {}).get("n", 0),
            grpo_stats.get("hard_negative", {}).get("n", 0) == 60,
        ),
        (
            "GRPO 通用题首卷覆盖全部 7 类题型",
            sorted(t for t in TYPE_ORDER if grpo_gen_types.get(t, 0) > 0),
            all(grpo_gen_types.get(t, 0) > 0 for t in TYPE_ORDER),
        ),
        ("GRPO 正样本题干与 4 个测试集重叠数 == 0", g_stem_overlap, g_stem_overlap == 0),
        ("GRPO 负样本前缀与 test_negative 重叠数 == 0", g_neg_overlap, g_neg_overlap == 0),
        ("GRPO 裸 \\t 数 == 0", g_tabs, g_tabs == 0),
        ("GRPO ASCII<32 控制字符数（除 \\n） == 0", g_ctrl, g_ctrl == 0),
        ("GRPO gold_json 严格解析失败/非 list 数 == 0", g_json_bad, g_json_bad == 0),
        ("GRPO test_unseen 题首【A】字面泄漏命中数 == 0", g_leak, g_leak == 0),
        ("GRPO 超 2800 字符硬上限条数 == 0", g_len_violation, g_len_violation == 0),
        ("GRPO meta 字段/统计一致性错误数 == 0", g_meta_bad, g_meta_bad == 0),
    ]

    print("\n[校验结果]")
    failed: list[str] = []
    for name, val, ok in checks:
        mark = "✓ PASS" if ok else "✗ FAIL"
        print(f"  [{mark}] {name}  (实际={val})")
        if not ok:
            failed.append(name)

    print("=" * 80)
    if failed:
        raise AssertionError("以下校验失败: " + "; ".join(failed))
    print("全部零泄漏与质量校验通过（PASS）✓")
    print("=" * 80)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    V3_DS.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    print(f"[INIT] V2={V2_ROOT}  V3={V3_ROOT}  seed={SEED}")
    q_pools, _n_pools = load_pools()
    print(
        "  [POOL] load_pools train 分片: "
        + str({k: len(v) for k, v in q_pools["train"].items()})
    )
    test_stem_keys, test_neg_keys = load_test_leak_sets()
    print(
        f"  [LEAK] 测试集基线: stems={len(test_stem_keys)} neg_prefix={len(test_neg_keys)}"
    )

    infos, dropped = load_train_infos(V2_DS / "train.jsonl", test_stem_keys, test_neg_keys)
    n_pos = sum(1 for x in infos if not x["is_neg"])
    n_neg = sum(1 for x in infos if x["is_neg"])
    print(f"  [DATA] train.jsonl 可用 {len(infos)} 条（正 {n_pos} / 负 {n_neg}），过滤统计={dropped}")

    sft_built = build_sft_patch(rng, q_pools, infos, test_stem_keys)
    grpo_built = build_grpo_pool(
        rng,
        sft_built["pool"],
        infos,
        sft_built["sft_all_stem_keys"],
        test_stem_keys,
    )

    sft_path = V3_DS / "v3_sft_patch.jsonl"
    grpo_path = V3_DS / "v3_grpo_pool.jsonl"
    with open(sft_path, "w", encoding="utf-8") as f:
        for rec in sft_built["records"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(grpo_path, "w", encoding="utf-8") as f:
        for rec in grpo_built["records"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"\n[SAVE] 已写入:\n  - {sft_path} ({len(sft_built['records'])} 条)\n"
        f"  - {grpo_path} ({len(grpo_built['records'])} 条)"
    )

    verify()
    print(f"\n[DONE] 总耗时 {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

