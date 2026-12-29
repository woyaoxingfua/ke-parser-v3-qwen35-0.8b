#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""绘制毕业论文级别的 7 张高清图表（300 DPI PNG + 矢量 PDF）。

数据输入：results/thesis_charts/*.csv（UTF-8-SIG）
输出目录：results/thesis_charts/figures/
依赖：Python 3.10+、标准库、matplotlib、numpy（不依赖 pandas / seaborn）

用法：
    python scripts/plot_thesis_charts.py
    python scripts/plot_thesis_charts.py --only fig1_5route_main_comparison
    python scripts/plot_thesis_charts.py --only fig1,fig4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")  # 无界面环境稳定出图
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

# -----------------------------------------------------------------------------
# 路径与全局配置
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DATA_DIR = ROOT_DIR / "results" / "thesis_charts"
OUT_DIR = DATA_DIR / "figures"
GGUF_DIR = ROOT_DIR / "results" / "gguf"

# 中文字体按优先级回退；axes.unicode_minus=False 保证负号正常显示
FONT_FAMILIES = ["Noto Sans SC", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILIES,
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelcolor": "#2B2F33",
        "axes.edgecolor": "#4A4F55",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": "#2F3337",
        "ytick.color": "#2F3337",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "text.color": "#222222",
        "hatch.linewidth": 0.8,
    }
)

# 学术期刊级色盲友好调色板（Okabe-Ito / Nature 风格柔和色）
COLORS = {
    "rules_v2": "#8C96A0",  # 中性灰
    "v1": "#C9A227",        # 琥珀黄（仅 single_choice 基准）
    "v2": "#4E79A7",        # 钢蓝
    "v2.1": "#F28E2B",      # 暖橙
    "v3": "#1F9D8B",        # 青绿（主推最终版）
    "Q8_0": "#1F9D8B",      # 与 v3 同色系：主部署量化
    "Q4_K_M": "#E15759",    # 警示红：轻量量化
    "VL": "#B07AA1",        # 紫：视觉端到端
}
GRID_COLOR = "#D9DDE2"
TEXT_DARK = "#222222"
TEXT_MUTED = "#5C646C"
RED_NOTE = "#B23A3A"

# -----------------------------------------------------------------------------
# VL 消融原始指标常量与动态读取
# 来源：
#   1) results/v3_ablation_report.md 第 9 节（口径说明与结论）
#   2) ../v2/results/res_vl_ccace.json 的 summary 字段：
#      pages / json_valid_rate / exact_count_rate / count_mae / sec_per_page
# 回退常量对应：30 张单页扫描原图、JSON 合法率 60.0%、
#               题数完全一致率 30.0%、MAE 3.433 题/页、57.5 s/页。
# 运行脚本时优先读取 res_vl_ccace.json 的实时值；文件不存在或字段缺失时回退。
# -----------------------------------------------------------------------------
VL_ABLATION_FALLBACK: dict[str, Any] = {
    "pages": 30,
    "json_valid": 0.60,      # 60.0%
    "exact_count": 0.30,     # 30.0%
    "count_mae": 3.433,      # 题/页
    "sec_per_page": 57.5,    # s/页
}
VL_ABLATION_JSON_CANDIDATES = [
    ROOT_DIR.parent / "v2" / "results" / "res_vl_ccace.json",
    (Path.cwd() / ".." / "v2" / "results" / "res_vl_ccace.json").resolve(),
]

# 题型顺序与中文标签（贯穿全文）
TYPE_ORDER = [
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "composite",
    "coding",
]
TYPE_LABELS_CN = {
    "single_choice": "单选",
    "multi_choice": "多选",
    "true_false": "判断",
    "fill_blank": "填空",
    "short_answer": "简答",
    "composite": "综合",
    "coding": "编程",
}

# 评测集展示配置（份数 / 题目数取自规格说明，与 CSV 一致）
SPLIT_INFO = {
    "test_seen": {"title": "test_seen", "docs": 150, "gold_q": 1232},
    "test_unseen": {"title": "test_unseen", "docs": 150, "gold_q": 1209},
    "test_real_ocr": {"title": "test_real_ocr", "docs": 100, "gold_q": 808},
}

# 三阶段 JSON 失败状态：顺序、展示标签与颜色语义（改善 / 退化 / 持续失败）
FAILURE_STATUS_STYLE = {
    "v2.1修复并保持": {"label": "[改善] v2.1 修复并保持", "color": "#1F9D8B"},
    "v2.1新增失败后v3修复": {"label": "[改善] v2.1 新增失败→v3 修复", "color": "#4E79A7"},
    "v3修复": {"label": "[改善] v3 修复", "color": "#6A9FC4"},
    "v2.1新增失败且v3仍失败": {"label": "[退化] v2.1 新增失败且 v3 仍失败", "color": "#E15759"},
    "v3新增失败": {"label": "[退化] v3 新增失败", "color": "#F28E2B"},
    "仍失败(三阶段均失败)": {"label": "[持续失败] 三阶段均失败", "color": "#8C96A0"},
}
FAILURE_STATUS_ORDER = list(FAILURE_STATUS_STYLE.keys())


# -----------------------------------------------------------------------------
# 通用辅助函数
# -----------------------------------------------------------------------------
def read_csv_rows(filename: str) -> list[dict[str, str]]:
    """读取 UTF-8-SIG CSV，返回去除首尾空白后的字典列表。"""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"缺少输入数据文件：{path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, str]] = []
        for raw in reader:
            row: dict[str, str] = {}
            for key, value in raw.items():
                if key is None:
                    continue
                row[key.strip()] = value.strip() if isinstance(value, str) else ""
            rows.append(row)
    return rows


def to_float(value: Any) -> float | None:
    """空字符串 / None / 非法值安全转 float。"""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip().replace(",", "").replace("%", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def to_int(value: Any) -> int | None:
    number = to_float(value)
    if number is None:
        return None
    try:
        return int(round(number))
    except (ValueError, OverflowError):
        return None


def to_bool(value: Any) -> bool | None:
    """空值安全的布尔解析。"""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "t"}:
        return True
    if text in {"false", "0", "no", "n", "f"}:
        return False
    return None


def fmt_pct_fraction(value: float | None, digits: int = 1, suffix: bool = True) -> str:
    """把 0–1 比例格式化为百分比数字字符串；空值返回 '—'。"""
    if value is None:
        return "—"
    text = f"{value * 100:.{digits}f}"
    return text + ("%" if suffix else "")


def fmt_pct_100(value: float | None, digits: int = 1, suffix: bool = True) -> str:
    """把已经是 0–100 的数值格式化为百分比字符串。"""
    if value is None:
        return "—"
    text = f"{value:.{digits}f}"
    return text + ("%" if suffix else "")


def fmt_signed(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}"


def safe_norm_rate(value: float | None) -> float | None:
    """将可能以 60.0 形式给出的百分比率统一到 0–1。"""
    if value is None:
        return None
    return value / 100.0 if value > 1.5 else value


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    """去除顶部/右侧边框，并把浅灰虚线网格放在图层下方。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in {"x", "y", "both"}:
        ax.grid(
            axis=grid_axis,
            color=GRID_COLOR,
            linestyle="--",
            linewidth=0.7,
            alpha=0.9,
            zorder=0,
        )
    else:
        ax.grid(False)


def label_bars_above(
    ax: plt.Axes,
    bars: Iterable[Any],
    texts: Iterable[str | None],
    fontsize: float = 6.6,
    rotation: float = 0,
    offset_pt: float = 3.0,
    color: str = TEXT_DARK,
    fontweight: str = "normal",
) -> None:
    """在柱子顶部添加数值标签（偏移以 point 计，适配不同量纲）。"""
    for bar, text in zip(bars, texts):
        if text is None:
            continue
        x = bar.get_x() + bar.get_width() / 2.0
        y = bar.get_height()
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(0, offset_pt),
            textcoords="offset points",
            ha="center",
            va="bottom",
            rotation=rotation,
            fontsize=fontsize,
            color=color,
            fontweight=fontweight,
            clip_on=False,
            zorder=6,
        )


def nice_upper(max_value: float, headroom: float = 0.16, step: float = 5.0) -> float:
    """按给定余量向上取整到 step 的倍数，防止标签顶到边框。"""
    if max_value <= 0:
        return step
    return math.ceil(max_value * (1.0 + headroom) / step) * step


def add_panel_heading(
    fig: plt.Figure,
    x: float,
    y: float,
    text: str,
    fontsize: float = 10.6,
    color: str = TEXT_DARK,
) -> None:
    """在图形坐标系中添加左对齐面板标题。"""
    fig.text(x, y, text, ha="left", va="center", fontsize=fontsize, fontweight="bold", color=color)


def save_figure(fig: plt.Figure, name: str) -> None:
    """同时保存 300 DPI PNG 与矢量 PDF，并打印路径和文件大小。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{name}.png"
    pdf_path = OUT_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close(fig)
    png_mb = png_path.stat().st_size / (1024 * 1024)
    pdf_kb = pdf_path.stat().st_size / 1024
    print(f"[OK] {name}")
    print(f"     PNG: {png_path}  ({png_mb:.2f} MB)")
    print(f"     PDF: {pdf_path}  ({pdf_kb:.1f} KB)")


def load_vl_ablation_metrics() -> dict[str, Any]:
    """从 ../v2/results/res_vl_ccace.json 动态读取 VL 消融指标；失败则回退常量。

    res_vl_ccace.json 的 summary 典型字段：
      pages, json_valid_rate, exact_count_rate, count_mae, sec_per_page, total_sec
    """
    metrics = dict(VL_ABLATION_FALLBACK)
    metrics["source"] = "results/v3_ablation_report.md（常量回退）"

    for candidate in VL_ABLATION_JSON_CANDIDATES:
        try:
            if not candidate.exists():
                continue
            raw = json.loads(candidate.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                continue
            summary = raw.get("summary")
            details = raw.get("details")
            updates: dict[str, Any] = {}

            if isinstance(summary, dict):
                pages = to_int(summary.get("pages"))
                if pages is not None and pages > 0:
                    updates["pages"] = pages

                jv = to_float(summary.get("json_valid_rate"))
                if jv is None:
                    jv = to_float(summary.get("json_valid"))
                jv = safe_norm_rate(jv)
                if jv is not None:
                    updates["json_valid"] = jv

                ec = to_float(summary.get("exact_count_rate"))
                if ec is None:
                    ec = to_float(summary.get("q_count_exact_rate"))
                ec = safe_norm_rate(ec)
                if ec is not None:
                    updates["exact_count"] = ec

                mae = to_float(summary.get("count_mae"))
                if mae is None:
                    mae = to_float(summary.get("mae"))
                if mae is not None:
                    updates["count_mae"] = mae

                spp = to_float(summary.get("sec_per_page"))
                total_sec = to_float(summary.get("total_sec"))
                if spp is None and total_sec is not None and pages:
                    spp = total_sec / pages
                if spp is not None:
                    updates["sec_per_page"] = spp

            # 若 summary 缺失，退而从 details 逐页计算
            if isinstance(details, list) and details and not updates:
                pages_n = len(details)
                json_flags: list[float] = []
                exact_flags: list[float] = []
                abs_errs: list[float] = []
                secs: list[float] = []
                for item in details:
                    if not isinstance(item, dict):
                        continue
                    ok = to_bool(item.get("json_ok"))
                    if ok is None:
                        ok = to_bool(item.get("json_valid_ok"))
                    if ok is not None:
                        json_flags.append(1.0 if ok else 0.0)
                    gold_q = to_float(item.get("gold_q"))
                    pred_q = to_float(item.get("pred_q"))
                    if gold_q is not None and pred_q is not None:
                        exact_flags.append(1.0 if gold_q == pred_q else 0.0)
                        abs_errs.append(abs(pred_q - gold_q))
                    sec = to_float(item.get("sec"))
                    if sec is not None:
                        secs.append(sec)
                if pages_n > 0:
                    updates["pages"] = pages_n
                if json_flags:
                    updates["json_valid"] = sum(json_flags) / len(json_flags)
                if exact_flags:
                    updates["exact_count"] = sum(exact_flags) / len(exact_flags)
                if abs_errs:
                    updates["count_mae"] = sum(abs_errs) / len(abs_errs)
                if secs:
                    updates["sec_per_page"] = sum(secs) / len(secs)

            if updates:
                metrics.update(updates)
                metrics["source"] = "v2/results/res_vl_ccace.json（动态读取）"
            break
        except Exception:
            # 动态读取失败时静默回退到常量，保证绘图不中断
            continue

    # 兜底校验，避免异常值进入图表
    if metrics.get("pages", 0) <= 0:
        metrics["pages"] = VL_ABLATION_FALLBACK["pages"]
    for key in ("json_valid", "exact_count", "count_mae", "sec_per_page"):
        if metrics.get(key) is None:
            metrics[key] = VL_ABLATION_FALLBACK[key]
    return metrics


def load_model_size_mib(quant: str) -> float:
    """读取 GGUF 文件大小（MiB）；不存在时回退到已知文件字节数。"""
    fallback_bytes = {
        "Q8_0": 811_846_688,
        "Q4_K_M": 534_707_232,
    }
    path = GGUF_DIR / f"ke-parser-v3-qwen35-0.8b-{quant}.gguf"
    try:
        if path.exists():
            return path.stat().st_size / (1024 * 1024)
    except OSError:
        pass
    return fallback_bytes.get(quant, 0) / (1024 * 1024)


# -----------------------------------------------------------------------------
# 图 1：五条路线主对比
# -----------------------------------------------------------------------------
def plot_fig1_5route_main_comparison() -> None:
    rows = read_csv_rows("main_5route_comparison.csv")
    by_key = {(r["split"], r["method"]): r for r in rows}

    route_specs = [
        # (CSV method, 图例标签, 颜色, hatch, 边框色, 边框线宽)
        ("rules_v2", "规则栈 v2 (rules_v2)", COLORS["rules_v2"], None, "#FFFFFF", 0.5),
        (
            "v1_qwen3_0.6b",
            "v1 (Qwen3-0.6B)*仅 single_choice 基准",
            COLORS["v1"],
            "//",
            "#6B5310",
            0.8,
        ),
        ("v2_qwen3.5_0.8b", "v2 (全参 SFT)", COLORS["v2"], None, "#FFFFFF", 0.5),
        ("v21_sft_patch", "v2.1 (位置增强 SFT)", COLORS["v2.1"], None, "#FFFFFF", 0.5),
        ("v3_sft_grpo", "v3 (SFT + GRPO 80步，主推)", COLORS["v3"], None, "#FFFFFF", 0.5),
    ]
    metrics = [
        ("f1", "F1"),
        ("stem_exact", "题干\n完全一致"),
        ("ans_acc", "答案\n准确"),
        ("json_valid", "JSON\n合法"),
    ]
    splits = ["test_seen", "test_unseen", "test_real_ocr"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.2))
    fig.subplots_adjust(left=0.055, right=0.988, top=0.80, bottom=0.21, wspace=0.22)
    fig.text(
        0.5,
        0.985,
        "图 1  五条路线主对比：规则栈、v1 基准、v2 SFT、v2.1 位置增强与 v3 GRPO",
        ha="center",
        va="top",
        fontsize=13.2,
        fontweight="bold",
    )

    for ax, split in zip(axes, splits):
        info = SPLIT_INFO[split]
        ax.set_title(
            f"{info['title']}（{info['docs']} 份 / {info['gold_q']} 题）",
            pad=10,
            fontsize=10.4,
        )

        present: list[tuple[tuple[Any, ...], list[float | None]]] = []
        for spec in route_specs:
            row = by_key.get((split, spec[0]))
            if not row:
                continue
            vals = [to_float(row.get(field)) for field, _ in metrics]
            # test_real_ocr 中 v1 为空行：四个指标全空则自动跳过
            if all(v is None for v in vals):
                continue
            present.append((spec, vals))

        n_routes = max(len(present), 1)
        total_width = 0.78
        bar_w = total_width / n_routes
        x = np.arange(len(metrics), dtype=float)

        for idx, (spec, vals) in enumerate(present):
            _, _, color, hatch, edge_color, edge_lw = spec
            offsets = x + (idx - (n_routes - 1) / 2.0) * bar_w
            heights = [v * 100.0 if v is not None else 0.0 for v in vals]
            bars = ax.bar(
                offsets,
                heights,
                width=bar_w * 0.92,
                color=color,
                edgecolor=edge_color,
                linewidth=edge_lw,
                hatch=hatch,
                zorder=3,
            )
            texts = [
                fmt_pct_fraction(v, digits=1, suffix=False) if v is not None else None
                for v in vals
            ]
            label_bars_above(
                ax,
                bars,
                texts,
                fontsize=6.0,
                rotation=90,
                offset_pt=2.4,
                color=TEXT_DARK,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in metrics], fontsize=8.4, linespacing=1.05)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.set_ylim(0.0, 118.0)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel("百分比 (%)", fontsize=9.0)
        style_axis(ax, grid_axis="y")

    # 统一图例置于图外顶部，避免遮挡数据
    legend_handles = [
        Patch(
            facecolor=spec[2],
            edgecolor=spec[4],
            linewidth=spec[5],
            hatch=spec[3],
            label=spec[1],
        )
        for spec in route_specs
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=5,
        columnspacing=1.4,
        handlelength=1.4,
        handletextpad=0.5,
    )

    # 底部汇总注释条：负样本抑制能力 + 口径说明（数值从 CSV 动态读取）
    neg_rows = {
        r["method"]: to_float(r.get("neg_fpr"))
        for r in rows
        if r.get("split") == "test_negative"
    }
    rules_neg = neg_rows.get("rules_v2")
    other_negs = [
        neg_rows.get("v2_qwen3.5_0.8b"),
        neg_rows.get("v21_sft_patch"),
        neg_rows.get("v3_sft_grpo"),
    ]
    if all(v is not None and abs(v) < 1e-12 for v in other_negs):
        other_neg_text = "v2 / v2.1 / v3 均为 0.0%"
        base_other = 0.0
    else:
        other_neg_text = "v2 / v2.1 / v3 分别为 " + " / ".join(
            fmt_pct_fraction(v, 1) for v in other_negs
        )
        base_other = other_negs[0] if other_negs and other_negs[0] is not None else 0.0
    drop_pp = (rules_neg - base_other) * 100.0 if rules_neg is not None else 0.0
    note_line1 = (
        "test_negative（100 篇负样本）抑制能力："
        f"rules_v2 误报率 {fmt_pct_fraction(rules_neg, 1)}，{other_neg_text}"
        f"（相对 rules_v2 下降 {drop_pp:.1f} pp）。"
    )
    note_line2 = (
        "注：v1（斜线柱）仅在 single_choice 合成数据上训练/评测（*），与其他路线口径不完全可比；"
        "柱顶数值单位为 %，越高越好。"
    )
    fig.text(
        0.5,
        0.062,
        note_line1 + "\n" + note_line2,
        ha="center",
        va="center",
        fontsize=8.4,
        linespacing=1.55,
        color="#2F3337",
        bbox=dict(
            boxstyle="round,pad=0.65",
            facecolor="#F5F6F8",
            edgecolor="#D5D9DE",
            linewidth=0.8,
        ),
    )

    save_figure(fig, "fig1_5route_main_comparison")


# -----------------------------------------------------------------------------
# 图 2：prefix_bracket 位置模式突破
# -----------------------------------------------------------------------------
def plot_fig2_prefix_bracket_breakthrough() -> None:
    mode_rows = read_csv_rows("unseen_ans_mode_evolution.csv")
    type_rows = read_csv_rows("unseen_prefix_bracket_x_type.csv")

    modes = ["prefix_bracket", "tail_grouped_exp", "partial_answers", "tail_table"]
    mode_tick_labels = {
        "prefix_bracket": "prefix_bracket\n(括号前缀)",
        "tail_grouped_exp": "tail_grouped_exp\n(尾部组化)",
        "partial_answers": "partial_answers\n(部分答案)",
        "tail_table": "tail_table\n(尾部表格)",
    }
    routes = [
        ("rules_v2", "规则栈 v2", COLORS["rules_v2"]),
        ("v2", "v2", COLORS["v2"]),
        ("v2.1", "v2.1", COLORS["v2.1"]),
        ("v3", "v3（主推）", COLORS["v3"]),
    ]

    mode_lookup: dict[tuple[str, str], dict[str, str]] = {}
    for r in mode_rows:
        mode_lookup[(r.get("ans_mode", ""), r.get("method", ""))] = r

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.subplots_adjust(left=0.058, right=0.985, top=0.85, bottom=0.185, wspace=0.20)
    fig.text(
        0.5,
        0.985,
        "图 2  prefix_bracket 位置模式突破：通用位置增强 SFT 与 GRPO 的协同收益",
        ha="center",
        va="top",
        fontsize=13.4,
        fontweight="bold",
    )

    # ---------------- 左图：4 种答案位置模式 ----------------
    ax_l.set_title("test_unseen：4 种答案位置模式的答案准确率", pad=10, fontsize=10.4)
    x_l = np.arange(len(modes), dtype=float)
    bar_w_l = 0.195
    highlight_top = 104.0

    # 高亮框置于 prefix_bracket（第 0 组）后方
    ax_l.add_patch(
        Rectangle(
            (-0.47, 0.0),
            0.94,
            highlight_top,
            facecolor=COLORS["v3"],
            alpha=0.065,
            edgecolor=COLORS["v3"],
            linewidth=1.7,
            linestyle="--",
            zorder=0.6,
            clip_on=False,
        )
    )

    prefix_vals: dict[str, float | None] = {}
    for idx, (method, _, color) in enumerate(routes):
        offsets = x_l + (idx - (len(routes) - 1) / 2.0) * bar_w_l
        vals: list[float] = []
        texts: list[str | None] = []
        for mode in modes:
            row = mode_lookup.get((mode, method), {})
            v = to_float(row.get("ans_acc"))
            vals.append(v * 100.0 if v is not None else 0.0)
            texts.append(fmt_pct_fraction(v, 1, False) if v is not None else None)
            if mode == "prefix_bracket":
                prefix_vals[method] = v
        bars = ax_l.bar(
            offsets,
            vals,
            width=bar_w_l * 0.90,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.55,
            zorder=3,
        )
        label_bars_above(
            ax_l,
            bars,
            texts,
            fontsize=6.3,
            rotation=90,
            offset_pt=2.4,
            color=TEXT_DARK,
        )

    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels([mode_tick_labels[m] for m in modes], fontsize=8.4, linespacing=1.15)
    ax_l.tick_params(axis="x", length=0, pad=5)
    ax_l.set_ylim(0.0, 132.0)
    ax_l.set_yticks(np.arange(0, 121, 20))
    ax_l.set_ylabel("答案准确率 (%)", fontsize=9.2)
    style_axis(ax_l, grid_axis="y")

    # 箭头标注：20.7% → 77.2% → 81.9% (+61.2 pp)
    v2_p = prefix_vals.get("v2")
    v21_p = prefix_vals.get("v2.1")
    v3_p = prefix_vals.get("v3")
    if v2_p is not None and v21_p is not None and v3_p is not None:
        gain = (v3_p - v2_p) * 100.0
        callout = (
            f"{fmt_pct_fraction(v2_p, 1)} → {fmt_pct_fraction(v21_p, 1)} → "
            f"{fmt_pct_fraction(v3_p, 1)}  (+{gain:.1f} pp)"
        )
        ax_l.annotate(
            callout,
            xy=(0.2925, v3_p * 100.0 + 13.0),
            xytext=(1.02, 120.5),
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#0E5F55",
            bbox=dict(
                boxstyle="round,pad=0.38",
                facecolor="#FFFFFF",
                edgecolor=COLORS["v3"],
                linewidth=1.2,
                alpha=0.96,
            ),
            arrowprops=dict(
                arrowstyle="-|>",
                color=COLORS["v3"],
                linewidth=1.5,
                connectionstyle="arc3,rad=-0.22",
                shrinkA=4,
                shrinkB=3,
            ),
            zorder=8,
        )

    # ---------------- 右图：prefix_bracket 按题型分解 ----------------
    prefix_meta = next(
        (r for r in mode_rows if r.get("ans_mode") == "prefix_bracket"), {}
    )
    prefix_docs = to_int(prefix_meta.get("docs")) or 28
    prefix_gold = to_int(prefix_meta.get("gold_q")) or 232
    ax_r.set_title(
        f"prefix_bracket 按题型分解（{prefix_docs} 篇 / {prefix_gold} 题）",
        pad=10,
        fontsize=10.4,
    )

    type_lookup: dict[tuple[str, str], dict[str, str]] = {}
    for r in type_rows:
        if r.get("ans_mode") == "prefix_bracket":
            type_lookup[(r.get("type", ""), r.get("method", ""))] = r

    right_methods = [
        ("v2", "v2", COLORS["v2"]),
        ("v2.1", "v2.1", COLORS["v2.1"]),
        ("v3", "v3（主推）", COLORS["v3"]),
    ]
    x_r = np.arange(len(TYPE_ORDER), dtype=float)
    bar_w_r = 0.24

    # 前 3 类（单选 / 多选 / 判断）浅色高亮
    ax_r.add_patch(
        Rectangle(
            (-0.5, 0.0),
            3.0,
            106.0,
            facecolor=COLORS["v2.1"],
            alpha=0.065,
            edgecolor=COLORS["v2.1"],
            linewidth=1.4,
            linestyle="--",
            zorder=0.6,
            clip_on=False,
        )
    )

    for idx, (method, _, color) in enumerate(right_methods):
        offsets = x_r + (idx - (len(right_methods) - 1) / 2.0) * bar_w_r
        vals: list[float] = []
        texts: list[str | None] = []
        for qtype in TYPE_ORDER:
            row = type_lookup.get((qtype, method), {})
            v = to_float(row.get("ans_acc"))
            vals.append(v * 100.0 if v is not None else 0.0)
            texts.append(fmt_pct_fraction(v, 1, False) if v is not None else None)
        bars = ax_r.bar(
            offsets,
            vals,
            width=bar_w_r * 0.90,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.55,
            zorder=3,
        )
        label_bars_above(
            ax_r,
            bars,
            texts,
            fontsize=6.2,
            rotation=90,
            offset_pt=2.2,
            color=TEXT_DARK,
        )

    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels(
        [TYPE_LABELS_CN[t] for t in TYPE_ORDER], fontsize=8.8, fontweight="bold"
    )
    ax_r.tick_params(axis="x", length=0, pad=5)
    ax_r.set_ylim(0.0, 133.0)
    ax_r.set_yticks(np.arange(0, 101, 20))
    ax_r.set_ylabel("答案准确率 (%)", fontsize=9.2)
    style_axis(ax_r, grid_axis="y")

    # 顶部说明：单选/多选/判断从 0% 逆转
    first3 = ["single_choice", "multi_choice", "true_false"]
    v2_first3 = [to_float(type_lookup.get((t, "v2"), {}).get("ans_acc")) for t in first3]
    v3_first3 = [to_float(type_lookup.get((t, "v3"), {}).get("ans_acc")) for t in first3]
    if all(v is not None and abs(v) < 1e-12 for v in v2_first3):
        v2_txt = "均为 0.0%"
    else:
        v2_txt = "为 " + " / ".join(fmt_pct_fraction(v, 1) for v in v2_first3)
    v3_txt = " / ".join(fmt_pct_fraction(v, 1) for v in v3_first3)
    callout_r = f"单选 / 多选 / 判断：v2 {v2_txt}\n→ v3 达 {v3_txt}"
    ax_r.text(
        1.0,
        119.5,
        callout_r,
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#6B3F00",
        linespacing=1.25,
        bbox=dict(
            boxstyle="round,pad=0.36",
            facecolor="#FFFFFF",
            edgecolor=COLORS["v2.1"],
            linewidth=1.2,
            alpha=0.96,
        ),
        zorder=8,
    )

    legend_handles = [Patch(facecolor=color, label=label) for _, label, color in routes]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=4,
        columnspacing=1.8,
        handlelength=1.3,
        handletextpad=0.5,
    )

    save_figure(fig, "fig2_prefix_bracket_breakthrough")


# -----------------------------------------------------------------------------
# 图 3：真实 OCR 选项排版演进 + 分题型热力图
# -----------------------------------------------------------------------------
def plot_fig3_real_ocr_and_per_type() -> None:
    opts_rows = read_csv_rows("real_ocr_opts_evolution.csv")
    type_rows = read_csv_rows("per_type_5route.csv")

    layouts = ["inline", "vertical", "all"]
    layout_cn = {"inline": "行内 options", "vertical": "纵向 options", "all": "全部"}
    methods = [
        ("v2", "v2", COLORS["v2"]),
        ("v2.1", "v2.1", COLORS["v2.1"]),
        ("v3", "v3（主推）", COLORS["v3"]),
    ]
    opts_lookup: dict[tuple[str, str], dict[str, str]] = {}
    for r in opts_rows:
        opts_lookup[(r.get("opt_layout", ""), r.get("method", ""))] = r

    fig = plt.figure(figsize=(14.0, 5.6))
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 1.36],
        wspace=0.24,
        left=0.058,
        right=0.985,
        top=0.82,
        bottom=0.195,
    )
    left_gs = outer[0].subgridspec(2, 1, hspace=0.18)
    ax_top = fig.add_subplot(left_gs[0])
    ax_bot = fig.add_subplot(left_gs[1], sharex=ax_top)
    ax_heat = fig.add_subplot(outer[1])

    fig.text(
        0.5,
        0.985,
        "图 3  真实 OCR 选项排版演进与分题型答案准确率热力图",
        ha="center",
        va="top",
        fontsize=13.4,
        fontweight="bold",
    )
    # 左列 / 右列面板标题（固定位置，按 gridspec 宽度估算）
    add_panel_heading(
        fig,
        0.058,
        0.895,
        "A. test_real_ocr 选项排版演进（opts_exact 与 ans_acc）",
        fontsize=10.4,
    )
    add_panel_heading(
        fig,
        0.508,
        0.895,
        "B. 3 个测试集 × 7 题型答案准确率热力图（v2 / v2.1 / v3）",
        fontsize=10.4,
    )

    # ---------------- 左图：上下两个小面板 ----------------
    x_left = np.arange(len(layouts), dtype=float)
    bar_w_left = 0.24
    layout_tick_labels: list[str] = []
    for layout in layouts:
        meta = next(
            (r for r in opts_rows if r.get("opt_layout") == layout),
            {},
        )
        docs = meta.get("docs", "")
        choice_gold = meta.get("choice_gold", "")
        if layout == "all":
            layout_tick_labels.append(f"全部\n（{docs} 篇 / {choice_gold} 选项）")
        else:
            layout_tick_labels.append(
                f"{layout_cn[layout]}\n（{docs} 篇 / {choice_gold} 选项）"
            )

    def draw_left_panel(
        ax: plt.Axes,
        field: str,
        title: str,
        show_xticklabels: bool,
    ) -> None:
        all_values: list[float] = []
        for idx, (method, _, color) in enumerate(methods):
            offsets = x_left + (idx - (len(methods) - 1) / 2.0) * bar_w_left
            heights: list[float] = []
            texts: list[str | None] = []
            for layout in layouts:
                row = opts_lookup.get((layout, method), {})
                v = to_float(row.get(field))
                heights.append(v * 100.0 if v is not None else 0.0)
                texts.append(fmt_pct_fraction(v, 1, False) if v is not None else None)
                if v is not None:
                    all_values.append(v * 100.0)
            bars = ax.bar(
                offsets,
                heights,
                width=bar_w_left * 0.90,
                color=color,
                edgecolor="#FFFFFF",
                linewidth=0.6,
                zorder=3,
            )
            label_bars_above(
                ax,
                bars,
                texts,
                fontsize=6.9,
                rotation=0,
                offset_pt=2.6,
                color=TEXT_DARK,
            )

        ax.set_title(title, loc="left", pad=6, fontsize=9.6, fontweight="bold")
        max_val = max(all_values) if all_values else 0.0
        ax.set_ylim(0.0, nice_upper(max_val, headroom=0.15, step=5.0))
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_ylabel("百分比 (%)", fontsize=8.8)
        ax.set_xticks(x_left)
        if show_xticklabels:
            ax.set_xticklabels(layout_tick_labels, fontsize=8.3, linespacing=1.2)
            ax.tick_params(axis="x", length=0, pad=5)
        else:
            ax.tick_params(axis="x", labelbottom=False, length=0)
        style_axis(ax, grid_axis="y")

    draw_left_panel(ax_top, "opts_exact", "opts_exact：选项完全一致率 (%)", False)
    draw_left_panel(ax_bot, "ans_acc", "ans_acc：答案准确率 (%)", True)

    # ---------------- 右图：7 题型 × 9 列热力图 ----------------
    hm_methods = ["v2", "v2.1", "v3"]
    hm_splits = ["test_seen", "test_unseen", "test_real_ocr"]
    type_lookup = {
        (r.get("split", ""), r.get("type", ""), r.get("method", "")): to_float(
            r.get("ans_acc")
        )
        for r in type_rows
    }
    n_rows = len(TYPE_ORDER)
    n_cols = len(hm_splits) * len(hm_methods)
    matrix = np.full((n_rows, n_cols), np.nan, dtype=float)
    for ci, split in enumerate(hm_splits):
        for mi, method in enumerate(hm_methods):
            col = ci * len(hm_methods) + mi
            for ri, qtype in enumerate(TYPE_ORDER):
                val = type_lookup.get((split, qtype, method))
                if val is not None:
                    matrix[ri, col] = val * 100.0

    im = ax_heat.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=100.0,
        aspect="auto",
        interpolation="nearest",
    )

    ax_heat.set_yticks(np.arange(n_rows))
    ax_heat.set_yticklabels(
        [TYPE_LABELS_CN[t] for t in TYPE_ORDER], fontsize=8.6, fontweight="bold"
    )
    ax_heat.set_xticks(np.arange(n_cols))
    ax_heat.set_xticklabels(hm_methods * len(hm_splits), fontsize=8.2)
    for idx, label in enumerate(ax_heat.get_xticklabels()):
        if idx % 3 == 2:
            label.set_fontweight("bold")
    ax_heat.tick_params(axis="x", length=0, pad=4)
    ax_heat.tick_params(axis="y", length=0, pad=4)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    # 三个测试集分组标题（置于热力图上方）
    for ci, split in enumerate(hm_splits):
        center = ci * 3 + 1.0
        ax_heat.text(
            center,
            1.028,
            split,
            transform=ax_heat.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9.4,
            fontweight="bold",
            color=TEXT_DARK,
        )

    # 单元格内百分比数字，深色格用白字
    for ri in range(n_rows):
        for ci in range(n_cols):
            val = matrix[ri, ci]
            if not np.isfinite(val):
                continue
            text_color = "#FFFFFF" if val >= 68.0 else "#182A33"
            ax_heat.text(
                ci,
                ri,
                f"{val:.1f}",
                ha="center",
                va="center",
                fontsize=8.0,
                color=text_color,
                fontweight="bold" if ci % 3 == 2 else "normal",
                zorder=6,
            )

    # 白色细网格 + 测试集分隔线
    ax_heat.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax_heat.set_axisbelow(False)
    ax_heat.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.2, zorder=5)
    ax_heat.tick_params(which="minor", bottom=False, left=False)
    for sep in (2.5, 5.5):
        ax_heat.axvline(sep, color="#FFFFFF", linewidth=4.2, zorder=7)
        ax_heat.axvline(sep, color="#4A4F55", linewidth=0.75, zorder=8)

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.034, pad=0.022, aspect=26)
    cbar.set_label("答案准确率 (%)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=7.8, length=2)
    cbar.outline.set_visible(False)
    cbar.set_ticks(np.arange(0, 101, 20))

    legend_handles = [Patch(facecolor=color, label=label) for _, label, color in methods]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=3,
        columnspacing=2.0,
        handlelength=1.3,
        handletextpad=0.5,
    )

    save_figure(fig, "fig3_real_ocr_and_per_type")


# -----------------------------------------------------------------------------
# 图 4：两阶段消融变化量（水平双向条形图）
# -----------------------------------------------------------------------------
def plot_fig4_delta_ablation() -> None:
    rows = read_csv_rows("delta_v2_v21_v3.csv")
    delta_lookup: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        delta_lookup[(r.get("split", ""), r.get("metric", ""))] = r

    metric_order = [
        ("f1", "F1"),
        ("recall", "召回率"),
        ("stem_exact", "题干完全一致"),
        ("opts_exact", "选项完全一致"),
        ("comp_sub_ok", "综合题子问"),
        ("code_ok", "代码规范"),
        ("ans_acc", "答案准确"),
        ("json_valid", "JSON 合法"),
    ]
    splits = ["test_seen", "test_unseen", "test_real_ocr"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2))
    fig.subplots_adjust(left=0.105, right=0.988, top=0.82, bottom=0.205, wspace=0.10)
    fig.text(
        0.5,
        0.985,
        "图 4  两阶段消融变化量：v2→v2.1（SFT 补丁）与 v2.1→v3（GRPO 80 步）",
        ha="center",
        va="top",
        fontsize=13.2,
        fontweight="bold",
    )

    y = np.arange(len(metric_order), dtype=float)
    bar_h = 0.34
    color_stage1 = COLORS["v2.1"]
    color_stage2 = COLORS["v3"]

    for ax_idx, (ax, split) in enumerate(zip(axes, splits)):
        info = SPLIT_INFO[split]
        ax.set_title(
            f"{info['title']}（{info['docs']} 份 / {info['gold_q']} 题）",
            pad=9,
            fontsize=10.2,
        )

        vals_stage1: list[float | None] = []
        vals_stage2: list[float | None] = []
        for metric, _ in metric_order:
            row = delta_lookup.get((split, metric), {})
            vals_stage1.append(to_float(row.get("delta_v2_to_v21_pp")))
            vals_stage2.append(to_float(row.get("delta_v21_to_v3_pp")))

        valid_abs = [abs(v) for v in vals_stage1 + vals_stage2 if v is not None]
        max_abs = max(valid_abs) if valid_abs else 1.0
        lim = max(1.0, max_abs * 1.36)

        heights1 = [v if v is not None else 0.0 for v in vals_stage1]
        heights2 = [v if v is not None else 0.0 for v in vals_stage2]
        ax.barh(
            y - 0.18,
            heights1,
            height=bar_h,
            color=color_stage1,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        ax.barh(
            y + 0.18,
            heights2,
            height=bar_h,
            color=color_stage2,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )

        # 加粗零线（垂直虚线）
        ax.axvline(0.0, color="#222222", linewidth=1.5, linestyle="--", zorder=4)
        ax.set_xlim(-lim, lim)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.set_ylim(len(metric_order) - 0.5, -0.62)
        ax.set_yticks(y)
        if ax_idx == 0:
            ax.set_yticklabels([label for _, label in metric_order], fontsize=8.8)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_xlabel("变化量（百分点 pp）", fontsize=8.8, labelpad=4)
        ax.tick_params(axis="x", labelsize=8.0)
        style_axis(ax, grid_axis="x")

        # 柱端带正负号的数值标签
        offset = lim * 0.022
        for metric_idx in range(len(metric_order)):
            v1 = vals_stage1[metric_idx]
            if v1 is not None:
                x_text = v1 + offset if v1 >= 0 else v1 - offset
                ax.text(
                    x_text,
                    y[metric_idx] - 0.18,
                    fmt_signed(v1, 2),
                    ha="left" if v1 >= 0 else "right",
                    va="center",
                    fontsize=6.2,
                    color=TEXT_DARK,
                    zorder=6,
                    clip_on=False,
                )
            v2 = vals_stage2[metric_idx]
            if v2 is not None:
                x_text = v2 + offset if v2 >= 0 else v2 - offset
                ax.text(
                    x_text,
                    y[metric_idx] + 0.18,
                    fmt_signed(v2, 2),
                    ha="left" if v2 >= 0 else "right",
                    va="center",
                    fontsize=6.2,
                    color=TEXT_DARK,
                    zorder=6,
                    clip_on=False,
                )

    legend_handles = [
        Patch(facecolor=color_stage1, label="v2 → v2.1（SFT 补丁）"),
        Patch(facecolor=color_stage2, label="v2.1 → v3（GRPO 80 步）"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=2,
        columnspacing=2.2,
        handlelength=1.4,
        handletextpad=0.5,
    )

    save_figure(fig, "fig4_delta_ablation")


# -----------------------------------------------------------------------------
# 图 5：视觉端到端 VL vs OCR 纯文本主路径
# -----------------------------------------------------------------------------
def plot_fig5_vl_vs_ocr_text() -> None:
    rows = read_csv_rows("vl_ablation_vs_v3.csv")
    by_method = {r.get("method", ""): r for r in rows}
    vl_metrics = load_vl_ablation_metrics()
    v2_row = by_method.get("v2_ocr_text", {})
    v3_row = by_method.get("v3_ocr_text", {})

    # VL 指标：优先实时读取 res_vl_ccace.json，否则使用顶部常量回退
    vl_json = vl_metrics["json_valid"]
    vl_exact = vl_metrics["exact_count"]
    vl_mae = vl_metrics["count_mae"]
    vl_sec = vl_metrics["sec_per_page"]
    vl_pages = vl_metrics["pages"]

    # OCR 纯文本指标：来自 vl_ablation_vs_v3.csv
    v2_json = to_float(v2_row.get("json_valid"))
    v3_json = to_float(v3_row.get("json_valid"))
    v3_f1 = to_float(v3_row.get("f1"))
    v3_stem = to_float(v3_row.get("stem_exact"))
    v3_ans = to_float(v3_row.get("ans_acc"))
    v2_sec = to_float(v2_row.get("sec_per_doc"))
    v3_sec = to_float(v3_row.get("sec_per_doc"))
    ocr_docs = to_int(v3_row.get("docs")) or 100
    ocr_gold_q = to_int(v3_row.get("gold_q")) or 808

    # 空值安全兜底（正常情况下 CSV 字段完整）
    v2_json = v2_json if v2_json is not None else 0.95
    v3_json = v3_json if v3_json is not None else 0.98
    v3_f1 = v3_f1 if v3_f1 is not None else 0.9843
    v3_stem = v3_stem if v3_stem is not None else 0.9493
    v3_ans = v3_ans if v3_ans is not None else 0.965
    v2_sec = v2_sec if v2_sec is not None else 18.97
    v3_sec = v3_sec if v3_sec is not None else 6.26

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.8))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.78, bottom=0.235, wspace=0.30)
    fig.text(
        0.5,
        0.988,
        "图 5  视觉端到端（VL）与 OCR 纯文本主路径对比",
        ha="center",
        va="top",
        fontsize=13.4,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.905,
        f"口径警示：不同测试集，仅作量级与耗时对比 ｜ VL = {vl_pages} 张单页扫描原图；"
        f"OCR 纯文本 = {ocr_docs} 份真实整卷（{ocr_gold_q} 题）",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=RED_NOTE,
    )

    # ---------------- 子图 1：JSON 合法率 ----------------
    ax1, ax2, ax3 = axes
    x1 = np.arange(3)
    vals1 = [vl_json * 100.0, v2_json * 100.0, v3_json * 100.0]
    colors1 = [COLORS["VL"], COLORS["v2"], COLORS["v3"]]
    bars1 = ax1.bar(
        x1,
        vals1,
        width=0.54,
        color=colors1,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
    )
    label_bars_above(
        ax1,
        bars1,
        [fmt_pct_100(v, 1, True) for v in vals1],
        fontsize=8.3,
        offset_pt=3.0,
        fontweight="bold",
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(
        ["原版 VL\n（单页）", "v2 OCR\n（整卷）", "v3 OCR\n（整卷）"],
        fontsize=8.3,
        linespacing=1.2,
    )
    ax1.tick_params(axis="x", length=0, pad=5)
    ax1.set_ylim(0, 115)
    ax1.set_yticks(np.arange(0, 101, 20))
    ax1.set_ylabel("百分比 (%)", fontsize=9.0)
    ax1.set_title("① JSON 合法率（json_valid）", pad=8, fontsize=10.0)
    style_axis(ax1, grid_axis="y")

    # ---------------- 子图 2：结构化完整度（不同口径并列） ----------------
    x2 = np.arange(4)
    vals2 = [vl_exact * 100.0, v3_f1 * 100.0, v3_stem * 100.0, v3_ans * 100.0]
    colors2 = [COLORS["VL"], COLORS["v3"], COLORS["v3"], COLORS["v3"]]
    bars2 = ax2.bar(
        x2,
        vals2,
        width=0.56,
        color=colors2,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
    )
    label_bars_above(
        ax2,
        bars2,
        [fmt_pct_100(v, 1, True) for v in vals2],
        fontsize=8.0,
        offset_pt=3.0,
        fontweight="bold",
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        [
            "题数完全一致\n[单页 · VL]",
            "F1\n[整卷 · v3]",
            "题干完全一致\n[整卷 · v3]",
            "答案准确\n[整卷 · v3]",
        ],
        fontsize=8.0,
        linespacing=1.18,
    )
    ax2.tick_params(axis="x", length=0, pad=5)
    ax2.set_ylim(0, 118)
    ax2.set_yticks(np.arange(0, 101, 20))
    ax2.set_ylabel("比例 (%)", fontsize=9.0)
    ax2.set_title("② 结构化完整度（不同口径并列）", pad=8, fontsize=10.0)
    style_axis(ax2, grid_axis="y")
    # 在 VL 柱上方补充 MAE 说明
    ax2.text(
        0,
        49.0,
        f"MAE\n{vl_mae:.3f} 题/页",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#4A3A49",
        fontweight="bold",
        linespacing=1.25,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#FFFFFF",
            edgecolor="#D8C9D6",
            linewidth=0.7,
            alpha=0.94,
        ),
        zorder=6,
    )

    # ---------------- 子图 3：推理耗时 ----------------
    x3 = np.arange(3)
    vals3 = [vl_sec, v2_sec, v3_sec]
    colors3 = [COLORS["VL"], COLORS["v2"], COLORS["v3"]]
    bars3 = ax3.bar(
        x3,
        vals3,
        width=0.54,
        color=colors3,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
    )
    label_bars_above(
        ax3,
        bars3,
        [f"{vl_sec:.1f} s", f"{v2_sec:.2f} s", f"{v3_sec:.2f} s"],
        fontsize=8.2,
        offset_pt=3.0,
        fontweight="bold",
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(
        ["原版 VL\n（单页）", "v2 OCR\n（整卷）", "v3 OCR\n（整卷）"],
        fontsize=8.3,
        linespacing=1.2,
    )
    ax3.tick_params(axis="x", length=0, pad=5)
    ax3.set_ylim(0, 88)
    ax3.set_yticks(np.arange(0, 81, 20))
    ax3.set_ylabel("耗时 (s)", fontsize=9.0)
    ax3.set_title("③ 推理耗时对比（VL 为单页）", pad=8, fontsize=10.0)
    style_axis(ax3, grid_axis="y")

    ratio = vl_sec / v3_sec if v3_sec else float("nan")
    ax3.text(
        1.45,
        77.0,
        f"≈ {ratio:.1f}× 整卷提速\n（VL 单页 vs v3 整卷）",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#0E5F55",
        linespacing=1.25,
        bbox=dict(
            boxstyle="round,pad=0.32",
            facecolor="#FFFFFF",
            edgecolor=COLORS["v3"],
            linewidth=1.0,
            alpha=0.95,
        ),
        zorder=7,
    )

    # 图例置于图外底部居中
    legend_handles = [
        Patch(facecolor=COLORS["VL"], label="原版 VL（单页扫描）"),
        Patch(facecolor=COLORS["v2"], label="v2 OCR 纯文本"),
        Patch(facecolor=COLORS["v3"], label="v3 OCR 纯文本（主推）"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=3,
        columnspacing=1.8,
        handlelength=1.3,
        handletextpad=0.5,
    )

    save_figure(fig, "fig5_vl_vs_ocr_text")


# -----------------------------------------------------------------------------
# 图 6：GGUF 量化部署性能与端到端质量
# -----------------------------------------------------------------------------
def plot_fig6_gguf_deploy_perf() -> None:
    bench_rows = read_csv_rows("gguf_v3_deploy_bench.csv")
    eval_rows = read_csv_rows("gguf_v3_real_pdf_eval.csv")

    bench: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in bench_rows:
        key = (r.get("quant", ""), r.get("device", ""), r.get("test", ""))
        if key not in bench:
            bench[key] = r

    def bench_val(quant: str, device: str, test: str, field: str) -> float | None:
        return to_float(bench.get((quant, device, test), {}).get(field))

    eval_gpu: dict[tuple[str, str], dict[str, str]] = {}
    for r in eval_rows:
        if r.get("device") == "GPU":
            key = (r.get("quant", ""), r.get("pdf_id", ""))
            if key not in eval_gpu:
                eval_gpu[key] = r

    def eval_val(quant: str, pdf_id: str, field: str) -> float | None:
        return to_float(eval_gpu.get((quant, pdf_id), {}).get(field))

    quants = [("Q8_0", COLORS["Q8_0"]), ("Q4_K_M", COLORS["Q4_K_M"])]
    devices = ["GPU", "CPU-8T", "CPU-4T"]

    fig = plt.figure(figsize=(14.0, 5.2))
    outer = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.10, 1.22, 1.02],
        wspace=0.28,
        left=0.055,
        right=0.985,
        top=0.835,
        bottom=0.205,
    )
    gs1 = outer[0].subgridspec(2, 1, hspace=0.40)
    ax_pp = fig.add_subplot(gs1[0])
    ax_tg = fig.add_subplot(gs1[1], sharex=ax_pp)
    ax_mem = fig.add_subplot(outer[1])
    gs3 = outer[2].subgridspec(2, 1, hspace=0.72)
    ax_q = fig.add_subplot(gs3[0])
    ax_acc = fig.add_subplot(gs3[1])

    fig.text(
        0.5,
        0.985,
        "图 6  GGUF 量化部署：吞吐、内存与端到端质量（Q8_0 为质量优先首选）",
        ha="center",
        va="top",
        fontsize=13.2,
        fontweight="bold",
    )

    # ---------------- 子图 1：吞吐（上下两行，避免量纲悬殊） ----------------
    x_dev = np.arange(len(devices), dtype=float)
    bw = 0.32

    def draw_throughput(
        ax: plt.Axes,
        test: str,
        scale: float,
        digits: int,
        ylabel: str,
        title: str,
        ystep: float,
        ytick_step: float,
    ) -> None:
        all_vals: list[float] = []
        for qi, (quant, color) in enumerate(quants):
            offsets = x_dev + (qi - 0.5) * bw
            heights: list[float] = []
            texts: list[str | None] = []
            for device in devices:
                raw = bench_val(quant, device, test, "avg_ts")
                val = raw / scale if raw is not None else 0.0
                heights.append(val)
                texts.append(f"{val:.{digits}f}" if raw is not None else None)
                if raw is not None:
                    all_vals.append(val)
            bars = ax.bar(
                offsets,
                heights,
                width=bw * 0.90,
                color=color,
                edgecolor="#FFFFFF",
                linewidth=0.65,
                zorder=3,
            )
            label_bars_above(
                ax,
                bars,
                texts,
                fontsize=6.9,
                rotation=0,
                offset_pt=2.6,
                color=TEXT_DARK,
            )
        max_val = max(all_vals) if all_vals else 1.0
        ax.set_ylim(0, nice_upper(max_val, headroom=0.16, step=ystep))
        ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 1e-9, ytick_step))
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, loc="left", pad=6, fontsize=9.5, fontweight="bold")
        style_axis(ax, grid_axis="y")

    draw_throughput(
        ax_pp,
        "pp512",
        1000.0,
        2,
        "吞吐（×1000 tok/s）",
        "① 吞吐对比：Prompt Prefill · pp512（×1000 tok/s）",
        2.0,
        5.0,
    )
    draw_throughput(
        ax_tg,
        "tg128",
        1.0,
        1,
        "吞吐（tok/s）",
        "Token Gen · tg128（tok/s）",
        25.0,
        100.0,
    )
    ax_pp.tick_params(axis="x", labelbottom=False)
    ax_tg.set_xticks(x_dev)
    ax_tg.set_xticklabels(
        ["GPU\n（ngl=99）", "CPU-8T\n（8 线程）", "CPU-4T\n（4 线程）"],
        fontsize=7.9,
        linespacing=1.15,
    )
    ax_tg.tick_params(axis="x", length=0, pad=4)

    # ---------------- 子图 2：峰值内存占用 ----------------
    model_sizes = {quant: load_model_size_mib(quant) for quant, _ in quants}
    mem_specs = [
        (
            "模型体积",
            model_sizes.get("Q8_0", 0.0),
            model_sizes.get("Q4_K_M", 0.0),
        ),
        (
            "GPU\n峰值 RSS",
            bench_val("Q8_0", "GPU", "pp512", "peak_rss_mb") or 0.0,
            bench_val("Q4_K_M", "GPU", "pp512", "peak_rss_mb") or 0.0,
        ),
        (
            "GPU\n峰值 VRAM",
            bench_val("Q8_0", "GPU", "pp512", "peak_vram_mb") or 0.0,
            bench_val("Q4_K_M", "GPU", "pp512", "peak_vram_mb") or 0.0,
        ),
        (
            "CPU\n峰值 RSS",
            bench_val("Q8_0", "CPU-8T", "pp512", "peak_rss_mb") or 0.0,
            bench_val("Q4_K_M", "CPU-8T", "pp512", "peak_rss_mb") or 0.0,
        ),
        (
            "CPU\n峰值 VRAM",
            bench_val("Q8_0", "CPU-8T", "pp512", "peak_vram_mb") or 0.0,
            bench_val("Q4_K_M", "CPU-8T", "pp512", "peak_vram_mb") or 0.0,
        ),
    ]
    x_mem = np.arange(len(mem_specs), dtype=float)
    bw_mem = 0.32
    mem_max = 0.0
    for qi, (quant, color) in enumerate(quants):
        offsets = x_mem + (qi - 0.5) * bw_mem
        heights = [spec[1 + qi] for spec in mem_specs]
        mem_max = max(mem_max, max(heights) if heights else 0.0)
        bars = ax_mem.bar(
            offsets,
            heights,
            width=bw_mem * 0.90,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.65,
            zorder=3,
        )
        label_bars_above(
            ax_mem,
            bars,
            [f"{v:.0f}" for v in heights],
            fontsize=6.6,
            rotation=0,
            offset_pt=2.5,
            color=TEXT_DARK,
        )
    ax_mem.set_ylim(0, nice_upper(mem_max, headroom=0.16, step=100.0))
    ax_mem.set_yticks(np.arange(0, ax_mem.get_ylim()[1] + 1e-9, 500.0))
    ax_mem.set_ylabel("内存占用（MB）", fontsize=8.8)
    ax_mem.set_title("② 峰值内存占用对比（MB）", loc="left", pad=8, fontsize=9.8, fontweight="bold")
    ax_mem.set_xticks(x_mem)
    ax_mem.set_xticklabels(
        [spec[0] for spec in mem_specs], fontsize=7.6, linespacing=1.08
    )
    ax_mem.tick_params(axis="x", length=0, pad=4)
    style_axis(ax_mem, grid_axis="y")

    # ---------------- 子图 3：真实样本端到端质量 ----------------
    # 上半：题数（digital.pdf / true-double-digital.pdf）
    q_pdfs = [
        ("digital", "digital.pdf"),
        ("true_double_digital", "true-double-\ndigital.pdf"),
    ]
    x_q = np.arange(len(q_pdfs), dtype=float)
    bw_q = 0.32
    for qi, (quant, color) in enumerate(quants):
        offsets = x_q + (qi - 0.5) * bw_q
        heights: list[float] = []
        texts: list[str | None] = []
        for pdf_id, _ in q_pdfs:
            val = eval_val(quant, pdf_id, "pred_q")
            heights.append(val if val is not None else 0.0)
            texts.append(f"{val:.0f} 题" if val is not None else None)
        bars = ax_q.bar(
            offsets,
            heights,
            width=bw_q * 0.90,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.65,
            zorder=3,
        )
        label_bars_above(
            ax_q,
            bars,
            texts,
            fontsize=7.2,
            rotation=0,
            offset_pt=2.6,
            color=TEXT_DARK,
        )
    ax_q.set_ylim(0, 10.6)
    ax_q.set_xlim(-0.55, 1.68)
    ax_q.set_yticks(np.arange(0, 11, 2))
    ax_q.set_ylabel("题数（题）", fontsize=8.6)
    ax_q.set_title("③ 真实样本端到端质量（GPU）", loc="left", pad=8, fontsize=9.8, fontweight="bold")
    ax_q.set_xticks(x_q)
    ax_q.set_xticklabels([label for _, label in q_pdfs], fontsize=7.8, linespacing=1.12)
    ax_q.tick_params(axis="x", length=0, pad=4)
    style_axis(ax_q, grid_axis="y")

    q4_true = eval_val("Q4_K_M", "true_double_digital", "pred_q")
    q8_true = eval_val("Q8_0", "true_double_digital", "pred_q")
    if q4_true is not None and q8_true is not None and q4_true < q8_true:
        ax_q.annotate(
            "Q4_K_M 极简双栏漏检",
            xy=(1.0 + bw_q * 0.5 + bw_q * 0.45, 0.12),
            xytext=(1.36, 4.6),
            ha="center",
            va="center",
            fontsize=7.1,
            fontweight="bold",
            color=RED_NOTE,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="#FFFFFF",
                edgecolor=COLORS["Q4_K_M"],
                linewidth=0.9,
                alpha=0.96,
            ),
            arrowprops=dict(
                arrowstyle="-|>",
                color=COLORS["Q4_K_M"],
                linewidth=1.1,
                shrinkA=2,
                shrinkB=2,
            ),
            zorder=8,
        )

    # 下半：答案准确率（unseen_0000 / real_ocr_0000）
    acc_pdfs = [("unseen_0000", "unseen_0000"), ("real_ocr_0000", "real_ocr_0000")]
    x_acc = np.arange(len(acc_pdfs), dtype=float)
    for qi, (quant, color) in enumerate(quants):
        offsets = x_acc + (qi - 0.5) * bw_q
        heights: list[float] = []
        texts: list[str | None] = []
        for pdf_id, _ in acc_pdfs:
            val = eval_val(quant, pdf_id, "ans_acc")
            pct = val * 100.0 if val is not None else 0.0
            heights.append(pct)
            texts.append(f"{pct:.1f}%" if val is not None else None)
        bars = ax_acc.bar(
            offsets,
            heights,
            width=bw_q * 0.90,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.65,
            zorder=3,
        )
        label_bars_above(
            ax_acc,
            bars,
            texts,
            fontsize=7.1,
            rotation=0,
            offset_pt=2.5,
            color=TEXT_DARK,
        )
    ax_acc.set_ylim(0, 122.0)
    ax_acc.set_yticks(np.arange(0, 101, 20))
    ax_acc.set_ylabel("答案准确率 (%)", fontsize=8.6)
    ax_acc.set_xticks(x_acc)
    ax_acc.set_xticklabels([label for _, label in acc_pdfs], fontsize=7.9)
    ax_acc.tick_params(axis="x", length=0, pad=4)
    style_axis(ax_acc, grid_axis="y")

    q4_unseen = eval_val("Q4_K_M", "unseen_0000", "ans_acc")
    q8_unseen = eval_val("Q8_0", "unseen_0000", "ans_acc")
    if q4_unseen is not None and q8_unseen is not None and q4_unseen < q8_unseen:
        # 作为下半小面板的红色副标题，避免在矮面板内与 100% 柱顶标签重叠
        ax_acc.set_title(
            f"Q4_K_M 在 unseen_0000 仅 {q4_unseen * 100:.1f}%（Q8_0 {q8_unseen * 100:.1f}%）",
            loc="left",
            pad=5,
            fontsize=7.4,
            fontweight="bold",
            color=RED_NOTE,
        )

    # 统一图例 + 脚注
    legend_handles = [Patch(facecolor=color, label=quant) for quant, color in quants]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncol=2,
        columnspacing=2.2,
        handlelength=1.3,
        handletextpad=0.5,
    )
    fig.text(
        0.5,
        0.062,
        "注：模型体积为 GGUF 文件大小（MiB）；峰值内存取 GPU / CPU-8T 实测；真实样本质量取 GPU（ngl=99）行；"
        "Q4_K_M 在极简双栏（0 题）与 unseen_0000（54.5%）出现明显退化。",
        ha="center",
        va="center",
        fontsize=7.1,
        color=TEXT_MUTED,
    )

    save_figure(fig, "fig6_gguf_deploy_perf")


# -----------------------------------------------------------------------------
# 图 7：严格 JSON 失败样本画像
# -----------------------------------------------------------------------------
def plot_fig7_json_failures_profile() -> None:
    rows = read_csv_rows("json_failures_v2_v21_v3.csv")

    # 按 (split, idx) 去重：收集所有曾经出现过 strict_json_ok=False 的唯一失败样本
    unique: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        split = r.get("split", "").strip()
        idx = r.get("idx", "").strip()
        if not split or not idx:
            continue
        current_fail = to_bool(r.get("strict_json_ok")) is False
        stage_fail = any(
            to_bool(r.get(k)) is False
            for k in ("v2_strict_ok", "v21_strict_ok", "v3_strict_ok")
        )
        if not (current_fail or stage_fail):
            continue
        key = (split, idx)
        if key not in unique:
            unique[key] = r

    status_counts: dict[str, int] = {s: 0 for s in FAILURE_STATUS_ORDER}
    extra_statuses: list[str] = []
    scatter_records: list[dict[str, Any]] = []
    for (split, idx), r in unique.items():
        status = r.get("tri_stage_status", "").strip() or "未知状态"
        if status not in status_counts:
            status_counts[status] = 0
            if status not in extra_statuses:
                extra_statuses.append(status)
        status_counts[status] += 1

        bs = to_float(r.get("gold_backslashes"))
        chars = to_float(r.get("gold_chars"))
        if bs is not None and chars is not None:
            scatter_records.append(
                {
                    "split": split,
                    "idx": idx,
                    "status": status,
                    "gold_backslashes": bs,
                    "gold_chars": chars,
                }
            )

    status_order = FAILURE_STATUS_ORDER + extra_statuses
    total_n = len(unique)

    def status_color(status: str) -> str:
        return FAILURE_STATUS_STYLE.get(status, {}).get("color", "#8C96A0")

    def status_full_label(status: str) -> str:
        return FAILURE_STATUS_STYLE.get(status, {}).get("label", status)

    left_tick_labels = {
        "v2.1修复并保持": "[改善]\nv2.1 修复并保持",
        "v2.1新增失败后v3修复": "[改善] v2.1 新增失败\n→ v3 修复",
        "v3修复": "[改善] v3 修复",
        "v2.1新增失败且v3仍失败": "[退化] v2.1 新增失败\n且 v3 仍失败",
        "v3新增失败": "[退化] v3 新增失败",
        "仍失败(三阶段均失败)": "[持续失败]\n三阶段均失败",
    }

    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(13.0, 5.0),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )
    fig.subplots_adjust(left=0.150, right=0.985, top=0.82, bottom=0.255, wspace=0.24)
    fig.text(
        0.5,
        0.985,
        "图 7  严格 JSON 失败样本画像：三阶段状态迁移与 LaTeX / 长度诱因",
        ha="center",
        va="top",
        fontsize=13.2,
        fontweight="bold",
    )

    # ---------------- 左图：三阶段状态迁移分布 ----------------
    y = np.arange(len(status_order), dtype=float)
    counts = [status_counts.get(s, 0) for s in status_order]
    colors = [status_color(s) for s in status_order]
    bars = ax_l.barh(
        y,
        counts,
        height=0.62,
        color=colors,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
    )
    max_count = max(counts) if counts else 1
    x_max_left = max_count * 1.36 + 1.0
    ax_l.set_xlim(0.0, x_max_left)
    for bar, cnt in zip(bars, counts):
        pct = (cnt / total_n * 100.0) if total_n else 0.0
        ax_l.text(
            cnt + x_max_left * 0.014,
            bar.get_y() + bar.get_height() / 2.0,
            f"{cnt}（{pct:.1f}%）",
            ha="left",
            va="center",
            fontsize=8.0,
            color=TEXT_DARK,
            zorder=6,
        )
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(
        [left_tick_labels.get(s, s) for s in status_order],
        fontsize=7.8,
        linespacing=1.08,
    )
    ax_l.set_ylim(len(status_order) - 0.5, -0.62)
    ax_l.tick_params(axis="y", length=0, pad=5)
    ax_l.set_xlabel("唯一失败样本数（按 (split, idx) 去重）", fontsize=8.7, labelpad=5)
    ax_l.set_title(f"A. 三阶段状态迁移分布（唯一失败样本 n={total_n}）", pad=10, fontsize=10.2)
    style_axis(ax_l, grid_axis="x")

    # ---------------- 右图：gold_backslashes × gold_chars 散点 ----------------
    if scatter_records:
        xs = np.array([rec["gold_backslashes"] for rec in scatter_records], dtype=float)
        ys = np.array([rec["gold_chars"] for rec in scatter_records], dtype=float)
        point_colors = [status_color(rec["status"]) for rec in scatter_records]

        x_left, x_right = 10.0, max(300.0, math.ceil(xs.max() * 1.10 / 10.0) * 10.0)
        y_bottom = 1300.0
        y_top = math.ceil(max(5700.0, ys.max() * 1.12) / 100.0) * 100.0
        med_x = float(np.median(xs))
        med_y = float(np.median(ys))
        span_x = x_right - x_left
        span_y = y_top - y_bottom

        # 右上象限：高密度 LaTeX + 长输出
        quad_mask = (xs > med_x) & (ys > med_y)
        quad_count = int(np.sum(quad_mask))
        quad_pct = quad_count / len(xs) * 100.0 if len(xs) else 0.0
        ax_r.add_patch(
            Rectangle(
                (med_x, med_y),
                x_right - med_x,
                y_top - med_y,
                facecolor=COLORS["Q4_K_M"],
                alpha=0.06,
                edgecolor="none",
                zorder=0,
            )
        )

        ax_r.scatter(
            xs,
            ys,
            c=point_colors,
            s=76,
            edgecolors="#FFFFFF",
            linewidths=0.9,
            alpha=0.96,
            zorder=4,
        )
        ax_r.axvline(med_x, color="#7F8C8D", linestyle="--", linewidth=1.1, zorder=2)
        ax_r.axhline(med_y, color="#7F8C8D", linestyle="--", linewidth=1.1, zorder=2)

        # 中位数文本（贴近轴边，带白底避免压线）
        ax_r.text(
            x_left + span_x * 0.022,
            med_y - span_y * 0.018,
            f"中位数 = {med_y:.0f}",
            ha="left",
            va="top",
            fontsize=7.4,
            color=TEXT_MUTED,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            zorder=6,
        )
        ax_r.text(
            med_x + span_x * 0.012,
            y_bottom + span_y * 0.024,
            f"中位数\n= {med_x:.0f}",
            ha="left",
            va="bottom",
            fontsize=7.4,
            color=TEXT_MUTED,
            linespacing=1.08,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            zorder=6,
        )

        def sample_tag(split: str, idx: str) -> str:
            try:
                idx_text = f"{int(idx):04d}"
            except (TypeError, ValueError):
                idx_text = idx
            return f"{split}#{idx_text}"

        # 标注 max 反斜杠点
        i_max_x = int(np.argmax(xs))
        rec_x = scatter_records[i_max_x]
        ax_r.annotate(
            f"max 反斜杠 = {xs[i_max_x]:.0f}\n({sample_tag(rec_x['split'], rec_x['idx'])})",
            xy=(xs[i_max_x], ys[i_max_x]),
            xytext=(x_right - span_x * 0.025, y_top - span_y * 0.32),
            ha="right",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=TEXT_DARK,
            linespacing=1.2,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#FFFFFF",
                edgecolor="#B8BEC4",
                linewidth=0.7,
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#5C646C",
                linewidth=1.0,
                shrinkA=4,
                shrinkB=4,
            ),
            zorder=8,
        )

        # 标注 max 字符点
        i_max_y = int(np.argmax(ys))
        rec_y = scatter_records[i_max_y]
        ax_r.annotate(
            f"max 字符 = {ys[i_max_y]:.0f}\n({sample_tag(rec_y['split'], rec_y['idx'])})",
            xy=(xs[i_max_y], ys[i_max_y]),
            xytext=(xs[i_max_y] + span_x * 0.065, y_top - span_y * 0.135),
            ha="left",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=TEXT_DARK,
            linespacing=1.2,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#FFFFFF",
                edgecolor="#B8BEC4",
                linewidth=0.7,
                alpha=0.95,
            ),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#5C646C",
                linewidth=1.0,
                shrinkA=4,
                shrinkB=4,
            ),
            zorder=8,
        )

        ax_r.set_xlim(x_left, x_right)
        ax_r.set_ylim(y_bottom, y_top)
        n_scatter = len(xs)
        ax_r.set_title(
            f"B. 失败样本文本特征：LaTeX 反斜杠数 × 输出字符数（n={n_scatter}）\n"
            f"右上象限（均高于中位数）：{quad_count}/{n_scatter}（{quad_pct:.1f}%）",
            pad=10,
            fontsize=9.9,
        )
    else:
        ax_r.text(0.5, 0.5, "暂无可用的 gold_backslashes / gold_chars 数据", ha="center", va="center")
        ax_r.set_title("B. 失败样本文本特征散点图", pad=10, fontsize=9.9)

    ax_r.set_xlabel("gold_backslashes（LaTeX 反斜杠数）", fontsize=8.8, labelpad=5)
    ax_r.set_ylabel("gold_chars（输出字符数）", fontsize=8.8, labelpad=5)
    ax_r.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_r.yaxis.set_major_locator(MaxNLocator(nbins=6))
    style_axis(ax_r, grid_axis="both")

    # 底部统一图例：颜色区分状态及改善 / 退化 / 持续失败语义
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=status_color(status),
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.8,
            markersize=8.0,
            linestyle="none",
            label=status_full_label(status),
        )
        for status in status_order
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=3,
        fontsize=8.1,
        columnspacing=1.6,
        handletextpad=0.4,
    )

    save_figure(fig, "fig7_json_failures_profile")


# -----------------------------------------------------------------------------
# 命令入口
# -----------------------------------------------------------------------------
FIGURES = {
    "fig1_5route_main_comparison": plot_fig1_5route_main_comparison,
    "fig2_prefix_bracket_breakthrough": plot_fig2_prefix_bracket_breakthrough,
    "fig3_real_ocr_and_per_type": plot_fig3_real_ocr_and_per_type,
    "fig4_delta_ablation": plot_fig4_delta_ablation,
    "fig5_vl_vs_ocr_text": plot_fig5_vl_vs_ocr_text,
    "fig6_gguf_deploy_perf": plot_fig6_gguf_deploy_perf,
    "fig7_json_failures_profile": plot_fig7_json_failures_profile,
}


def resolve_targets(tokens: list[str] | None) -> list[str]:
    """解析 --only 参数：支持完整图名、唯一前缀（如 fig1）或逗号分隔。"""
    if not tokens:
        return list(FIGURES.keys())
    matched: list[str] = []
    for raw in tokens:
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            if token in FIGURES:
                key = token
            else:
                candidates = [
                    name
                    for name in FIGURES
                    if name.startswith(token) or name.split("_", 1)[0] == token
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        f"未知图名 {token!r}；可选：{', '.join(FIGURES.keys())}"
                    )
                key = candidates[0]
            if key not in matched:
                matched.append(key)
    return matched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="读取 results/thesis_charts/*.csv 并生成毕业论文级别图表（PNG 300 DPI + PDF）。"
    )
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="NAME",
        help="只绘制指定图（可重复或逗号分隔），例如 --only fig1_5route_main_comparison",
    )
    args = parser.parse_args(argv)
    try:
        targets = resolve_targets(args.only)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"数据目录：{DATA_DIR}")
    print(f"输出目录：{OUT_DIR}")
    print(f"待绘制图表：{len(targets)} 张")
    for name in targets:
        FIGURES[name]()
    print(f"全部完成：共 {len(targets)} 张图，每张均包含 300 DPI PNG 与矢量 PDF。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

