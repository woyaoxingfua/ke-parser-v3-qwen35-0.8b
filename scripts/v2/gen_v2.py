"""v2 多题型整卷合成 + 真实 RapidOCR 噪声管线。

功能:
  1. 严格按 md5(norm(stem)) 对题目与负样本做 80/7/13 防泄漏划分。
  2. 支持 7 类题型 (single_choice / multi_choice / true_false / fill_blank / short_answer / composite / coding)
     与难负样本 (输出 [])。
  3. 覆盖混排整卷、单大类专项卷、跨页截断、复杂答案页 (含 seen/unseen 风格与 partial_answers 防幻觉)、
     双栏/单栏、页眉页脚、扫描退化 + 真实 RapidOCR + 后端 XY-Cut++ 阅读序重排。
  4. 生成 train / val / test_seen / test_unseen / test_real_ocr / test_negative 六个分片，
     并在 test_* 下保存对应的 PDF 供规则栈对比与视觉消融。

用法:
  python gen_v2.py [--ocr-workers 4] [--train-ocr-ratio 0.22] [--smoke]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import io
import json
import os
import pathlib
import random
import re
import sys
import time
from typing import Any

import numpy as np
import pymupdf
from PIL import Image, ImageEnhance, ImageFilter

# 跨平台路径约定：
#   KE_LAB_ROOT       实验根目录，其下包含 v2/ 与 v3/ 工作区（默认为仓库根目录）
#   KE_WORKSPACE_ROOT 外部知识引擎工作区根目录（默认 ~/Downloads/knowledge-engine-v10-cognitive-graph-studio）
LAB_ROOT = pathlib.Path(os.environ.get("KE_LAB_ROOT") or pathlib.Path(__file__).resolve().parents[2])
WORKSPACE_ROOT = pathlib.Path(
    os.environ.get("KE_WORKSPACE_ROOT")
    or (pathlib.Path.home() / "Downloads" / "knowledge-engine-v10-cognitive-graph-studio")
)
V2_ROOT = LAB_ROOT / "v2"
POOL = V2_ROOT / "pool"
DS_OUT = V2_ROOT / "ds"
BACKEND_ROOT = WORKSPACE_ROOT / "knowledge-engine" / "backend"

FONT_CN = r"C:\Windows\Fonts\msyh.ttc"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"

SYSTEM_PROMPT = (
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

NUM_SEEN = ["{n}.", "{n}、", "({n})", "{n}．", "第{n}题", "{n})", "Q{n}.", "【{n}】"]
NUM_UNSEEN = ["（{n}）", "{n}:", "例{n}", "[{n}]"]
OPT_SEEN = ["{k}.", "{k}、", "{k}．", "({k})", "{k})"]
OPT_UNSEEN = ["（{k}）", "{k}:", "[{k}]"]

ANS_SEEN = [
    "inline_paren",
    "inline_bracket",
    "below",
    "below_exp",
    "tail_dot",
    "tail_dash",
    "tail_chunk",
    "tail_by_section",
    "partial_answers",
    "none",
]
ANS_UNSEEN = ["prefix_bracket", "tail_table", "tail_grouped_exp"]

SECTION_TITLE = {
    "single_choice": "单项选择题",
    "multi_choice": "多项选择题",
    "true_false": "判断题",
    "fill_blank": "填空题",
    "short_answer": "简答与计算题",
    "composite": "综合应用题",
    "coding": "算法与编程题",
}
CN_NUMS = ["一", "二", "三", "四", "五", "六", "七", "八"]
TITLES = ["课程期末考试", "期中测试卷", "模拟综合练习", "考研 408 强化测试", "章节自测卷", "专业核心课考核"]
SCHOOLS = ["河南科技大学", "计算机学院", "信息工程学院", "软件学院", "教务处"]

CONF_MAP = {
    "0": "O", "1": "l", "己": "已", "末": "未", "日": "曰",
    "人": "入", "，": ",", "。": ".", "（": "(", "）": ")",
    "：": ":", "；": ";",
}


def norm_key(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s or "")).lower()


def split_of(key_text: str) -> str:
    h = int(hashlib.md5(norm_key(key_text).encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 80 else "val" if h < 87 else "test"


def load_pools() -> tuple[dict[str, dict[str, list[dict]]], dict[str, list[dict]]]:
    q_pools: dict[str, dict[str, list[dict]]] = {"train": {}, "val": {}, "test": {}}
    with open(POOL / "questions.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            sp = split_of(q["stem"])
            q_pools[sp].setdefault(q["type"], []).append(q)

    n_pools: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    with open(POOL / "negatives.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n = json.loads(line)
            sp = split_of(n["text"][:200])
            n_pools[sp].append(n)
    return q_pools, n_pools


def synthetic_ocr_noise(text: str, rng: random.Random, rate: float = 0.004) -> str:
    out = []
    for ch in text:
        r = rng.random()
        if ch in CONF_MAP and r < rate * 6:
            out.append(CONF_MAP[ch])
        elif r < rate and ch not in "\n []`":
            continue
        else:
            out.append(ch)
    return "".join(out)


def _fast_wrap(text: str, width: float, fs: float, mono: bool = False) -> list[str]:
    """O(1) 字符宽度估算换行，避免千万次 C++ font.text_length() 调用。"""
    ascii_w = (0.60 if mono else 0.55) * fs
    cjk_w = 1.02 * fs
    lines: list[str] = []
    for para in str(text).split("\n"):
        if not para:
            lines.append("")
            continue
        cur_chars: list[str] = []
        cur_w = 0.0
        for ch in para:
            cw = ascii_w if ord(ch) < 128 else cjk_w
            if cur_chars and cur_w + cw > width:
                lines.append("".join(cur_chars))
                cur_chars = [ch]
                cur_w = cw
            else:
                cur_chars.append(ch)
                cur_w += cw
        lines.append("".join(cur_chars))
    return lines


class FastTextCanvas:
    """纯 Python 轻量虚拟画布（用于 train/val 纯数字文本层，2000 份 < 3 秒），保留双栏/页眉页脚/跨页逻辑。"""

    def __init__(
        self,
        cols: int,
        header: str | None,
        footer_fn: Any | None,
        fs: float = 10.0,
    ) -> None:
        self.cols = cols
        self.header = header
        self.footer_fn = footer_fn
        self.fs = fs
        self.W, self.H = 595.0, 842.0
        self.ml, self.mr, self.mt, self.mb = 46.0, 46.0, 62.0, 52.0
        self.pages: list[list[str]] = []
        self.pno = 0
        self.y = self.mt
        self.col = 0
        self.is_fast = True
        self.new_page()

    def new_page(self) -> None:
        self.pno += 1
        cur: list[str] = []
        if self.header:
            cur.append(self.header)
        self.pages.append(cur)
        self.col = 0
        self.y = self.mt

    @property
    def col_w(self) -> float:
        gap = 22.0
        return (self.W - self.ml - self.mr - gap * (self.cols - 1)) / self.cols

    def wrap(self, text: str, width: float, fs: float, mono: bool = False) -> list[str]:
        return _fast_wrap(text, width, fs, mono=mono)

    def block(
        self,
        text: str,
        indent: float = 0.0,
        fs: float | None = None,
        gap: float = 2.5,
        keep_together: bool = False,
        mono: bool = False,
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        fs = fs or self.fs
        lines = _fast_wrap(text, max(60.0, self.col_w - indent), fs, mono=mono)
        lh = fs * 1.48
        if keep_together and self.y + lh * len(lines) > self.H - self.mb and self.y > self.mt + 40:
            self.advance()
        for ln in lines:
            if self.y + lh > self.H - self.mb:
                self.advance()
            self.y += lh
            if ln:
                self.pages[-1].append(ln)
        self.y += gap

    def remaining_h(self) -> float:
        return (self.H - self.mb) - self.y

    def advance(self) -> None:
        if self.col + 1 < self.cols:
            self.col += 1
            self.y = self.mt
        else:
            self.new_page()

    def get_text(self) -> str:
        parts = []
        for idx, lines in enumerate(self.pages, 1):
            if self.footer_fn:
                lines_out = lines + [self.footer_fn(idx)]
            else:
                lines_out = lines
            parts.append(f"[第{idx}页]\n" + "\n".join(lines_out).strip() + "\n")
        return "".join(parts)

    def __len__(self) -> int:
        return len(self.pages)


class Canvas:
    def __init__(
        self,
        doc: pymupdf.Document,
        cols: int,
        header: str | None,
        footer_fn: Any | None,
        fs: float = 10.0,
    ) -> None:
        self.doc = doc
        self.cols = cols
        self.header = header
        self.footer_fn = footer_fn
        self.fs = fs
        self.has_mono = pathlib.Path(FONT_MONO).exists()
        self.W, self.H = 595.0, 842.0
        self.ml, self.mr, self.mt, self.mb = 46.0, 46.0, 62.0, 52.0
        self.page: pymupdf.Page | None = None
        self.pno = 0
        self.y = self.mt
        self.col = 0
        self.is_fast = False
        self.new_page()

    def new_page(self) -> None:
        self.page = self.doc.new_page(width=self.W, height=self.H)
        self.pno += 1
        self.page.insert_font("FCN", FONT_CN)
        if self.has_mono:
            self.page.insert_font("FMONO", FONT_MONO)
        if self.header:
            self.page.insert_text(
                (self.ml, 36), self.header, fontsize=8.5, fontname="FCN", color=(0.4, 0.4, 0.4)
            )
        if self.footer_fn:
            t = self.footer_fn(self.pno)
            self.page.insert_text(
                (self.W / 2 - 22, self.H - 26), t, fontsize=8.5, fontname="FCN", color=(0.4, 0.4, 0.4)
            )
        self.col = 0
        self.y = self.mt

    @property
    def col_w(self) -> float:
        gap = 22.0
        return (self.W - self.ml - self.mr - gap * (self.cols - 1)) / self.cols

    @property
    def x0(self) -> float:
        return self.ml + self.col * (self.col_w + 22.0)

    def _is_pure_ascii(self, s: str) -> bool:
        return all(ord(c) < 128 for c in s)

    def wrap(self, text: str, width: float, fs: float, mono: bool = False) -> list[str]:
        return _fast_wrap(text, width, fs, mono=mono)

    def block(
        self,
        text: str,
        indent: float = 0.0,
        fs: float | None = None,
        gap: float = 2.5,
        keep_together: bool = False,
        mono: bool = False,
        color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        fs = fs or self.fs
        use_mono = mono and self.has_mono and self._is_pure_ascii(text)
        fname = "FMONO" if use_mono else "FCN"
        lines = _fast_wrap(text, max(60.0, self.col_w - indent), fs, mono=use_mono)
        lh = fs * 1.48
        if keep_together and self.y + lh * len(lines) > self.H - self.mb and self.y > self.mt + 40:
            self.advance()
        for ln in lines:
            if self.y + lh > self.H - self.mb:
                self.advance()
            self.y += lh
            if ln:
                line_fn = fname
                if use_mono and not self._is_pure_ascii(ln):
                    line_fn = "FCN"
                self.page.insert_text(
                    (self.x0 + indent, self.y), ln, fontsize=fs, fontname=line_fn, color=color
                )
        self.y += gap

    def remaining_h(self) -> float:
        return (self.H - self.mb) - self.y

    def advance(self) -> None:
        if self.col + 1 < self.cols:
            self.col += 1
            self.y = self.mt
        else:
            self.new_page()


def _format_code_aware_block(cv: Canvas, text: str, indent: float = 0.0, fs: float = 9.8, gap: float = 2.0) -> None:
    """代码块行使用等宽字体（纯 ASCII 时），其余中文行使用雅黑。"""
    in_code = False
    for raw_ln in str(text).split("\n"):
        if raw_ln.strip().startswith("```"):
            in_code = not in_code
            cv.block(raw_ln, indent=indent, fs=fs - 0.8, gap=0.5, mono=True, color=(0.25, 0.25, 0.25))
            continue
        if in_code:
            cv.block(raw_ln, indent=indent + 8.0, fs=fs - 1.0, gap=0.2, mono=True, color=(0.12, 0.12, 0.22))
        else:
            cv.block(raw_ln, indent=indent, fs=fs, gap=0.8)
    cv.y += gap


def _apply_scan_degradation(im: Image.Image, rng: random.Random) -> Image.Image:
    im = im.convert("L")
    # 轻微旋转
    angle = rng.uniform(-1.5, 1.5)
    im = im.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=255)
    # 亮度/对比度轻微抖动
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.92, 1.06))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.90, 1.18))
    # 高斯噪声
    arr = np.asarray(im).astype(np.float32)
    sigma = rng.uniform(3.0, 9.5)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr = (arr + np_rng.normal(0.0, sigma, arr.shape)).clip(0, 255).astype(np.uint8)
    # 偶发装订黑边
    if rng.random() < 0.35:
        bw = rng.randint(4, 14)
        if rng.random() < 0.5:
            arr[:, :bw] = np.minimum(arr[:, :bw], rng.randint(20, 70))
        else:
            arr[:, -bw:] = np.minimum(arr[:, -bw:], rng.randint(20, 70))
    im = Image.fromarray(arr)
    if rng.random() < 0.55:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.75)))
    # JPEG 压缩退化
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=rng.randint(58, 86))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_scanned_pdf(doc: pymupdf.Document, rng: random.Random, dpi: int | None = None) -> pymupdf.Document:
    """将数字 PDF 渲染为带真实扫描退化的图片型 PDF，供 test_real_ocr 与 RapidOCR 共用。"""
    dpi = dpi or rng.choice([150, 165, 180])
    out = pymupdf.Document()
    for p in doc:
        pix = p.get_pixmap(dpi=dpi)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        deg = _apply_scan_degradation(im, rng)
        buf = io.BytesIO()
        deg.save(buf, format="JPEG", quality=82)
        np_ = out.new_page(width=p.rect.width, height=p.rect.height)
        np_.insert_image(np_.rect, stream=buf.getvalue())
    return out


# ---------------------------------------------------------------------------
# 多进程 RapidOCR worker（与后端 XY-Cut++ 同分布）
# ---------------------------------------------------------------------------
_WORKER_OCR = None
_WORKER_XYCUT = None
_WORKER_OCRBOX = None


def _init_ocr_worker() -> None:
    global _WORKER_OCR, _WORKER_XYCUT, _WORKER_OCRBOX
    if str(BACKEND_ROOT) not in sys.path:
        sys.path.insert(0, str(BACKEND_ROOT))
    from rapidocr import RapidOCR
    from app.ingestion.layout_xycut import sort_boxes_reading_order
    from app.ingestion.schemas import OCRBox

    _WORKER_OCR = RapidOCR(
        params={
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )
    _WORKER_XYCUT = sort_boxes_reading_order
    _WORKER_OCRBOX = OCRBox


def _ocr_pdf_bytes_task(args: tuple[int, bytes]) -> tuple[int, str, float]:
    idx, pdf_bytes = args
    t0 = time.time()
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    parts = []
    for pno, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")
        res = _WORKER_OCR(img_bytes)
        boxes = []
        if res and getattr(res, "boxes", None) is not None and getattr(res, "txts", None):
            for poly, txt, sc in zip(res.boxes, res.txts, res.scores):
                s = str(txt).strip()
                if not s:
                    continue
                xs = [float(pt[0]) for pt in poly]
                ys = [float(pt[1]) for pt in poly]
                boxes.append(
                    _WORKER_OCRBOX(
                        page_no=pno,
                        bbox=(min(xs), min(ys), max(xs), max(ys)),
                        text=s,
                        confidence=float(sc),
                    )
                )
        if boxes:
            lines = _WORKER_XYCUT(boxes)
            page_txt = "\n".join(ln.text for ln in lines if ln.text.strip())
        else:
            page_txt = ""
        parts.append(f"[第{pno}页]\n{page_txt.strip()}\n")
    doc.close()
    return idx, "".join(parts), time.time() - t0


# ---------------------------------------------------------------------------
# 单份样本构造（试卷 / 难负样本）
# ---------------------------------------------------------------------------
def _clip_natural(text: str, limit: int) -> str:
    """在 limit 字符内尽量按自然边界截断；若含代码块则避免破坏围栏闭合。"""
    t = str(text or "").strip()
    if len(t) <= limit:
        return t
    if "```" in t:
        # 代码块尽量保留完整围栏，超过 limit 则找最近的换行并闭合 ```
        cut = t[: limit - 4]
        nl = cut.rfind("\n")
        if nl > limit // 2:
            cut = cut[:nl]
        cut = cut.rstrip()
        if cut.count("```") % 2 == 1:
            cut = cut + "\n```"
        return cut
    cut = t[:limit]
    best = -1
    for sep in ("。", "\n", "；", ";", "！", "？"):
        pos = cut.rfind(sep)
        if pos > best:
            best = pos
    if best >= limit // 2:
        return cut[: best + 1].strip()
    return cut.strip()


def _gold_entry(
    no: int,
    q: dict[str, Any],
    ans_rendered: str,
    exp_rendered: str,
) -> dict[str, Any]:
    """strict: gold 中的 answer / explanation / sub_questions[].answer 必须完全忠实于实际渲染到 PDF 的文本。"""
    qt = q["type"]
    subs = []
    if qt == "composite":
        ans_norm = norm_key(ans_rendered)
        for sq in q["sub_questions"]:
            sq_ans = sq["answer"] if (ans_rendered and norm_key(sq["answer"]) and norm_key(sq["answer"]) in ans_norm) else ""
            subs.append(
                {
                    "sub_no": sq["sub_no"],
                    "stem": sq["stem"],
                    "answer": sq_ans,
                }
            )
    return {
        "no": no,
        "type": qt,
        "stem": q["stem"],
        "options": dict(q["options"]) if qt in ("single_choice", "multi_choice") else {},
        "sub_questions": subs,
        "answer": ans_rendered,
        "explanation": exp_rendered,
    }


def _sample_exam_questions(rng: random.Random, pool: dict[str, list[dict]], need_ans: bool) -> tuple[list[dict], str]:
    """返回 (题目列表, 卷型标签)。确保 75% 混排整卷、25% 单大类专项卷，且严控总长度 <= 7500 字符。"""
    def avail(qt: str) -> list[dict]:
        arr = pool.get(qt, [])
        if need_ans:
            return [x for x in arr if x.get("answer")]
        return arr

    # 控制每道题估计输出 JSON 字符预算，防超过 8192 tokens
    def est_cost(q: dict) -> int:
        base = len(q["stem"]) + sum(len(v) for v in q["options"].values()) + len(q["answer"]) + 120
        if q["type"] == "composite":
            base += sum(len(s["stem"]) + len(s["answer"]) + 30 for s in q["sub_questions"])
        return base

    is_mixed = rng.random() < 0.75
    picked: list[dict] = []
    budget = rng.randint(2400, 4400)
    used_chars = 0

    def try_add(candidates: list[dict], max_cnt: int) -> None:
        nonlocal used_chars
        if not candidates or max_cnt <= 0:
            return
        sample = rng.sample(candidates, min(max_cnt * 2, len(candidates)))
        added = 0
        for q in sample:
            c = est_cost(q)
            if c > 2100:
                continue
            if used_chars + c > budget and picked:
                continue
            picked.append(q)
            used_chars += c
            added += 1
            if added >= max_cnt:
                break

    if is_mixed:
        paper_kind = "mixed"
        # 典型大学/考研/408 试卷结构：单选 + 至少 2~4 类其他题型
        try_add(avail("single_choice"), rng.randint(3, 6))
        other_types = ["multi_choice", "true_false", "fill_blank", "short_answer", "composite", "coding"]
        chosen_others = rng.sample(other_types, rng.randint(2, 4))
        for qt in chosen_others:
            cnt = 1 if qt in ("composite", "coding") else rng.randint(1, 3)
            try_add(avail(qt), cnt)
        # 确保至少 3 题
        if len(picked) < 3:
            try_add(avail("single_choice"), 4)
        # 按试卷常见大题顺序分组排序
        order_idx = {
            "single_choice": 0, "multi_choice": 1, "true_false": 2,
            "fill_blank": 3, "short_answer": 4, "coding": 5, "composite": 6,
        }
        picked.sort(key=lambda x: order_idx.get(x["type"], 9))
    else:
        paper_kind = rng.choice(
            ["single_only", "obj_mix", "tf_fill", "big_composite", "coding_lab"]
        )
        if paper_kind == "single_only":
            try_add(avail("single_choice"), rng.randint(6, 12))
        elif paper_kind == "obj_mix":
            try_add(avail("single_choice"), rng.randint(3, 6))
            try_add(avail("multi_choice"), rng.randint(1, 3))
            try_add(avail("true_false"), rng.randint(2, 4))
        elif paper_kind == "tf_fill":
            try_add(avail("true_false"), rng.randint(3, 5))
            try_add(avail("fill_blank"), rng.randint(3, 5))
        elif paper_kind == "big_composite":
            try_add(avail("composite"), rng.randint(2, 4))
            try_add(avail("short_answer"), rng.randint(1, 2))
        else:
            try_add(avail("coding"), rng.randint(2, 4))
            if len(picked) < 2:
                try_add(avail("short_answer"), 2)

    return picked, paper_kind


def build_exam_doc(
    rng: random.Random,
    q_pool: dict[str, list[dict]],
    num_styles: list[str],
    opt_styles: list[str],
    ans_modes: list[str],
    *,
    force_scan: bool = False,
    fast_text_only: bool = False,
) -> dict[str, Any]:
    am = rng.choice(ans_modes)
    need_ans = am not in ("none", "partial_answers")
    qs, paper_kind = _sample_exam_questions(rng, q_pool, need_ans=need_ans)
    if not qs:
        qs, paper_kind = _sample_exam_questions(rng, q_pool, need_ans=False)
        am = "none"

    cols = rng.choice([1, 1, 1, 2]) if not any(q["type"] in ("coding", "composite") for q in qs) else 1
    ns = rng.choice(num_styles)
    os_ = rng.choice(opt_styles)
    opt_layout = rng.choice(["vertical", "vertical", "inline"])
    hf = rng.random() < 0.78
    force_page_break = rng.random() < 0.35

    title = f"{rng.choice(TITLES)}（{rng.choice(['A卷', 'B卷', '第一套', '综合卷'])}）"
    header = f"{title}  {rng.choice(SCHOOLS)}" if hf else None
    footer_fn = (lambda p: f"第 {p} 页") if hf else None
    if fast_text_only:
        doc = None
        cv: Any = FastTextCanvas(cols, header, footer_fn, fs=9.8)
    else:
        doc = pymupdf.Document()
        cv = Canvas(doc, cols, header, footer_fn, fs=9.8)

    cv.block(title, fs=14.0, gap=5)
    if rng.random() < 0.45:
        cv.block("姓名：________  学号：________  班级：________  得分：______", fs=9.2, gap=3)
        cv.block(f"注意事项：本卷共 {len(qs)} 题，满分 100 分，考试时间 120 分钟。请规范作答。", fs=9.0, gap=5)

    # 预先确定每道题实际写入 PDF 与 gold 的 ans_rendered / exp_rendered（100% 严格对齐）
    include_exp_global = am in ("below_exp", "tail_grouped_exp")
    per_q_has_ans: list[bool] = []
    per_q_ans: list[str] = []
    per_q_exp: list[str] = []
    for q in qs:
        if am == "none" or not q.get("answer"):
            per_q_has_ans.append(False)
            per_q_ans.append("")
            per_q_exp.append("")
        elif am == "partial_answers":
            ha = rng.random() < 0.55
            per_q_has_ans.append(ha)
            if ha:
                a_r = q["answer"] if q["type"] in ("single_choice", "multi_choice", "true_false") else _clip_natural(q["answer"], 380)
                per_q_ans.append(a_r)
                per_q_exp.append("")
            else:
                per_q_ans.append("")
                per_q_exp.append("")
        else:
            per_q_has_ans.append(True)
            a_r = q["answer"] if q["type"] in ("single_choice", "multi_choice", "true_false") else _clip_natural(q["answer"], 380)
            per_q_ans.append(a_r)
            if include_exp_global and q.get("explanation"):
                per_q_exp.append(_clip_natural(q["explanation"], 240))
            else:
                per_q_exp.append("")

    # 大题分节渲染
    gold: list[dict[str, Any]] = []
    prev_type = None
    sec_idx = 0
    sec_ranges: list[tuple[str, list[tuple[int, dict, bool]]]] = []
    cur_sec_items: list[tuple[int, dict, bool]] = []
    did_break = False

    for i, q in enumerate(qs, 1):
        qt = q["type"]
        has_a = per_q_has_ans[i - 1]
        a = per_q_ans[i - 1]
        exp_r = per_q_exp[i - 1]
        if qt != prev_type:
            if prev_type is not None:
                sec_ranges.append((prev_type, cur_sec_items))
                cur_sec_items = []
            sec_title = f"{CN_NUMS[min(sec_idx, len(CN_NUMS)-1)]}、{SECTION_TITLE[qt]}"
            cv.block(sec_title, fs=11.0, gap=3.5, keep_together=True)
            sec_idx += 1
            prev_type = qt
        cur_sec_items.append((i, q, has_a))

        lab = ns.format(n=i)
        stem = q["stem"]
        head_inline_suffix = ""
        head_prefix = ""
        if qt in ("single_choice", "multi_choice", "true_false") and has_a:
            if am == "inline_paren":
                head_inline_suffix = f"（答案：{a}）"
            elif am == "inline_bracket":
                head_inline_suffix = f" 【答案】{a}"
            elif am == "prefix_bracket":
                head_prefix = f"【{a}】"
            elif am == "partial_answers" and rng.random() < 0.5:
                head_inline_suffix = f"（答案：{a}）"
        elif qt == "fill_blank" and has_a and am in ("inline_paren", "inline_bracket"):
            head_inline_suffix = f"（答案：{a}）" if am == "inline_paren" else f" 【答案】{a}"

        full_head = f"{lab} {head_prefix}{stem}{head_inline_suffix}"
        if qt == "coding":
            _format_code_aware_block(cv, full_head, indent=0.0, fs=9.5, gap=1.5)
        else:
            cv.block(full_head, gap=1.8)

        # 刻意跨页截断：把选项或子问挪到下一页
        if force_page_break and not did_break and i >= 2 and (qt in ("single_choice", "multi_choice") or (qt == "composite" and len(q["sub_questions"]) >= 2)):
            if rng.random() < 0.5:
                cv.new_page()
                did_break = True

        if qt in ("single_choice", "multi_choice"):
            labs = [os_.format(k=k) for k in q["options"].keys()]
            vals = list(q["options"].values())
            if opt_layout == "vertical" or max(len(v) for v in vals) > 22:
                for l, v in zip(labs, vals):
                    cv.block(f"{l} {v}", indent=12.0, gap=0.3)
            else:
                cv.block("    ".join(f"{l} {v}" for l, v in zip(labs, vals)), indent=12.0, gap=0.5)
        elif qt == "composite":
            for si, sq in enumerate(q["sub_questions"]):
                cv.block(f"{sq['sub_no']} {sq['stem']}", indent=10.0, gap=0.8)
                if force_page_break and not did_break and si == 0:
                    cv.new_page()
                    did_break = True

        # 题下附答案 / 解析（严格使用 ans_rendered / exp_rendered）
        if has_a and am in ("below", "below_exp"):
            if qt == "coding":
                _format_code_aware_block(cv, f"答案：{a}", indent=12.0, fs=9.4, gap=0.5)
            else:
                cv.block(f"答案：{a}", indent=12.0, gap=0.5)
            if exp_r:
                cv.block(f"解析：{exp_r}", indent=12.0, gap=0.8, fs=9.2)
        elif has_a and am == "partial_answers" and not head_inline_suffix:
            if qt == "coding":
                _format_code_aware_block(cv, f"参考答案：{a}", indent=12.0, fs=9.4, gap=0.6)
            else:
                cv.block(f"参考答案：{a}", indent=12.0, gap=0.6, fs=9.4)
        elif has_a and qt in ("short_answer", "composite", "coding", "fill_blank") and am in ("inline_paren", "inline_bracket", "prefix_bracket"):
            if not head_inline_suffix:
                _format_code_aware_block(cv, f"参考答案：{a}", indent=10.0, fs=9.2, gap=0.8)

        cv.y += 5.0
        gold.append(_gold_entry(i, q, ans_rendered=a, exp_rendered=exp_r))

    if prev_type is not None:
        sec_ranges.append((prev_type, cur_sec_items))

    # 卷末集中答案页（严格使用 per_q_ans / per_q_exp）
    if am.startswith("tail") and any(per_q_has_ans):
        if rng.random() < 0.7:
            cv.new_page()
        cv.block("参考答案与评分标准", fs=12.0, gap=4.0)
        if am == "tail_dot":
            for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs))):
                if not has_a:
                    continue
                a_r = per_q_ans[i - 1]
                if q["type"] in ("single_choice", "multi_choice", "true_false", "fill_blank"):
                    cv.block(f"{i}.{a_r}", gap=0.8)
                else:
                    _format_code_aware_block(cv, f"{i}. 参考答案：{a_r}", fs=9.2, gap=1.2)
        elif am == "tail_dash":
            short_pairs = [
                f"{i}-{per_q_ans[i - 1]}"
                for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs)))
                if has_a and q["type"] in ("single_choice", "multi_choice", "true_false")
            ]
            if short_pairs:
                cv.block("  ".join(short_pairs), gap=2.5)
            for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs))):
                if has_a and q["type"] not in ("single_choice", "multi_choice", "true_false"):
                    _format_code_aware_block(cv, f"{i}- {per_q_ans[i - 1]}", fs=9.2, gap=1.2)
        elif am == "tail_chunk":
            obj = [
                (i, per_q_ans[i - 1])
                for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs)))
                if has_a and q["type"] in ("single_choice", "multi_choice", "true_false")
            ]
            for s in range(0, len(obj), 5):
                seg = obj[s : s + 5]
                cv.block(f"{seg[0][0]}-{seg[-1][0]}：" + " ".join(a for _, a in seg), gap=1.2)
            for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs))):
                if has_a and q["type"] not in ("single_choice", "multi_choice", "true_false"):
                    _format_code_aware_block(cv, f"第{i}题答案：{per_q_ans[i - 1]}", fs=9.2, gap=1.2)
        elif am == "tail_by_section":
            for si, (st, items) in enumerate(sec_ranges):
                if not any(h for _, _, h in items):
                    continue
                cv.block(f"{CN_NUMS[min(si, len(CN_NUMS)-1)]}、{SECTION_TITLE[st]}参考答案", fs=10.5, gap=2.0)
                for i, q, has_a in items:
                    if not has_a:
                        continue
                    _format_code_aware_block(cv, f"{i}. {per_q_ans[i - 1]}", indent=8.0, fs=9.2, gap=0.8)
        elif am == "tail_table":
            # 未见风格：横向题号-答案表格
            obj = [
                (i, per_q_ans[i - 1])
                for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs)))
                if has_a and q["type"] in ("single_choice", "multi_choice", "true_false")
            ]
            if obj:
                for s in range(0, len(obj), 8):
                    chunk = obj[s : s + 8]
                    cv.block("题号 | " + " | ".join(str(i) for i, _ in chunk), fs=9.2, gap=0.4)
                    cv.block("答案 | " + " | ".join(a for _, a in chunk), fs=9.2, gap=1.8)
            for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs))):
                if has_a and q["type"] not in ("single_choice", "multi_choice", "true_false"):
                    _format_code_aware_block(cv, f"[{i}] 答案：{per_q_ans[i - 1]}", fs=9.2, gap=1.2)
        elif am == "tail_grouped_exp":
            # 未见风格：带解析集中答案页
            for i, q, has_a in ((k + 1, qs[k], per_q_has_ans[k]) for k in range(len(qs))):
                if not has_a:
                    continue
                _format_code_aware_block(cv, f"（{i}）【标准答案】{per_q_ans[i - 1]}", fs=9.3, gap=0.6)
                if per_q_exp[i - 1]:
                    cv.block(f"【试题解析】{per_q_exp[i - 1]}", indent=8.0, fs=8.8, gap=1.2)

    layout = {
        "is_negative": False,
        "paper_kind": paper_kind,
        "cols": cols,
        "num": ns,
        "opt": os_,
        "opt_layout": opt_layout,
        "ans_mode": am,
        "hf": hf,
        "pages": len(cv) if doc is None else len(doc),
        "cross_page_forced": did_break,
        "types": dict(collections.Counter(q["type"] for q in qs)),
        "ocr_kind": "real_rapidocr" if force_scan else "digital",
    }
    return {"doc": doc, "text": cv.get_text() if doc is None else "", "gold": gold, "layout": layout}


def build_negative_doc(
    rng: random.Random,
    neg_item: dict[str, Any],
    *,
    force_scan: bool = False,
    fast_text_only: bool = False,
) -> dict[str, Any]:
    cols = rng.choice([1, 1, 2]) if neg_item["category"] != "code_manual" else 1
    hf = rng.random() < 0.65
    title = neg_item.get("title") or "课程学习资料"
    header = f"{title}  学习讲义" if hf else None
    footer_fn = (lambda p: f"第 {p} 页") if hf else None
    if fast_text_only:
        doc = None
        cv: Any = FastTextCanvas(cols, header, footer_fn, fs=9.8)
    else:
        doc = pymupdf.Document()
        cv = Canvas(doc, cols, header, footer_fn, fs=9.8)
    cv.block(title, fs=13.5, gap=5)
    _format_code_aware_block(cv, neg_item["text"], fs=9.6, gap=1.5)
    layout = {
        "is_negative": True,
        "category": neg_item["category"],
        "source": neg_item["source"],
        "cols": cols,
        "hf": hf,
        "pages": len(cv) if doc is None else len(doc),
        "ocr_kind": "real_rapidocr" if force_scan else "digital",
    }
    return {"doc": doc, "text": cv.get_text() if doc is None else "", "gold": [], "layout": layout}


def doc_to_digital_text(doc: pymupdf.Document, rng: random.Random) -> tuple[str, str]:
    mode = rng.choice(["plain", "plain", "sorted"])
    pages = [p.get_text("text", sort=(mode == "sorted")) for p in doc]
    text = "".join(f"[第{i + 1}页]\n{t.strip()}\n" for i, t in enumerate(pages))
    return text, mode


_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _sanitize_str(s: str) -> str:
    if not s:
        return s
    t = s.replace("\r\n", "\n").replace("\r", "\n")
    t = _CTRL_RE.sub("", t)
    if "\t" not in t:
        return t
    if "```" not in t:
        return t.replace("\t", " ")
    out_lines: list[str] = []
    in_code = False
    for line in t.split("\n"):
        if line.strip().startswith("```"):
            in_code = not in_code
            out_lines.append(line.replace("\t", " "))
        elif in_code:
            out_lines.append(line.replace("\t", "    "))
        else:
            out_lines.append(line.replace("\t", " "))
    return "\n".join(out_lines)


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_str(obj)
    if isinstance(obj, list):
        return [_sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    return obj


def to_sft_record(text: str, gold: list[dict], layout: dict[str, Any]) -> dict[str, Any]:
    clean_text = _sanitize_str(text)
    clean_gold = _sanitize_obj(gold)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": clean_text},
            {
                "role": "assistant",
                "content": json.dumps(clean_gold, ensure_ascii=False, separators=(",", ":")),
            },
        ],
        "meta": {"layout": layout},
    }


def generate_split(
    split_name: str,
    total_exam: int,
    total_neg: int,
    q_pool: dict[str, list[dict]],
    n_pool: list[dict],
    num_styles: list[str],
    opt_styles: list[str],
    ans_modes: list[str],
    *,
    real_ocr_ratio: float,
    synth_noise_ratio: float,
    save_pdfs: bool,
    rng: random.Random,
    ocr_workers: int,
) -> list[dict[str, Any]]:
    print(f"\n[GEN] split={split_name} exam={total_exam} neg={total_neg} real_ocr_ratio={real_ocr_ratio:.2f}", flush=True)
    items: list[dict[str, Any]] = []
    tags = ["exam"] * total_exam + ["neg"] * total_neg
    rng.shuffle(tags)

    neg_cursor = 0
    neg_order = list(n_pool)
    rng.shuffle(neg_order)
    pdf_dir = DS_OUT / split_name / "pdf"
    if save_pdfs:
        pdf_dir.mkdir(parents=True, exist_ok=True)

    ocr_jobs: list[tuple[int, bytes]] = []
    records: list[dict[str, Any] | None] = [None] * len(tags)

    t_build = time.time()
    for idx, kind in enumerate(tags):
        use_real_ocr = rng.random() < real_ocr_ratio
        fast_only = (not use_real_ocr) and (not save_pdfs)
        if kind == "exam":
            built = build_exam_doc(
                rng, q_pool, num_styles, opt_styles, ans_modes,
                force_scan=use_real_ocr, fast_text_only=fast_only,
            )
        else:
            if neg_cursor >= len(neg_order):
                rng.shuffle(neg_order)
                neg_cursor = 0
            built = build_negative_doc(
                rng, neg_order[neg_cursor],
                force_scan=use_real_ocr, fast_text_only=fast_only,
            )
            neg_cursor += 1

        doc = built["doc"]
        gold = built["gold"]
        layout = built["layout"]

        if use_real_ocr:
            scan_doc = render_scanned_pdf(doc, rng)
            pdf_bytes = scan_doc.tobytes(deflate=True)
            if save_pdfs:
                (pdf_dir / f"{idx:04d}.pdf").write_bytes(pdf_bytes)
            ocr_jobs.append((idx, pdf_bytes))
            records[idx] = {"gold": gold, "layout": layout, "text": ""}
            scan_doc.close()
            doc.close()
        elif fast_only:
            text = built["text"]
            layout["text_mode"] = "fast_virtual"
            if rng.random() < synth_noise_ratio:
                text = synthetic_ocr_noise(text, rng)
                layout["ocr_kind"] = "synth_noise"
            else:
                layout["ocr_kind"] = "digital"
            records[idx] = to_sft_record(text, gold, layout)
        else:
            if save_pdfs:
                doc.save(pdf_dir / f"{idx:04d}.pdf")
            text, mode = doc_to_digital_text(doc, rng)
            layout["text_mode"] = mode
            if rng.random() < synth_noise_ratio:
                text = synthetic_ocr_noise(text, rng)
                layout["ocr_kind"] = "synth_noise"
            else:
                layout["ocr_kind"] = "digital"
            records[idx] = to_sft_record(text, gold, layout)
            doc.close()

        if (idx + 1) % 200 == 0 or (idx + 1) == len(tags):
            print(f"  build {idx + 1}/{len(tags)} elapsed={time.time() - t_build:.1f}s ocr_jobs={len(ocr_jobs)}", flush=True)

    if ocr_jobs:
        t0 = time.time()
        print(f"  running real RapidOCR on {len(ocr_jobs)} docs with {ocr_workers} workers...", flush=True)
        done = 0
        with cf.ProcessPoolExecutor(max_workers=ocr_workers, initializer=_init_ocr_worker) as ex:
            for idx, ocr_text, sec in ex.map(_ocr_pdf_bytes_task, ocr_jobs, chunksize=2):
                stub = records[idx]
                assert stub is not None
                stub["layout"]["ocr_kind"] = "real_rapidocr"
                records[idx] = to_sft_record(ocr_text, stub["gold"], stub["layout"])
                done += 1
                if done % 25 == 0 or done == len(ocr_jobs):
                    el = time.time() - t0
                    print(f"    OCR {done}/{len(ocr_jobs)} elapsed={el:.1f}s avg={el/done:.2f}s/doc", flush=True)

    out_path = DS_OUT / f"{split_name}.jsonl"
    DS_OUT.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            assert rec is not None
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  saved {out_path} ({len(records)} rows)", flush=True)
    return [r for r in records if r is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ocr-workers", type=int, default=4)
    ap.add_argument("--train-ocr-ratio", type=float, default=0.18)
    ap.add_argument("--smoke", action="store_true", help="小规模冒烟测试")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    q_pools, n_pools = load_pools()
    print("Question pools:")
    for sp, d in q_pools.items():
        print(f"  {sp:5s}: total={sum(len(v) for v in d.values()):5d}  " + str({k: len(v) for k, v in d.items()}))
    print("Negative pools:", {sp: len(v) for sp, v in n_pools.items()})

    if args.smoke:
        specs = [
            ("smoke_seen", 6, 2, "train", NUM_SEEN, OPT_SEEN, ANS_SEEN, 0.25, 0.1, True),
            ("smoke_ocr", 4, 0, "test", NUM_SEEN, OPT_SEEN, ANS_SEEN, 1.0, 0.0, True),
        ]
    else:
        specs = [
            ("train", 1950, 450, "train", NUM_SEEN, OPT_SEEN, ANS_SEEN, args.train_ocr_ratio, 0.10, False),
            ("val", 160, 40, "val", NUM_SEEN, OPT_SEEN, ANS_SEEN, 0.20, 0.10, False),
            ("test_seen", 150, 0, "test", NUM_SEEN, OPT_SEEN, ANS_SEEN, 0.0, 0.0, True),
            ("test_unseen", 150, 0, "test", NUM_UNSEEN, OPT_UNSEEN, ANS_UNSEEN + ["none", "partial_answers"], 0.0, 0.0, True),
            ("test_real_ocr", 100, 0, "test", NUM_SEEN, OPT_SEEN, ANS_SEEN, 1.0, 0.0, True),
            ("test_negative", 0, 100, "test", NUM_SEEN, OPT_SEEN, ANS_SEEN, 0.15, 0.0, True),
        ]

    for name, n_ex, n_neg, pk, ns, os_, am, ocr_r, syn_r, save_pdf in specs:
        generate_split(
            name, n_ex, n_neg, q_pools[pk], n_pools[pk], ns, os_, am,
            real_ocr_ratio=ocr_r, synth_noise_ratio=syn_r, save_pdfs=save_pdf,
            rng=rng, ocr_workers=args.ocr_workers,
        )


if __name__ == "__main__":
    main()
