"""拉取/解析所有公开多题型数据源，统一标准化并全局去重到 v2/pool/。
输出:
  - v2/pool/questions.jsonl
  - v2/pool/negatives.jsonl
  - v2/vl_eval/ccace/*.png + metadata.jsonl
"""
from __future__ import annotations

import ast
import collections
import csv
import glob
import hashlib
import io
import json
import os
import pathlib
import random
import re
import zipfile
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pymupdf

# 跨平台路径约定：
#   KE_LAB_ROOT       实验根目录，其下包含 v2/ 与 v3/ 工作区（默认为仓库根目录）
#   KE_WORKSPACE_ROOT 外部知识引擎工作区根目录（默认 ~/Downloads/knowledge-engine-v10-cognitive-graph-studio）
LAB_ROOT = pathlib.Path(os.environ.get("KE_LAB_ROOT") or pathlib.Path(__file__).resolve().parents[2])
WORKSPACE_ROOT = pathlib.Path(
    os.environ.get("KE_WORKSPACE_ROOT")
    or (pathlib.Path.home() / "Downloads" / "knowledge-engine-v10-cognitive-graph-studio")
)
V2_ROOT = LAB_ROOT / "v2"
RAW = V2_ROOT / "raw"
POOL = V2_ROOT / "pool"
VL_EVAL = V2_ROOT / "vl_eval"
KE_DOCS = WORKSPACE_ROOT / "knowledge-engine"

ALLOWED_TYPES = (
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "composite",
    "coding",
)


def norm_key(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s or "")).lower()


def clean_text(s: Any) -> str:
    if s is None:
        return ""
    t = str(s).replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def strip_leading_qno(s: str) -> str:
    s = clean_text(s)
    s = re.sub(r"^\s*(?:第\s*\d+\s*题|【\d+】|\[\d+\]|\(\d+\)|（\d+）|\d+\s*[.、．:：])\s*", "", s)
    s = re.sub(r"^\s*[（(]\s*\d+\s*分\s*[）)]\s*", "", s)
    return s.strip()


def split_sub_questions(stem: str) -> tuple[str, list[dict[str, str]]]:
    """仅按行首或句末标点后连续递增的 (1)(2) / （1）（2） / (I)(II) / ①② 拆分子问，避免误拆正文中引用。"""
    pat = re.compile(
        r"(?:^|\n|(?<=[。？?：:；;！!]))\s*(?P<no>[（(]\s*(?:[1-9]|I{1,3}|IV|V|VI)\s*[)）]|[①②③④⑤⑥])\s*"
    )
    matches = list(pat.finditer(stem))
    if len(matches) < 2:
        return stem, []
    # 只取从编号 1 / I / ① 开始的连续递增序列
    arabic_map = {
        "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
        "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
        "①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5, "⑥": 6,
    }
    seq: list[re.Match[str]] = []
    expected = 1
    for m in matches:
        raw_no = re.sub(r"[（）()\s]", "", m.group("no"))
        val = arabic_map.get(raw_no, -1)
        if val == expected:
            seq.append(m)
            expected += 1
        elif val == 1 and not seq:
            seq.append(m)
            expected = 2
    if len(seq) < 2:
        return stem, []
    main_stem = stem[: seq[0].start()].strip()
    if len(main_stem) < 12:
        return stem, []
    subs: list[dict[str, str]] = []
    for i, m in enumerate(seq):
        start = m.end()
        end = seq[i + 1].start() if i + 1 < len(seq) else len(stem)
        body = stem[start:end].strip()
        if not body:
            continue
        sub_no = re.sub(r"\s+", "", m.group("no")).replace("（", "(").replace("）", ")")
        subs.append({"sub_no": sub_no, "stem": body, "answer": ""})
    if len(subs) < 2:
        return stem, []
    return main_stem, subs


def split_sub_answers(ans_text: str, subs: list[dict[str, str]]) -> None:
    """尽量把参考答案按 (1)(2) 对应填入各子问 answer。"""
    if not ans_text or not subs:
        return
    pat = re.compile(
        r"(?:^|\n|\s)(?:（[1-9]）|\([1-9]\)|（[IVX]{1,4}）|\([IVX]{1,4}\)|[①②③④⑤⑥⑦⑧]|[1-9][.、．])\s*"
    )
    matches = list(pat.finditer(ans_text))
    if len(matches) < len(subs):
        return
    for i, sub in enumerate(subs):
        start = matches[i].end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(ans_text)
        sub["answer"] = ans_text[start:end].strip()


def parse_inline_options(text: str) -> tuple[str, dict[str, str]]:
    """从题干+选项混排文本中拆出 stem 与 options (A-F)。"""
    pat = re.compile(r"(?:^|\n)\s*([A-F])\s*[.、．)）:：]\s*")
    matches = list(pat.finditer(text))
    if len(matches) < 2:
        return text.strip(), {}
    labels = [m.group(1) for m in matches]
    if labels[0] != "A":
        return text.strip(), {}
    # 校验大致连续
    stem = text[: matches[0].start()].strip()
    opts: dict[str, str] = {}
    for i, m in enumerate(matches):
        k = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        val = text[start:end].strip()
        if val and k not in opts:
            opts[k] = val
    if len(opts) < 2:
        return text.strip(), {}
    return stem, opts


def make_q(
    qid: str,
    source: str,
    subject: str,
    qtype: str,
    stem: str,
    options: dict[str, str] | None = None,
    sub_questions: list[dict[str, str]] | None = None,
    answer: str = "",
    explanation: str = "",
) -> dict[str, Any] | None:
    if qtype not in ALLOWED_TYPES:
        return None
    stem = clean_text(stem)
    if len(stem) < 6 or "nan" == stem.lower():
        return None
    opts = {}
    if qtype in ("single_choice", "multi_choice"):
        if not options or len(options) < 2:
            return None
        for k, v in options.items():
            kk = str(k).strip().upper()
            vv = clean_text(v)
            if kk in "ABCDEFGH" and vv and vv.lower() != "nan":
                opts[kk] = vv
        if len(opts) < 2:
            return None
    subs = []
    if qtype == "composite":
        if not sub_questions or len(sub_questions) < 2:
            return None
        for sq in sub_questions:
            sst = clean_text(sq.get("stem", ""))
            if sst:
                subs.append(
                    {
                        "sub_no": clean_text(sq.get("sub_no", "")) or f"({len(subs)+1})",
                        "stem": sst,
                        "answer": clean_text(sq.get("answer", "")),
                    }
                )
        if len(subs) < 2:
            return None
    ans = clean_text(answer)
    if qtype == "single_choice" and ans:
        letters = re.sub(r"[^A-H]", "", ans.upper())
        ans = letters[0] if len(letters) >= 1 else ""
    elif qtype == "multi_choice" and ans:
        letters = "".join(sorted(set(re.sub(r"[^A-H]", "", ans.upper()))))
        ans = letters
    elif qtype == "true_false" and ans:
        low = ans.lower()
        if low in ("true", "t", "对", "正确", "√", "yes", "1"):
            ans = "对"
        elif low in ("false", "f", "错", "错误", "×", "x", "no", "0"):
            ans = "错"
        else:
            ans = ""
    exp = clean_text(explanation)
    return {
        "id": qid,
        "source": source,
        "subject": subject,
        "type": qtype,
        "stem": stem,
        "options": opts,
        "sub_questions": subs,
        "answer": ans,
        "explanation": exp,
    }


# ---------------------------------------------------------------------------
# 1. C-Eval 8 科（本地 parquet）
# ---------------------------------------------------------------------------
def load_ceval() -> list[dict[str, Any]]:
    out = []
    for f in sorted(glob.glob(str(LAB_ROOT / "data" / "*.parquet"))):
        stem_name = pathlib.Path(f).stem
        subj = stem_name.rsplit("_", 1)[0]
        d = pd.read_parquet(f)
        for i, r in d.iterrows():
            q = clean_text(r.get("question", ""))
            opts = {k: clean_text(r.get(k, "")) for k in "ABCD"}
            ans = clean_text(r.get("answer", ""))
            if ans not in list("ABCD"):
                ans = ""
            exp = clean_text(r.get("explanation", ""))
            item = make_q(f"ceval-{stem_name}-{i}", "ceval", subj, "single_choice", q, opts, answer=ans, explanation=exp)
            if item:
                out.append(item)
    return out


# ---------------------------------------------------------------------------
# 2. CS-Bench（408 四科：单选/判断/填空/简答）
# ---------------------------------------------------------------------------
def load_cs_bench() -> list[dict[str, Any]]:
    out = []
    domain_map = {
        "Data Structure and Algorithm": "data_structure",
        "Computer Organization": "computer_architecture",
        "Computer Network": "computer_network",
        "Operating System": "operating_system",
    }
    for fn in ("test.jsonl", "valid.jsonl"):
        p = RAW / "cs_bench" / fn
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("Language") != "Chinese":
                continue
            qid = f"csbench-{r.get('ID', '')}"
            subj = domain_map.get(r.get("Domain", ""), "computer_science")
            fmt = r.get("Format", "")
            q = clean_text(r.get("Question", ""))
            ans = clean_text(r.get("Answer", ""))
            if fmt == "Multiple-choice":
                opts = {k: clean_text(r.get(k, "")) for k in "ABCD" if r.get(k) is not None}
                letters = re.sub(r"[^A-D]", "", ans.upper())
                qt = "multi_choice" if len(letters) >= 2 else "single_choice"
                item = make_q(qid, "cs_bench", subj, qt, q, opts, answer=letters)
            elif fmt == "Assertion":
                item = make_q(qid, "cs_bench", subj, "true_false", q, answer=ans)
            elif fmt == "Fill-in-the-blank":
                item = make_q(qid, "cs_bench", subj, "fill_blank", q, answer=ans)
            elif fmt == "Open-ended":
                # 含子问或代码特征时精细归类
                main_st, subs = split_sub_questions(q)
                if subs:
                    split_sub_answers(ans, subs)
                    item = make_q(qid, "cs_bench", subj, "composite", main_st, sub_questions=subs, answer=ans)
                elif any(k in q for k in ("编写算法", "设计算法", "写出函数", "```", "编写程序", "写一段代码")):
                    item = make_q(qid, "cs_bench", subj, "coding", q, answer=ans)
                else:
                    item = make_q(qid, "cs_bench", subj, "short_answer", q, answer=ans)
            else:
                item = None
            if item:
                out.append(item)
    return out


# ---------------------------------------------------------------------------
# 3. cseval/cs-eval（计算机与网络安全：单选/多选/判断，无答案适合防幻觉）
# ---------------------------------------------------------------------------
def load_cseval() -> list[dict[str, Any]]:
    p = RAW / "cseval" / "cs-eval-questions.jsonl"
    if not p.exists():
        return []
    out = []
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        prompt = clean_text(r.get("prompt", ""))
        subj = "ai_security"
        qid = f"cseval_sec-{r.get('id', '')}"
        if prompt.startswith("单选题："):
            body = prompt[len("单选题：") :].strip()
            body = re.sub(r"\n*请给出符合题意的唯一选项[。.]?\s*$", "", body).strip()
            st, opts = parse_inline_options(body)
            item = make_q(qid, "cseval_sec", subj, "single_choice", st, opts, answer="")
        elif prompt.startswith("多选题："):
            body = prompt[len("多选题：") :].strip()
            body = re.sub(r"\n*请给出符合题意的所有选项[。.]?\s*$", "", body).strip()
            st, opts = parse_inline_options(body)
            item = make_q(qid, "cseval_sec", subj, "multi_choice", st, opts, answer="")
        elif prompt.startswith("判断题："):
            body = prompt[len("判断题：") :].strip()
            body = re.sub(r"\n*请回答[“\"']?对[”\"']?或[“\"']?错[”\"']?[。.]?\s*$", "", body).strip()
            item = make_q(qid, "cseval_sec", subj, "true_false", body, answer="")
        else:
            item = None
        if item:
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# 4. CMMLU 大学理工科与计算机子集
# ---------------------------------------------------------------------------
def load_cmmlu() -> list[dict[str, Any]]:
    zp = RAW / "cmmlu" / "cmmlu_v1_0_1.zip"
    if not zp.exists():
        return []
    keep = {
        "computer_science",
        "computer_security",
        "machine_learning",
        "college_mathematics",
        "electrical_engineering",
        "conceptual_physics",
        "high_school_physics",
        "high_school_mathematics",
        "logical",
        "college_actuarial_science",
    }
    out = []
    with zipfile.ZipFile(zp) as zf:
        for name in zf.namelist():
            if not name.endswith(".csv"):
                continue
            subj = pathlib.Path(name).stem
            if subj not in keep:
                continue
            split = pathlib.Path(name).parts[0]
            with zf.open(name) as fp:
                reader = csv.reader(io.TextIOWrapper(fp, encoding="utf-8-sig"))
                header = next(reader, None)
                if not header:
                    continue
                for i, row in enumerate(reader):
                    # CMMLU csv: ,Question,A,B,C,D,Answer
                    if len(row) < 7:
                        continue
                    q = clean_text(row[1])
                    opts = {k: clean_text(row[2 + idx]) for idx, k in enumerate("ABCD")}
                    ans = clean_text(row[6]).upper()
                    if ans not in list("ABCD"):
                        ans = ""
                    item = make_q(
                        f"cmmlu-{split}-{subj}-{i}",
                        "cmmlu",
                        subj,
                        "single_choice",
                        q,
                        opts,
                        answer=ans,
                    )
                    if item:
                        out.append(item)
    return out


# ---------------------------------------------------------------------------
# 5. GAOKAO-Bench（客观 + 主观 + 填空 + 带子问大题）
# ---------------------------------------------------------------------------
def load_gaokao_bench() -> list[dict[str, Any]]:
    base = RAW / "GAOKAO-Bench" / "Data"
    if not base.exists():
        return []
    out = []
    # 客观题（排除多题共篇英语阅读/完形）
    skip_obj = {"2010-2022_English_Reading_Comp.json", "2010-2022_English_Fill_in_Blanks.json", "2012-2022_English_Cloze_Test.json", "2010-2022_Chinese_Modern_Lit.json"}
    for p in sorted((base / "Objective_Questions").glob("*.json")):
        if p.name in skip_obj:
            continue
        subj = p.stem.split("_", 1)[1].lower()
        arr = json.loads(p.read_text(encoding="utf-8")).get("example", [])
        for r in arr:
            q_raw = strip_leading_qno(r.get("question", ""))
            ans_raw = r.get("answer", [])
            if isinstance(ans_raw, list):
                ans_str = "".join(str(x).strip() for x in ans_raw)
            else:
                ans_str = str(ans_raw or "")
            letters = "".join(sorted(set(re.sub(r"[^A-F]", "", ans_str.upper()))))
            st, opts = parse_inline_options(q_raw)
            if not opts:
                continue
            exp = clean_text(r.get("analysis", ""))
            qt = "multi_choice" if len(letters) >= 2 else "single_choice"
            item = make_q(
                f"gaokao-{p.stem}-{r.get('index', '')}",
                "gaokao_bench",
                subj,
                qt,
                st,
                opts,
                answer=letters,
                explanation=exp[:800],
            )
            if item:
                out.append(item)

    # 主观题（数学填空、数学/物理/生物/化学/地理/政治大题）
    subj_files = {
        "2010-2022_Math_I_Fill-in-the-Blank.json": "fill_blank",
        "2010-2022_Math_II_Fill-in-the-Blank.json": "fill_blank",
        "2010-2022_Math_I_Open-ended_Questions.json": "open",
        "2010-2022_Math_II_Open-ended_Questions.json": "open",
        "2010-2022_Physics_Open-ended_Questions.json": "open",
        "2010-2022_Chemistry_Open-ended_Questions.json": "open",
        "2010-2022_Biology_Open-ended_Questions.json": "open",
        "2010-2022_Geography_Open-ended_Questions.json": "open",
        "2010-2022_Political_Science_Open-ended_Questions.json": "open",
    }
    for fn, kind in subj_files.items():
        p = base / "Subjective_Questions" / fn
        if not p.exists():
            continue
        subj = p.stem.split("_", 1)[1].lower()
        arr = json.loads(p.read_text(encoding="utf-8")).get("example", [])
        for r in arr:
            q_raw = strip_leading_qno(r.get("question", ""))
            ans_raw = r.get("answer", "")
            if isinstance(ans_raw, list):
                ans_raw = "\n".join(str(x).strip() for x in ans_raw)
            ans = clean_text(ans_raw)[:700]
            exp = clean_text(r.get("analysis", ""))[:700]
            qid = f"gaokao-sub-{p.stem}-{r.get('index', '')}"
            if kind == "fill_blank":
                item = make_q(qid, "gaokao_bench", subj, "fill_blank", q_raw, answer=ans, explanation=exp)
            else:
                main_st, subs = split_sub_questions(q_raw)
                if subs:
                    split_sub_answers(ans, subs)
                    item = make_q(qid, "gaokao_bench", subj, "composite", main_st, sub_questions=subs, answer=ans, explanation=exp)
                else:
                    item = make_q(qid, "gaokao_bench", subj, "short_answer", q_raw, answer=ans, explanation=exp)
            if item:
                out.append(item)
    return out


# ---------------------------------------------------------------------------
# 6. SAS-Bench（理科多选题、填空题、带子问解答大题）
# ---------------------------------------------------------------------------
def load_sas_bench() -> list[dict[str, Any]]:
    base = RAW / "sas_bench"
    if not base.exists():
        return []
    out = []
    cfg = [
        ("2_Physics_Choice.jsonl", "physics", "choice"),
        ("10_Math_gapfilling.jsonl", "math", "fill_blank"),
        ("11_Chemistry_gapfilling.jsonl", "chemistry", "fill_blank"),
        ("4_Biology_gapfilling.jsonl", "biology", "fill_blank"),
        ("0_Physics_ShortAns.jsonl", "physics", "open"),
        ("7_Math_ShortAns.jsonl", "math", "open"),
    ]
    for fn, subj, kind in cfg:
        p = base / fn
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            qid = f"sas-{r.get('id', '')}"
            q_raw = strip_leading_qno(r.get("question", ""))
            ans = clean_text(r.get("reference", ""))[:700]
            exp = clean_text(r.get("analysis", ""))[:700]
            if kind == "choice":
                st, opts = parse_inline_options(q_raw)
                letters = "".join(sorted(set(re.sub(r"[^A-F]", "", ans.upper()))))
                if not opts:
                    continue
                qt = "multi_choice" if len(letters) >= 2 else "single_choice"
                item = make_q(qid, "sas_bench", subj, qt, st, opts, answer=letters, explanation=exp)
            elif kind == "fill_blank":
                # 限制长度避免超长材料填空
                if len(q_raw) > 500 or len(ans) > 120:
                    continue
                item = make_q(qid, "sas_bench", subj, "fill_blank", q_raw, answer=ans, explanation=exp)
            else:
                if len(q_raw) > 900:
                    continue
                main_st, subs = split_sub_questions(q_raw)
                if subs:
                    split_sub_answers(ans, subs)
                    item = make_q(qid, "sas_bench", subj, "composite", main_st, sub_questions=subs, answer=ans, explanation=exp)
                else:
                    item = make_q(qid, "sas_bench", subj, "short_answer", q_raw, answer=ans, explanation=exp)
            if item:
                out.append(item)
    return out


# ---------------------------------------------------------------------------
# 7. 408 考研真题 PDF（2009-2026，提取真实 408 单选 + 41-47 带子问大题/算法代码题）
# ---------------------------------------------------------------------------
def _parse_408_answers(ans_path: pathlib.Path) -> tuple[dict[int, str], dict[int, str]]:
    """返回 ({qno: answer}, {qno: explanation})。"""
    if not ans_path.exists():
        return {}, {}
    doc = pymupdf.open(ans_path)
    full = "\n".join(pg.get_text("text") for pg in doc)
    if len(full.strip()) < 200:
        return {}, {}
    mcq_ans: dict[int, str] = {}
    mcq_exp: dict[int, str] = {}
    # 1.【参考答案】D / 1. D
    for m in re.finditer(r"(?:^|\n)\s*(\d{1,2})\s*[.、．]\s*【(?:参考)?答案】\s*([A-D])", full):
        n = int(m.group(1))
        if 1 <= n <= 40:
            mcq_ans[n] = m.group(2)
    if len(mcq_ans) < 20:
        for m in re.finditer(r"(?:^|\n)\s*(\d{1,2})\s*[.、．]\s*([A-D])\s*(?=\n|$|\s)", full):
            n = int(m.group(1))
            if 1 <= n <= 40 and n not in mcq_ans:
                mcq_ans[n] = m.group(2)
    # 简短解析抽取
    for m in re.finditer(r"(?:^|\n)\s*(\d{1,2})\s*[.、．]\s*【(?:参考)?答案】\s*[A-D]\s*\n?【解析】([\s\S]{10,450}?)(?=\n\s*\d{1,2}\s*[.、．]\s*【|\n\s*二、|$)", full):
        n = int(m.group(1))
        if 1 <= n <= 40:
            mcq_exp[n] = clean_text(m.group(2))[:400]
    # 大题 41-47 参考答案
    big_ans: dict[int, str] = {}
    sec_m = re.search(r"二、\s*综合应用题", full)
    if sec_m:
        tail = full[sec_m.end() :]
        marks = list(re.finditer(r"(?:^|\n)\s*(4[1-7])\s*[.、．]", tail))
        for i, mk in enumerate(marks):
            n = int(mk.group(1))
            end = marks[i + 1].start() if i + 1 < len(marks) else len(tail)
            body = clean_text(tail[mk.end() : end])[:900]
            if body:
                big_ans[n] = body
    return {**mcq_ans, **big_ans}, mcq_exp


def load_408_papers() -> list[dict[str, Any]]:
    base = RAW / "408-exam-paper"
    if not base.exists():
        return []
    out = []
    for pdf in sorted((base / "papers-rebuild").glob("*.pdf")):
        yr = pdf.stem
        doc = pymupdf.open(pdf)
        lines = []
        for pg in doc:
            for ln in pg.get_text("text").splitlines():
                s = ln.strip()
                # 去页眉页脚
                if re.search(r"第\s*\d+\s*页.*共\s*\d+\s*页", s):
                    continue
                if s.startswith(f"{yr} 年全国硕士研究生入学统一考试") and "页" in s:
                    continue
                lines.append(ln.rstrip())
        full = "\n".join(lines)
        ans_map, exp_map = _parse_408_answers(base / "answers" / f"{yr}-answer.pdf")

        # 分割选择题和大题
        sec2 = re.search(r"\n\s*二、\s*综合应用题", full)
        part1 = full[: sec2.start()] if sec2 else full
        part2 = full[sec2.end() :] if sec2 else ""

        # 解析 1-40 单选
        qmarks = list(re.finditer(r"(?:^|\n)\s*(\d{1,2})\s*[.、．]\s+", part1))
        for i, m in enumerate(qmarks):
            n = int(m.group(1))
            if not (1 <= n <= 40):
                continue
            end = qmarks[i + 1].start() if i + 1 < len(qmarks) else len(part1)
            blk = part1[m.end() : end].strip()
            st, opts = parse_inline_options(blk)
            if len(opts) == 4 and len(st) >= 8:
                item = make_q(
                    f"408-{yr}-{n}",
                    "408_real",
                    "cs_408",
                    "single_choice",
                    st,
                    opts,
                    answer=ans_map.get(n, ""),
                    explanation=exp_map.get(n, ""),
                )
                if item:
                    out.append(item)

        # 解析 41-47 综合应用大题
        bmarks = list(re.finditer(r"(?:^|\n)\s*(4[1-7])\s*[.、．]\s*", part2))
        for i, m in enumerate(bmarks):
            n = int(m.group(1))
            end = bmarks[i + 1].start() if i + 1 < len(bmarks) else len(part2)
            blk = strip_leading_qno(part2[m.end() : end].strip())
            if len(blk) < 30 or len(blk) > 1500:
                continue
            ans = ans_map.get(n, "")
            main_st, subs = split_sub_questions(blk)
            is_algo = any(k in blk for k in ("设计一个在时间", "设计一个算法", "尽可能高效", "写出算法思想", "用 C", "用C"))
            if subs and not is_algo:
                split_sub_answers(ans, subs)
                item = make_q(f"408-{yr}-{n}", "408_real", "cs_408", "composite", main_st, sub_questions=subs, answer=ans)
            elif is_algo:
                item = make_q(f"408-{yr}-{n}", "408_real", "cs_408", "coding", blk, answer=ans)
            else:
                item = make_q(f"408-{yr}-{n}", "408_real", "cs_408", "short_answer", blk, answer=ans)
            if item:
                out.append(item)
    return out


# ---------------------------------------------------------------------------
# 8. 中文算法编程题 & 代码阅读题（leetcode-11k）
# ---------------------------------------------------------------------------
def _extract_code_block(text: str) -> str:
    t = str(text or "").strip()
    # 去掉形如 "['```python\n...']" 的外壳
    if t.startswith("['") or t.startswith('["'):
        try:
            arr = ast.literal_eval(t)
            if isinstance(arr, list) and arr:
                t = "\n".join(str(x) for x in arr)
        except Exception:
            pass
    m = re.search(r"```[a-zA-Z0-9+#]*\n([\s\S]+?)```", t)
    if m:
        lang_m = re.match(r"```([a-zA-Z0-9+#]*)", t[m.start() :])
        lang = lang_m.group(1) if lang_m else ""
        return f"```{lang}\n{m.group(1).strip()}\n```"
    return t


def load_coding() -> list[dict[str, Any]]:
    p = RAW / "coding" / "leetcode-11k.jsonl"
    if not p.exists():
        return []
    rng = random.Random(42)
    gen_items = []
    read_items = []
    for i, line in enumerate(open(p, encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        ins = clean_text(r.get("instruct", ""))
        inp = clean_text(r.get("input", ""))
        out_txt = clean_text(r.get("output", ""))
        if len(inp) < 25 or len(inp) > 950:
            continue
        if any(k in ins for k in ("提供解决输入编程题的解法", "编写编程代码", "完成这个功能的开发")):
            code = _extract_code_block(out_txt)
            if "```" not in code or len(code) > 900:
                continue
            lang = ""
            lm = re.search(r"使用\s*(Python3?|C\+\+|Java|C)\s*语言", ins)
            if lm:
                lang = f"（使用 {lm.group(1)} 实现）"
            stem = f"{inp}\n要求：编写函数实现上述算法{lang}。"
            item = make_q(f"leet-gen-{i}", "leetcode_zh", "algorithms", "coding", stem, answer=code)
            if item:
                gen_items.append(item)
        elif "请分析给定的" in ins and "```" in inp:
            inp_clean = re.sub(r"^输入代码：\s*", "", inp).strip()
            code = _extract_code_block(inp_clean)
            if "```" not in code or len(code) > 800 or len(out_txt) > 500:
                continue
            stem = f"阅读下列代码，说明该代码所用的编程语言、实现思路与功能：\n{code}"
            item = make_q(f"leet-read-{i}", "leetcode_zh", "algorithms", "coding", stem, answer=out_txt[:400])
            if item:
                read_items.append(item)

    rng.shuffle(gen_items)
    rng.shuffle(read_items)
    # 精选 500 道编程实现 + 200 道代码阅读 = 700 道高质量 coding 题
    return gen_items[:500] + read_items[:200]


# ---------------------------------------------------------------------------
# 9. 难负样本（CS-Notes + 408-obsidian + KE docs + 合成封皮/目录/答题卡）
# ---------------------------------------------------------------------------
def _chunk_markdown(text: str, title: str, min_len: int = 400, max_len: int = 2000) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if len(text) < min_len:
        return []
    # 按二级标题切分
    sections = re.split(r"(?=\n##\s+)", text)
    chunks = []
    buf = ""
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if len(buf) + len(sec) + 2 <= max_len:
            buf = (buf + "\n\n" + sec).strip() if buf else sec
        else:
            if len(buf) >= min_len:
                chunks.append(buf)
            if len(sec) > max_len:
                # 长节按段落切
                sub = ""
                for para in sec.split("\n\n"):
                    if len(sub) + len(para) + 2 <= max_len:
                        sub = (sub + "\n\n" + para).strip() if sub else para
                    else:
                        if len(sub) >= min_len:
                            chunks.append(sub)
                        sub = para[:max_len]
                buf = sub
            else:
                buf = sec
    if len(buf) >= min_len:
        chunks.append(buf)
    return chunks


def _has_exam_like_leak(txt: str) -> bool:
    """避免负样本里真的混进了带完整 ABCD 选项与参考答案的真题。"""
    has_abcd = all(re.search(rf"(?:^|\n)\s*{k}[.、．]\s+", txt) for k in ("A", "B", "C", "D"))
    has_ans = bool(re.search(r"【参考答案】|正确答案[：:]|（答案[：:]", txt))
    return has_abcd and has_ans


def load_negatives() -> list[dict[str, Any]]:
    negs = []
    seen = set()

    def add(nid: str, source: str, title: str, cat: str, text: str) -> None:
        t = clean_text(text)
        if len(t) < 250 or _has_exam_like_leak(t):
            return
        fp = hashlib.md5(norm_key(t[:200]).encode()).hexdigest()
        if fp in seen:
            return
        seen.add(fp)
        negs.append({"id": nid, "source": source, "title": title, "category": cat, "text": t})

    # CS-Notes（笔记 + 代码教程）
    cs_dir = RAW / "CS-Notes" / "notes"
    if cs_dir.exists():
        for p in sorted(cs_dir.glob("*.md")):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            cat = "code_manual" if "```" in txt else "textbook"
            for idx, ch in enumerate(_chunk_markdown(txt, p.stem, 450, 2100)):
                # 每篇最多取 8 段，扩充真实技术文档覆盖面
                if idx >= 8:
                    break
                add(f"csnotes-{p.stem}-{idx}", "cs_notes", p.stem, cat, ch)

    # 408-obsidian 章节讲义
    obs_dir = RAW / "408-obsidian"
    if obs_dir.exists():
        for p in sorted(obs_dir.rglob("*.md")):
            if "真题汇总" in p.name or "目录" in p.name:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            cat = "code_manual" if "```" in txt else "textbook"
            for idx, ch in enumerate(_chunk_markdown(txt, p.stem, 400, 2000)):
                if idx >= 8:
                    break
                add(f"408obs-{p.stem}-{idx}", "408_obsidian", p.stem, cat, ch)

    # knowledge-engine 自身文档 / README
    if KE_DOCS.exists():
        for p in sorted(KE_DOCS.rglob("*.md")):
            if any(x in str(p) for x in ("node_modules", ".venv", "__pycache__")):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for idx, ch in enumerate(_chunk_markdown(txt, p.stem, 450, 2000)):
                if idx >= 3:
                    break
                add(f"kedoc-{p.stem}-{idx}", "ke_docs", p.stem, "readme", ch)

    # 构造刻意混淆的难负样本：含 1.2.3. 编号步骤、A.B.C. 分类枚举、考试封皮/注意事项/目录/空白答题卡
    rng = random.Random(2026)
    hard_templates = [
        (
            "outline",
            "{subj}课程教学大纲与实验安排",
            "《{subj}》课程教学大纲（2026年修订版）\n\n"
            "一、课程性质与目标\n本课程是计算机科学与技术专业必修核心课，共 4 学分，64 学时。\n"
            "1. 掌握核心概念、基本原理与经典算法设计思想。\n"
            "2. 能够结合工程实际分析系统性能瓶颈并完成实验验证。\n"
            "3. 培养规范的实验报告撰写能力与团队协作能力。\n"
            "4. 为后续专业综合设计与毕业论文奠定理论基础。\n\n"
            "二、考核方式说明\n"
            "A. 平时成绩（20%）：考勤、课堂讨论及随堂练习。\n"
            "B. 实验成绩（30%）：四次上机实验报告与代码验收。\n"
            "C. 期末闭卷考试（50%）：试卷满分 100 分，考试时间 120 分钟。\n"
            "D. 加分项说明：参与校级学科竞赛或开源贡献可酌情加分。\n\n"
            "三、参考教材\n"
            "1. 高等教育出版社对应经典教材（第 8 版）。\n"
            "2. 电子工业出版社课程实验指导书（第 3 版）。\n"
            "3. 课程在线资源平台提供的讲义与参考代码仓库。",
        ),
        (
            "answer_sheet",
            "{subj}考试答题卡与考场须知",
            "全国高校课程期末考试标准答题卡\n\n"
            "科目：{subj}\n姓名：____________   准考证号：__________________   考场号：______\n\n"
            "考生注意事项：\n"
            "1. 答题前，考生务必将自己的姓名、准考证号填写在指定位置。\n"
            "2. 选择题部分必须使用 2B 铅笔规范填涂，如需改动，请用橡皮擦干净。\n"
            "3. 非选择题部分必须使用 0.5 毫米黑色签字笔书写在答题区域内。\n"
            "4. 保持卡面清洁，不要折叠、不要弄破、不要使用涂改液。\n\n"
            "第一部分 客观题填涂区\n"
            "1 [A] [B] [C] [D]    2 [A] [B] [C] [D]    3 [A] [B] [C] [D]    4 [A] [B] [C] [D]\n"
            "5 [A] [B] [C] [D]    6 [A] [B] [C] [D]    7 [A] [B] [C] [D]    8 [A] [B] [C] [D]\n"
            "9 [A] [B] [C] [D]   10 [A] [B] [C] [D]   11 [A] [B] [C] [D]   12 [A] [B] [C] [D]\n\n"
            "第二部分 主观题答题区\n"
            "请在各题目的答题区域内作答，超出黑色矩形边框限定区域的答案无效。",
        ),
        (
            "code_manual",
            "{subj}实验环境配置与操作步骤指南",
            "实验指导书：{subj}环境部署与调试手册\n\n"
            "一、前置要求\n"
            "1. 安装 Linux Ubuntu 22.04 或 Windows 11 WSL2 环境。\n"
            "2. 确保 Python 3.10+ 与 GCC 11+ 编译器已加入 PATH。\n"
            "3. 预留至少 4 GB 可用磁盘空间用于依赖包与日志输出。\n\n"
            "二、常见配置选项对比\n"
            "A. Debug 模式：保留完整调试符号，关闭激进优化，适合断点排查。\n"
            "B. Release 模式：启用 -O2 优化，运行性能最佳，适合基准测速。\n"
            "C. Profile 模式：开启采样分析标志，输出函数热点火焰图。\n"
            "D. Minimal 模式：裁剪非核心模块，降低内存占用与启动延迟。\n\n"
            "三、验证命令\n"
            "```bash\n"
            "python -m pytest -q\n"
            "gcc -std=c17 -Wall -Wextra main.c -o app && ./app\n"
            "```\n"
            "若终端输出全部通过，则表明本地实验环境已经就绪，可以继续进行后续章节阅读。",
        ),
    ]
    # 扩充科目数保证 test 负样本池 >= 120 篇不重复
    subjs = [
        "数据结构", "操作系统", "计算机网络", "计算机组成原理", "编译原理",
        "数据库系统", "软件工程", "离散数学", "高等数学", "概率论与数理统计",
        "大学物理", "人工智能导论", "信息安全基础", "机器学习", "深度学习",
        "算法设计与分析", "微机原理", "Python程序设计", "C语言程序设计", "Java开发",
        "Linux系统管理", "分布式系统", "云计算技术", "嵌入式系统", "图形学基础",
        "线性代数", "数字电路", "信号与系统", "网络安全协议", "模式识别",
        "自然语言处理", "计算机视觉", "大数据处理", "区块链技术", "物联网导论",
    ]
    for si, sj in enumerate(subjs):
        for ti, (cat, t_tpl, b_tpl) in enumerate(hard_templates):
            add(f"hardneg-{si}-{ti}", "synthetic_hard_neg", t_tpl.format(subj=sj), cat, b_tpl.format(subj=sj))
    return negs


# ---------------------------------------------------------------------------
# 10. 导出 ccace/chinese-exam-question-regions 真实试卷视觉消融集
# ---------------------------------------------------------------------------
def export_ccace_vl_eval(sample_n: int = 60) -> int:
    out_dir = VL_EVAL / "ccace"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"
    files = [RAW / "ccace" / "test-00000-of-00001.parquet", RAW / "ccace" / "validation-00000-of-00001.parquet"]
    rows = []
    for fp in files:
        if not fp.exists():
            continue
        t = pq.read_table(fp)
        for i in range(t.num_rows):
            img_cell = t["image"][i].as_py()
            img_bytes = img_cell["bytes"] if isinstance(img_cell, dict) else img_cell
            if not img_bytes:
                continue
            rows.append(
                {
                    "page_id": str(t["page_id"][i].as_py()),
                    "subject": str(t["subject"][i].as_py()),
                    "width": int(t["width"][i].as_py()),
                    "height": int(t["height"][i].as_py()),
                    "bboxes": t["bboxes"][i].as_py(),
                    "question_ids": [str(x) for x in (t["question_ids"][i].as_py() or [])],
                    "kinds": [str(x) for x in (t["kinds"][i].as_py() or [])],
                    "bytes": img_bytes,
                }
            )
    if not rows:
        return 0
    rng = random.Random(42)
    rng.shuffle(rows)
    picked = rows[:sample_n]
    with open(meta_path, "w", encoding="utf-8") as mf:
        for r in picked:
            img_name = f"{r['page_id']}.png"
            (out_dir / img_name).write_bytes(r["bytes"])
            rec = {k: v for k, v in r.items() if k != "bytes"}
            rec["image_file"] = img_name
            rec["num_questions"] = len(rec["bboxes"])
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(picked)


def main() -> None:
    POOL.mkdir(parents=True, exist_ok=True)
    all_raw: list[dict[str, Any]] = []
    loaders = [
        ("ceval", load_ceval),
        ("cs_bench", load_cs_bench),
        ("cseval_sec", load_cseval),
        ("cmmlu", load_cmmlu),
        ("gaokao_bench", load_gaokao_bench),
        ("sas_bench", load_sas_bench),
        ("408_real", load_408_papers),
        ("leetcode_zh", load_coding),
    ]
    for name, fn in loaders:
        items = fn()
        tc = collections.Counter(x["type"] for x in items)
        print(f"[LOAD] {name:14s}: {len(items):5d}  types={dict(tc)}", flush=True)
        all_raw.extend(items)

    # 按 norm(stem) 全局去重（优先保留有答案、有解析的版本）
    all_raw.sort(key=lambda x: (1 if x["answer"] else 0, 1 if x["explanation"] else 0, len(x["sub_questions"])), reverse=True)
    dedup = []
    seen = set()
    for x in all_raw:
        k = hashlib.md5(norm_key(x["stem"]).encode("utf-8")).hexdigest()
        if k in seen:
            continue
        seen.add(k)
        dedup.append(x)

    q_path = POOL / "questions.jsonl"
    with open(q_path, "w", encoding="utf-8") as f:
        for x in dedup:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    negs = load_negatives()
    n_path = POOL / "negatives.jsonl"
    with open(n_path, "w", encoding="utf-8") as f:
        for x in negs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # 避免把已经存在的 ccace 图片重复慢速导出，只在缺文件时导出
    ccace_meta = VL_EVAL / "ccace" / "metadata.jsonl"
    if ccace_meta.exists() and sum(1 for _ in open(ccace_meta, encoding="utf-8")) >= 60:
        ccace_n = 60
    else:
        ccace_n = export_ccace_vl_eval(60)

    print("\n================ FINAL POOL SUMMARY ================")
    tc = collections.Counter(x["type"] for x in dedup)
    sc = collections.Counter(x["source"] for x in dedup)
    ans_c = collections.Counter(x["type"] for x in dedup if x["answer"])
    print(f"Total unique questions: {len(dedup)}")
    for t in ALLOWED_TYPES:
        print(f"  {t:15s}: {tc[t]:5d}  (with answer: {ans_c[t]:5d})")
    print("By source:", dict(sc))
    nc = collections.Counter(x["category"] for x in negs)
    print(f"Total unique negatives: {len(negs)}  categories={dict(nc)}")
    print(f"Exported ccace VL eval pages: {ccace_n}")


if __name__ == "__main__":
    main()
