"""校验 v2 数据集完整性、Schema 合规性、渲染忠实度（无凭空信息）与严格防泄漏划分。"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import pathlib
import re
import sys

# 实验根目录可通过环境变量 KE_LAB_ROOT 覆盖；默认取仓库根目录
LAB_ROOT = pathlib.Path(os.environ.get("KE_LAB_ROOT") or pathlib.Path(__file__).resolve().parents[2])
V2_ROOT = LAB_ROOT / "v2"
DS = V2_ROOT / "ds"

ALLOWED_TYPES = {
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "composite",
    "coding",
}
REQUIRED_KEYS = {"no", "type", "stem", "options", "sub_questions", "answer", "explanation"}


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s or "")).lower()


def validate_split(name: str, check_answer_in_text: bool = True) -> tuple[set[str], set[str], int]:
    p = DS / f"{name}.jsonl"
    if not p.exists():
        print(f"[SKIP] {name}: file not found")
        return set(), set(), 0
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    errors = 0
    stem_fps: set[str] = set()
    neg_fps: set[str] = set()
    tc = collections.Counter()
    ocr_c = collections.Counter()
    lens = []
    ans_miss = 0
    exp_miss = 0
    neg_cnt = 0

    for idx, r in enumerate(rows):
        msgs = r.get("messages", [])
        if len(msgs) != 3:
            errors += 1
            continue
        user_txt = msgs[1]["content"]
        asst_txt = msgs[2]["content"]
        lens.append(len(user_txt) + len(asst_txt))
        lay = r.get("meta", {}).get("layout", {})
        ocr_kind = lay.get("ocr_kind", "unknown")
        ocr_c[ocr_kind] += 1

        try:
            gold = json.loads(asst_txt)
        except Exception:
            print(f"  [ERR] {name}[{idx}] invalid JSON")
            errors += 1
            continue
        if not isinstance(gold, list):
            print(f"  [ERR] {name}[{idx}] gold is not list")
            errors += 1
            continue

        if lay.get("is_negative"):
            neg_cnt += 1
            if gold != []:
                print(f"  [ERR] {name}[{idx}] negative doc has non-empty gold!")
                errors += 1
            neg_fps.add(hashlib.md5(norm(user_txt[:150]).encode()).hexdigest())
            continue

        u_norm = norm(user_txt)
        for q in gold:
            if not isinstance(q, dict) or set(q.keys()) != REQUIRED_KEYS:
                print(f"  [ERR] {name}[{idx}] bad keys: {set(q.keys()) if isinstance(q, dict) else type(q)}")
                errors += 1
                continue
            qt = q["type"]
            if qt not in ALLOWED_TYPES:
                print(f"  [ERR] {name}[{idx}] bad type: {qt}")
                errors += 1
                continue
            tc[qt] += 1
            stem_fps.add(hashlib.md5(norm(q["stem"]).encode()).hexdigest())

            # 数字文本层校验 gold 答案/解析确实出现在输入文本中（排除 OCR 错字干扰）
            if check_answer_in_text and ocr_kind == "digital":
                if q["answer"]:
                    an = norm(q["answer"])
                    if len(an) >= 4 and an[: min(30, len(an))] not in u_norm:
                        ans_miss += 1
                if q["explanation"]:
                    en = norm(q["explanation"])
                    if len(en) >= 8 and en[: min(30, len(en))] not in u_norm:
                        exp_miss += 1
                if qt == "composite":
                    for sq in q["sub_questions"]:
                        if sq.get("answer"):
                            san = norm(sq["answer"])
                            if len(san) >= 4 and san[: min(24, len(san))] not in u_norm:
                                ans_miss += 1

    print(
        f"[SPLIT] {name:14s}: docs={len(rows):4d} neg={neg_cnt:3d} err={errors} "
        f"chars_avg={sum(lens)/max(len(lens),1):.0f} chars_max={max(lens, default=0)} "
        f"digital_ans_miss={ans_miss} digital_exp_miss={exp_miss}"
    )
    print(f"        ocr={dict(ocr_c)}")
    if tc:
        print(f"        types={dict(tc)}")
    return stem_fps, neg_fps, errors


def main() -> None:
    splits = sys.argv[1:] or ["train", "val", "test_seen", "test_unseen", "test_real_ocr", "test_negative"]
    all_fps: dict[str, set[str]] = {}
    all_nfp: dict[str, set[str]] = {}
    tot_err = 0
    for sp in splits:
        sf, nf, er = validate_split(sp)
        all_fps[sp] = sf
        all_nfp[sp] = nf
        tot_err += er

    # 交叉防泄漏检查
    print("\n[LEAK CHECK]")
    if "train" in all_fps:
        for other in splits:
            if other == "train":
                continue
            ov_q = len(all_fps["train"] & all_fps[other])
            ov_n = len(all_nfp["train"] & all_nfp[other])
            print(f"  train <-> {other:14s}: q_overlap={ov_q}  neg_overlap={ov_n}")
            if ov_q or ov_n:
                tot_err += ov_q + ov_n
    if "val" in all_fps:
        for other in splits:
            if other in ("train", "val"):
                continue
            ov_q = len(all_fps["val"] & all_fps[other])
            ov_n = len(all_nfp["val"] & all_nfp[other])
            print(f"  val   <-> {other:14s}: q_overlap={ov_q}  neg_overlap={ov_n}")

    print(f"\nTOTAL ERRORS: {tot_err}")
    sys.exit(1 if tot_err else 0)


if __name__ == "__main__":
    main()
