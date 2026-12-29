"""用后端现有规则栈评测 v2 测试集 PDF（与 eval_v2.py 100% 同口径）。

用法:
  python eval_rules_v2.py --split test_seen --out ../res_rules_v2_seen.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

# 跨平台路径约定：
#   KE_LAB_ROOT       实验根目录，其下包含 v2/ 与 v3/ 工作区（默认为仓库根目录）
#   KE_WORKSPACE_ROOT 外部知识引擎工作区根目录（默认 ~/Downloads/knowledge-engine-v10-cognitive-graph-studio）
LAB_ROOT = pathlib.Path(os.environ.get("KE_LAB_ROOT") or pathlib.Path(__file__).resolve().parents[2])
WORKSPACE_ROOT = pathlib.Path(
    os.environ.get("KE_WORKSPACE_ROOT")
    or (pathlib.Path.home() / "Downloads" / "knowledge-engine-v10-cognitive-graph-studio")
)
V2_ROOT = LAB_ROOT / "v2"
BACKEND_ROOT = WORKSPACE_ROOT / "knowledge-engine" / "backend"
BACKEND = str(BACKEND_ROOT)

sys.path.insert(0, str(V2_ROOT / "scripts"))
from eval_v2 import print_summary, score_doc, summarize  # noqa: E402

sys.path.insert(0, BACKEND)
os.chdir(BACKEND)
from app.ingestion.pipeline import parse_and_extract  # noqa: E402


def predict_pdf(pdf_path: pathlib.Path) -> list[dict]:
    r = parse_and_extract(pdf_path.name, pdf_path.read_bytes(), use_llm_assist=False)
    out = []
    for i, q in enumerate(r.questions, 1):
        opts = q.options if isinstance(q.options, dict) else {}
        ans = q.answer
        if isinstance(ans, (list, tuple)):
            ans = "".join(str(x) for x in ans)
        out.append(
            {
                "no": i,
                "type": str(q.type or "short_answer"),
                "stem": q.stem,
                "options": {str(k).upper(): str(v) for k, v in opts.items()},
                "sub_questions": [],
                "answer": str(ans or "").strip(),
                "explanation": str(q.explanation or "").strip(),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["test_seen", "test_unseen", "test_real_ocr", "test_negative"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    jsonl_path = V2_ROOT / "ds" / f"{args.split}.jsonl"
    pdf_dir = V2_ROOT / "ds" / args.split / "pdf"
    rows = [json.loads(line) for line in open(jsonl_path, encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    res = []
    err_cnt = 0
    t0 = time.time()
    for i, row in enumerate(rows):
        pdf_path = pdf_dir / f"{i:04d}.pdf"
        gold = json.loads(row["messages"][2]["content"])
        ti = time.time()
        err = ""
        try:
            pred = predict_pdf(pdf_path)
        except Exception as e:
            pred = []
            err = f"{type(e).__name__}: {e}"[:200]
            err_cnt += 1
        sc = score_doc(gold, pred)
        sc.update(idx=i, file=pdf_path.name, json_ok=True, sec=round(time.time() - ti, 3), err=err, layout=row["meta"]["layout"])
        res.append(sc)
        if (i + 1) % 25 == 0 or (i + 1) == len(rows) or err:
            print(f"  [rules/{args.split}] {i+1}/{len(rows)} err={err_cnt} elapsed={time.time()-t0:.1f}s {err}", flush=True)

    summary = summarize(res, f"rules/{args.split}", time.time() - t0)
    summary["errors"] = err_cnt
    print_summary(summary)
    pathlib.Path(args.out).write_text(
        json.dumps({"summary": summary, "details": res}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
