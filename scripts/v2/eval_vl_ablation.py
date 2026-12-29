"""论文消融实验：Qwen/Qwen3.5-0.8B 原生视觉端到端（整页图直出 JSON）对比评测。

用法 (Colab A100):
  python eval_vl_ablation.py --model Qwen/Qwen3.5-0.8B --vl_dir vl_eval/ccace --limit 30 --out res_vl_ccace.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time

from PIL import Image

VL_PROMPT = (
    "请识别这张试卷图片中的所有题目，只输出合法 JSON 数组，每题含 no（题号整数）和 stem（题干简述）。"
    "若图片不是试题，输出 []。不要输出额外说明或 Markdown 代码围栏。"
)


def main() -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--vl_dir", default="vl_eval/ccace")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--out", default="res_vl_ccace.json")
    args = ap.parse_args()

    vl_dir = pathlib.Path(args.vl_dir)
    meta = [json.loads(l) for l in open(vl_dir / "metadata.jsonl", encoding="utf-8") if l.strip()]
    if args.limit:
        meta = meta[: args.limit]

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype).cuda().eval()

    results = []
    t0 = time.time()
    for i, rec in enumerate(meta):
        img = Image.open(vl_dir / rec["image_file"]).convert("RGB")
        # 限制最大边避免单图视觉 token 爆炸
        img.thumbnail((1280, 1280))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": VL_PROMPT},
                ],
            }
        ]
        kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        text = processor.apply_chat_template(messages, **kw)
        inputs = processor(text=[text], images=[img], return_tensors="pt", padding=True).to("cuda")
        ti = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0].strip()
        raw_clean = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw).strip()
        try:
            arr = json.loads(raw_clean)
            ok = isinstance(arr, list)
            pred_n = len(arr) if ok else 0
        except Exception:
            ok = False
            pred_n = 0
        gold_n = int(rec["num_questions"])
        results.append(
            {
                "page_id": rec["page_id"],
                "subject": rec["subject"],
                "gold_q": gold_n,
                "pred_q": pred_n,
                "abs_err": abs(gold_n - pred_n),
                "exact_count": int(ok and pred_n == gold_n),
                "json_ok": ok,
                "sec": round(time.time() - ti, 2),
            }
        )
        print(f"  [VL] {i+1}/{len(meta)} gold={gold_n} pred={pred_n} ok={ok} {results[-1]['sec']}s", flush=True)

    tot = len(results)
    mae = sum(r["abs_err"] for r in results) / max(tot, 1)
    exact = sum(r["exact_count"] for r in results) / max(tot, 1)
    jok = sum(r["json_ok"] for r in results) / max(tot, 1)
    avg_s = sum(r["sec"] for r in results) / max(tot, 1)
    summary = {
        "pages": tot,
        "count_mae": round(mae, 3),
        "exact_count_rate": round(exact, 4),
        "json_valid_rate": round(jok, 4),
        "sec_per_page": round(avg_s, 2),
        "total_sec": round(time.time() - t0, 2),
    }
    print("\n=== VL ABLATION SUMMARY ===", summary)
    pathlib.Path(args.out).write_text(
        json.dumps({"summary": summary, "details": results}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
