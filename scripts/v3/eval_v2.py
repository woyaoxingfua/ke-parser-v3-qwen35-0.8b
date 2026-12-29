"""v2 多题型统一评测脚本（支持 test_seen / test_unseen / test_real_ocr / test_negative）。

口径与 eval_rules_v2.py 100% 一致，可输出完整分题型指标、幻觉率、负样本 FPR、JSON 合法率与 Markdown 汇总表。

用法:
  python eval_v2.py --ckpt ckpt_v2/final --data ds --split test_seen --out res_v2_seen.json
"""
from __future__ import annotations

import argparse
import collections
import difflib
import inspect
import json
import pathlib
import re
import time
from typing import Any

ALL_TYPES = (
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "composite",
    "coding",
)


def norm(s: Any) -> str:
    return re.sub(r"[\W_]+", "", str(s or "")).lower()


def sim(x: Any, y: Any) -> float:
    nx, ny = norm(x), norm(y)
    if not nx and not ny:
        return 1.0
    if not nx or not ny:
        return 0.0
    return difflib.SequenceMatcher(None, nx, ny).ratio()


def parse_json_array(raw: str) -> tuple[list[dict[str, Any]], bool, bool]:
    """三级容错 JSON 解析，返回 (arr, strict_ok, parse_ok)。
    Level 1: 严格 json.loads
    Level 2: json.loads(..., strict=False)（容忍裸 \\t 等控制字符）
    Level 3: 修复未转义 LaTeX 反斜杠后再 strict=False 解析
    """
    txt = str(raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()

    # Level 1: 严格解析
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return obj, True, True
    except Exception:
        pass

    # 提取候选数组文本
    cand = txt
    m = re.search(r"\[[\s\S]*\]", txt)
    if m:
        cand = m.group(0)

    # Level 2: 容忍裸控制字符
    try:
        obj = json.loads(cand, strict=False)
        if isinstance(obj, list):
            return obj, False, True
    except Exception:
        pass

    # Level 3: 修复未转义的 LaTeX 反斜杠（如 \frac, \lim, \tan, \sum 等）
    repaired = re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", cand)
    try:
        obj = json.loads(repaired, strict=False)
        if isinstance(obj, list):
            return obj, False, True
    except Exception:
        pass

    return [], False, False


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
            "is_negative": True,
            "neg_fp": int(len(pred) > 0),
            "gold": 0,
            "pred": len(pred),
            "matched": 0,
            "type_ok": 0,
            "stem_ok": 0,
            "choice_gold": 0,
            "opts_ok": 0,
            "comp_gold": 0,
            "comp_sub_ok": 0,
            "code_gold": 0,
            "code_ok": 0,
            "ans_gold": 0,
            "ans_ok": 0,
            "ans_sim_sum": 0.0,
            "noans_gold": 0,
            "halluc_cnt": 0,
            "by_type": {},
        }

    used: set[int] = set()
    by_type: dict[str, dict[str, int]] = {}

    def bt(t: str) -> dict[str, int]:
        return by_type.setdefault(t, {"gold": 0, "pred": 0, "matched": 0, "ans_gold": 0, "ans_ok": 0})

    for p in pred:
        pt = str(p.get("type", "") or "unknown")
        bt(pt)["pred"] += 1

    r: dict[str, Any] = {
        "is_negative": False,
        "neg_fp": 0,
        "gold": len(gold),
        "pred": len(pred),
        "matched": 0,
        "type_ok": 0,
        "stem_ok": 0,
        "choice_gold": 0,
        "opts_ok": 0,
        "comp_gold": 0,
        "comp_sub_ok": 0,
        "code_gold": 0,
        "code_ok": 0,
        "ans_gold": 0,
        "ans_ok": 0,
        "ans_sim_sum": 0.0,
        "noans_gold": 0,
        "halluc_cnt": 0,
        "by_type": by_type,
    }

    for g in gold:
        gt = g["type"]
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

        # 题干匹配（threshold >= 0.72 兼顾真实 OCR 噪点）
        best_s, best_j = 0.0, None
        for j, p in enumerate(pred):
            if j in used:
                continue
            s = sim(g["stem"], p.get("stem", ""))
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

            # 选项全对
            if gt in ("single_choice", "multi_choice"):
                go = g.get("options", {}) or {}
                po = p.get("options", {}) or {}
                if go and all(norm(go.get(k)) == norm(po.get(k)) for k in go):
                    r["opts_ok"] += 1

            # composite 子问结构对齐
            if gt == "composite":
                gsubs = g.get("sub_questions", []) or []
                psubs = p.get("sub_questions", []) or []
                if len(psubs) == len(gsubs) and all(
                    sim(gs["stem"], ps.get("stem", "")) >= 0.75
                    for gs, ps in zip(gsubs, psubs)
                ):
                    r["comp_sub_ok"] += 1

            # coding 代码块保留度
            if gt == "coding":
                if ("```" in g["stem"]) == ("```" in str(p.get("stem", ""))) and best_s >= 0.85:
                    r["code_ok"] += 1

            # 答案评测 & 幻觉检测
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


def summarize(res: list[dict[str, Any]], label: str, total_sec: float) -> dict[str, Any]:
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

    by_type_agg: dict[str, dict[str, Any]] = {}
    for t in ALL_TYPES:
        tg = sum(r["by_type"].get(t, {}).get("gold", 0) for r in pos)
        tp = sum(r["by_type"].get(t, {}).get("pred", 0) for r in pos)
        tm = sum(r["by_type"].get(t, {}).get("matched", 0) for r in pos)
        tag = sum(r["by_type"].get(t, {}).get("ans_gold", 0) for r in pos)
        tao = sum(r["by_type"].get(t, {}).get("ans_ok", 0) for r in pos)
        if tg or tp:
            by_type_agg[t] = {
                "gold": tg, "pred": tp, "matched": tm,
                "recall": round(tm / max(tg, 1), 4),
                "precision": round(tm / max(tp, 1), 4),
                "ans_acc": round(tao / max(tag, 1), 4) if tag else None,
            }

    summary = {
        "label": label,
        "docs": n,
        "pos_docs": len(pos),
        "neg_docs": len(neg),
        "gold_q": g,
        "pred_q": p,
        "matched_q": m,
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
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
        "by_type": by_type_agg,
    }
    return summary


def _fmt_pct(v: Any) -> str:
    return "-" if v is None else f"{v:.1%}"


def print_summary(s: dict[str, Any]) -> None:
    print(f"\n=== SUMMARY [{s['label']}] (docs={s['docs']}, {s['sec_per_doc']:.2f}s/doc) ===")
    if s["pos_docs"]:
        print(
            f"  题召回={s['recall']:.1%}  精确={s['precision']:.1%}  F1={s['f1']:.1%}  "
            f"题型准确={s['type_acc']:.1%}  题干完全={s['stem_exact']:.1%}"
        )
        print(
            f"  选项全对={_fmt_pct(s['opts_exact'])}  "
            f"子问对齐={_fmt_pct(s['comp_sub_ok'])}  "
            f"代码完整={_fmt_pct(s['code_ok'])}"
        )
        print(
            f"  答案准确={_fmt_pct(s['ans_acc'])}  "
            f"平均相似度={s['ans_avg_sim']}  "
            f"幻觉率={_fmt_pct(s['halluc_rate'])}  "
            f"严格JSON={s['strict_json_rate']:.1%}  容错JSON={s['json_valid_rate']:.1%}"
        )
        for t, d in s["by_type"].items():
            aa = "-" if d["ans_acc"] is None else f"{d['ans_acc']:.1%}"
            print(f"    {t:14s}: G={d['gold']:4d} P={d['pred']:4d} M={d['matched']:4d} R={d['recall']:.1%} P={d['precision']:.1%} Ans={aa}")
    if s["neg_docs"]:
        print(
            f"  负样本误报率 FPR={s['neg_fpr']:.1%} ({int(round(s['neg_fpr']*s['neg_docs']))}/{s['neg_docs']})  "
            f"严格JSON={s['strict_json_rate']:.1%}  容错JSON={s['json_valid_rate']:.1%}"
        )


def _load_model_for_eval(ckpt: str):
    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ckpt)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    try:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=dtype).cuda().eval()
    except Exception:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=dtype).cuda().eval()
    return tok, model


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="ds")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=6144)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tok, model = _load_model_for_eval(args.ckpt)
    supports_thinking = "enable_thinking" in inspect.signature(tok.apply_chat_template).parameters

    rows = [json.loads(l) for l in open(pathlib.Path(args.data) / f"{args.split}.jsonl", encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["messages"][1]["content"]))
    res = []
    t0 = time.time()
    for s in range(0, len(order), args.bs):
        idx = order[s : s + args.bs]
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if supports_thinking:
            kw["enable_thinking"] = False
        prompts = [tok.apply_chat_template(rows[i]["messages"][:2], **kw) for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for k, i in enumerate(idx):
            txt = tok.decode(out[k][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            pred, strict_ok, parse_ok = parse_json_array(txt)
            gold = json.loads(rows[i]["messages"][2]["content"])
            sc = score_doc(gold, pred)
            sc.update(idx=i, strict_json_ok=strict_ok, json_ok=parse_ok, layout=rows[i]["meta"]["layout"])
            res.append(sc)
        print(f"  [{args.split}] {s + len(idx)}/{len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    summary = summarize(res, args.split, time.time() - t0)
    print_summary(summary)
    pathlib.Path(args.out).write_text(
        json.dumps({"summary": summary, "details": res}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
