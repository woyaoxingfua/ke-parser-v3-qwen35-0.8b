"""v3 Stage 3a：通用位置增强 SFT 轻量增量热身脚本（Colab A100 专版）。

在 v2 已验证的 Qwen3.5-0.8B 全参 SFT 架构上精简升级：
  - 加载 v2 最优权重（默认 ckpt_v2/final，transformers >= 5.0 + AutoModelForImageTextToText，bf16）；
  - 在 ds/v3_sft_patch.jsonl（320 份：通用题首内联答案增强 + 高密度 LaTeX 转义专项 + v2 分层回放）
    上做 1 epoch 轻量增量微调（默认 lr=8e-6，bs=1，ga=16），约 5~8 分钟；
  - 按 95/5 分层切出 tiny val（负样本 / 正样本各自分层），也可 --val_ratio 0 全量训练；
  - save_strategy="no" 不留中间 checkpoint，训练结束直接保存完整 final/（model + tokenizer），
    供 Stage 3b GRPO 与三阶段消融评测直接加载，节省时间与磁盘。

避坑（沿用 v2 已验证经验）：
  - tok.get_vocab() 绝不放进循环（Qwen3.5 词表 248,320，循环调用会卡死）；
  - 只通过 apply_chat_template(..., enable_thinking=False) 构造 prompt，并动态检查签名；
  - 冻结视觉塔，仅训练文本侧参数；
  - 40GB A100 建议环境变量 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。

用法:
  python train_v3_sft_patch.py --model ckpt_v2/final --data ds/v3_sft_patch.jsonl --out ckpt_v21_sft
  python train_v3_sft_patch.py --smoke          # 只取前 4 条训练 1 step 验证整条链路
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import pathlib
import random
import time
from typing import Any

import torch
from transformers import AutoTokenizer, Trainer, TrainingArguments


# ---------------------------------------------------------------------------
# 模型加载 / 冻结 / 工具
# ---------------------------------------------------------------------------
def load_model(model_name: str, dtype: torch.dtype):
    """兼容 transformers>=5.0 原生多模态 Qwen3.5 的加载方式（sdpa 失败自动回退）。"""
    kwargs: dict[str, Any] = {"dtype": dtype}
    try:
        from transformers import AutoModelForImageTextToText

        try:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name, attn_implementation="sdpa", **kwargs
            )
        except Exception as e_sdpa:
            print(f"[WARN] sdpa 加载失败({e_sdpa})，回退默认注意力实现...", flush=True)
            model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
        print(f"[MODEL] Loaded via AutoModelForImageTextToText: {type(model).__name__}", flush=True)
        return model
    except Exception as e1:
        print(f"[WARN] AutoModelForImageTextToText 不可用 ({e1})，回退 AutoModelForCausalLM...", flush=True)
        from transformers import AutoModelForCausalLM

        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, attn_implementation="sdpa", **kwargs
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        print(f"[MODEL] Loaded via AutoModelForCausalLM: {type(model).__name__}", flush=True)
        return model


def _freeze_vision_tower(model) -> None:
    """纯文本 SFT 时冻结视觉塔：省显存、提速，并保护原生视觉表征不被文本任务带偏。"""
    frozen = 0
    for name, param in model.named_parameters():
        if any(k in name for k in ("visual", "vision_tower", "vision_model", "patch_embed", "merger")):
            param.requires_grad = False
            frozen += param.numel()
    if frozen:
        print(f"[FREEZE] 冻结视觉编码器参数: {frozen / 1e6:.2f}M", flush=True)


def _supports_thinking_kwarg(tok) -> bool:
    """动态检查 apply_chat_template 是否接受 enable_thinking（显式参数或 **kwargs 透传给 Jinja 均可）。"""
    try:
        sig = inspect.signature(tok.apply_chat_template)
    except (TypeError, ValueError):
        return False
    if "enable_thinking" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _eos_suffix(tok) -> str:
    """assistant 目标串末尾需要补的结束符（与 v2 训练口径保持一致）。"""
    try:
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    except Exception:
        im_end_id = None
    unk_id = getattr(tok, "unk_token_id", None)
    if im_end_id is not None and (unk_id is None or im_end_id != unk_id):
        return "<|im_end|>"
    return tok.eos_token or ""


def _save_chat_template(tok, out_dir: pathlib.Path) -> None:
    """确保 final/ 目录下存在 chat_template.jinja，方便评测/部署端直接复用。"""
    ct = getattr(tok, "chat_template", None)
    if not ct:
        return
    path = out_dir / "chat_template.jinja"
    if not path.exists():
        try:
            path.write_text(ct, encoding="utf-8")
        except Exception as e:
            print(f"[WARN] 写入 chat_template.jinja 失败: {e}", flush=True)


def _enable_gradient_checkpointing(model) -> None:
    if not hasattr(model, "gradient_checkpointing_enable"):
        return
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    except Exception as e:
        print(f"[WARN] 开启 gradient checkpointing 失败: {e}", flush=True)


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def _is_negative_record(rec: dict) -> bool:
    """判断一条 SFT 记录是否为负样本（金标为空数组 []）。"""
    meta = rec.get("meta") or {}
    if "is_negative" in meta:
        return bool(meta["is_negative"])
    layout = meta.get("layout") or {}
    if "is_negative" in layout:
        return bool(layout["is_negative"])
    try:
        return len(json.loads(rec["messages"][2]["content"])) == 0
    except Exception:
        return False


def stratified_split(
    raw: list[dict], val_ratio: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """按 is_negative 分层切出 tiny val（默认 5%），保证验证集覆盖正/负两类文档。"""
    if val_ratio <= 0 or len(raw) <= 8:
        return list(raw), []
    rng = random.Random(seed)
    train: list[dict] = []
    val: list[dict] = []
    strata: dict[bool, list[dict]] = {False: [], True: []}
    for r in raw:
        strata[_is_negative_record(r)].append(r)
    for key in (False, True):
        items = list(strata[key])
        rng.shuffle(items)
        n_val = int(round(len(items) * val_ratio))
        if len(items) >= 20:
            n_val = max(1, n_val)
        else:
            n_val = max(0, min(n_val, max(len(items) - 1, 0)))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="v3 Stage 3a: 通用位置增强 SFT 增量热身")
    ap.add_argument("--model", default="ckpt_v2/final", help="起始权重（v2 全参 SFT final）")
    ap.add_argument("--data", default="ds/v3_sft_patch.jsonl", help="v3 SFT patch jsonl 文件（或所在目录）")
    ap.add_argument("--out", default=None, help="输出目录（默认 ckpt_v21_sft；--smoke 时为 ckpt_v21_sft_smoke）")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--bs", type=int, default=1, help="per_device_train_batch_size")
    ap.add_argument("--ga", type=int, default=16, help="gradient_accumulation_steps")
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--val_ratio", type=float, default=0.05, help="分层验证集比例；0 表示全量训练不做验证")
    ap.add_argument("--logging_steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="只取前 4 条训练 1 step，验证整条链路")
    args = ap.parse_args()

    if args.smoke:
        if args.out is None:
            args.out = "ckpt_v21_sft_smoke"
        else:
            args.out = f"{args.out}_smoke"
    elif args.out is None:
        args.out = "ckpt_v21_sft"

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    t_start = time.time()

    # ---- tokenizer ----
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    supports_thinking = _supports_thinking_kwarg(tok)
    eos_suffix = _eos_suffix(tok)
    print(
        f"[TOK] pad_id={tok.pad_token_id} eos_id={tok.eos_token_id} "
        f"eos_suffix={eos_suffix!r} supports_enable_thinking={supports_thinking}",
        flush=True,
    )

    def encode(rec: dict) -> dict[str, list[int]]:
        m = rec["messages"]
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if supports_thinking:
            kw["enable_thinking"] = False
        prompt = tok.apply_chat_template(m[:2], **kw)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(str(m[2]["content"]) + eos_suffix, add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + c_ids)[: args.max_len]
        return {"input_ids": ids, "labels": labels}

    # ---- 数据 ----
    data_path = pathlib.Path(args.data)
    if data_path.is_dir():
        data_path = data_path / "v3_sft_patch.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(f"找不到 SFT patch 数据文件: {data_path}")
    raw_all = load_jsonl(data_path)
    if not raw_all:
        raise ValueError(f"数据文件为空: {data_path}")

    if args.smoke:
        raw_train = raw_all[:4]
        raw_val: list[dict] = []
        print(f"[SMOKE] 只取前 {len(raw_train)} 条训练 1 step", flush=True)
    else:
        raw_train, raw_val = stratified_split(raw_all, args.val_ratio, args.seed)

    train_ds = [encode(r) for r in raw_train]
    val_ds = [encode(r) for r in raw_val]

    # 丢弃因截断而完全无监督标签的异常样本
    train_ds = [x for x in train_ds if any(lb != -100 for lb in x["labels"])]
    val_ds = [x for x in val_ds if any(lb != -100 for lb in x["labels"])]
    if not train_ds:
        raise RuntimeError("训练集编码后为空（可能 max_len 太小），请检查 --max_len。")

    lens = [len(x["input_ids"]) for x in train_ds]
    trunc_cnt = sum(1 for L in lens if L >= args.max_len)
    print(
        f"[DATA] file={data_path} raw={len(raw_all)} train={len(train_ds)} val={len(val_ds)} "
        f"len_mean={sum(lens) / len(lens):.0f} len_max={max(lens)} truncated={trunc_cnt}",
        flush=True,
    )
    pad_id = tok.pad_token_id

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        # 对齐到 8 的倍数提升 TensorCore 效率（与 v2 一致）
        L = max(len(x["input_ids"]) for x in batch)
        L = ((L + 7) // 8) * 8
        return {
            "input_ids": torch.tensor(
                [x["input_ids"] + [pad_id] * (L - len(x["input_ids"])) for x in batch],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [[1] * len(x["input_ids"]) + [0] * (L - len(x["input_ids"])) for x in batch],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [x["labels"] + [-100] * (L - len(x["labels"])) for x in batch],
                dtype=torch.long,
            ),
        }

    # ---- 模型 ----
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[DTYPE] cuda={torch.cuda.is_available()} use_bf16={use_bf16} dtype={dtype}", flush=True)

    model = load_model(args.model, dtype=dtype)
    _freeze_vision_tower(model)
    _enable_gradient_checkpointing(model)
    model.config.use_cache = False

    # ---- 训练参数 ----
    if args.smoke:
        max_steps = 1
        warmup_steps = 0
        logging_steps = 1
    else:
        micro_per_epoch = math.ceil(len(train_ds) / max(args.bs, 1))
        total_steps = max(1, math.ceil(micro_per_epoch / max(args.ga, 1)) * int(math.ceil(args.epochs)))
        max_steps = -1
        warmup_steps = (
            max(1, int(round(total_steps * args.warmup_ratio))) if args.warmup_ratio > 0 else 0
        )
        warmup_steps = min(warmup_steps, max(total_steps - 1, 0))
        logging_steps = max(1, args.logging_steps)
        print(f"[STEPS] 预计 optimizer steps={total_steps} warmup_steps={warmup_steps}", flush=True)

    use_eval = bool(val_ds) and not args.smoke

    train_args = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.ga,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=logging_steps,
        eval_strategy="epoch" if use_eval else "no",
        save_strategy="no",  # 不留中间 checkpoint，最后直接保存 final/
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=args.seed,
    )

    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=collate,
    )
    if use_eval:
        trainer_kwargs["eval_dataset"] = val_ds

    trainer = Trainer(**trainer_kwargs)

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    # ---- 保存完整 final/（训练结束后打开 use_cache，评测生成可走 KV Cache 更快） ----
    final_dir = pathlib.Path(args.out) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.config.use_cache = True
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.use_cache = True
    except Exception:
        pass
    model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))
    _save_chat_template(tok, final_dir)

    total_bytes = 0
    print(f"[SAVE] final checkpoint 文件清单 ({final_dir}):", flush=True)
    for f in sorted(final_dir.rglob("*")):
        if f.is_file():
            sz = f.stat().st_size
            total_bytes += sz
            print(f"  {f.relative_to(final_dir)}  {sz / 1e6:.2f} MB", flush=True)

    print(
        f"[DONE] Stage 3a SFT 增量热身完成 | 训练耗时 {elapsed / 60:.1f} 分钟 | "
        f"总耗时 {(time.time() - t_start) / 60:.1f} 分钟 | final={final_dir} ({total_bytes / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
