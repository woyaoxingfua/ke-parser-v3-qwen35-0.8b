"""Qwen/Qwen3.5-0.8B v2 高质量多题型试卷结构化解析微调脚本（Colab A100 专版）。

注意:
  - 依赖 transformers >= 5.0（Colab 首个 cell 请 pip install -U "transformers>=5.0" accelerate peft）。
  - 官方不建议对 Qwen3.5 使用 4-bit QLoRA（量化退化明显）；本脚本默认使用 bf16 全参 SFT，
    也支持 --mode lora 进行 bf16 LoRA（coverage: attention + MLP + DeltaNet/linear_attn 投影层）。

用法:
  python train_qwen35_v2.py --data ds --out ckpt_v2 --mode full --epochs 3 --lr 2e-5
  python train_qwen35_v2.py --data ds --out ckpt_v2_lora --mode lora --epochs 3 --lr 2e-4
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import pathlib
from typing import Any

import torch
from transformers import AutoTokenizer, Trainer, TrainingArguments


def load_model(model_name: str, dtype: torch.dtype):
    """兼容 transformers>=5.0 原生多模态 Qwen3.5 的加载方式。"""
    kwargs: dict[str, Any] = {"dtype": dtype}
    try:
        from transformers import AutoModelForImageTextToText

        try:
            model = AutoModelForImageTextToText.from_pretrained(
                model_name, attn_implementation="sdpa", **kwargs
            )
        except Exception:
            model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
        print(f"[MODEL] Loaded via AutoModelForImageTextToText: {type(model).__name__}", flush=True)
        return model
    except Exception as e1:
        print(f"[WARN] AutoModelForImageTextToText failed ({e1}), trying AutoModelForCausalLM...", flush=True)
        from transformers import AutoModelForCausalLM

        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, attn_implementation="sdpa", **kwargs
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        print(f"[MODEL] Loaded via AutoModelForCausalLM: {type(model).__name__}", flush=True)
        return model


def _apply_lora_bf16(model, r: int, alpha: int, dropout: float):
    from peft import LoraConfig, get_peft_model

    # 覆盖标准注意力 + MLP + Qwen3.5 Gated DeltaNet 线性注意力层（排除视觉塔以专注文本结构化）
    candidate_names = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_qkvz", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    }
    found = set()
    for name, module in model.named_modules():
        if any(k in name for k in ("visual", "vision_tower", "patch_embed", "merger")):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in candidate_names and isinstance(module, torch.nn.Linear):
            found.add(leaf)
    targets = sorted(found) if found else ["q_proj", "k_proj", "v_proj", "o_proj"]
    print(f"[LoRA] Target linear modules: {targets}", flush=True)
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def _freeze_vision_tower(model) -> None:
    """纯文本 SFT 时冻结视觉塔，省显存、提速且保护原生视觉表征。"""
    frozen = 0
    for name, param in model.named_parameters():
        if any(k in name for k in ("visual", "vision_tower", "vision_model", "merger")):
            param.requires_grad = False
            frozen += param.numel()
    if frozen:
        print(f"[FREEZE] Froze vision encoder params: {frozen / 1e6:.2f}M", flush=True)


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ds")
    ap.add_argument("--out", default="ckpt_v2")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--mode", choices=["full", "lora"], default="full")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # 检测 apply_chat_template 是否支持 enable_thinking 参数
    tmpl_sig = inspect.signature(tok.apply_chat_template)
    supports_thinking = "enable_thinking" in tmpl_sig.parameters

    eos_piece = "<|im_end|>" if tok.convert_tokens_to_ids("<|im_end|>") is not None else (tok.eos_token or "")

    def encode(rec: dict) -> dict[str, list[int]]:
        m = rec["messages"]
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if supports_thinking:
            kw["enable_thinking"] = False
        prompt = tok.apply_chat_template(m[:2], **kw)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(m[2]["content"] + eos_piece, add_special_tokens=False)["input_ids"]
        ids = (p_ids + c_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + c_ids)[: args.max_len]
        return {"input_ids": ids, "labels": labels}

    data_dir = pathlib.Path(args.data)
    raw_train = load_jsonl(data_dir / "train.jsonl")
    raw_val = load_jsonl(data_dir / "val.jsonl")
    train_ds = [encode(r) for r in raw_train]
    val_ds = [encode(r) for r in raw_val]

    # 丢弃因截断而完全无监督标签的异常样本
    train_ds = [x for x in train_ds if any(lb != -100 for lb in x["labels"])]
    val_ds = [x for x in val_ds if any(lb != -100 for lb in x["labels"])]

    lens = [len(x["input_ids"]) for x in train_ds]
    trunc_cnt = sum(1 for L in lens if L >= args.max_len)
    print(
        f"[DATA] train={len(train_ds)} val={len(val_ds)} "
        f"len_mean={sum(lens)/len(lens):.0f} len_max={max(lens)} truncated={trunc_cnt}",
        flush=True,
    )

    pad_id = tok.pad_token_id

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        L = max(len(x["input_ids"]) for x in batch)
        # 对齐到 8 的倍数提升 TensorCore 效率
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

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[DTYPE] use_bf16={use_bf16} dtype={dtype} mode={args.mode}", flush=True)

    model = load_model(args.model, dtype=dtype)
    if args.mode == "full":
        _freeze_vision_tower(model)
    else:
        _freeze_vision_tower(model)
        model = _apply_lora_bf16(model, args.lora_r, args.lora_alpha, args.lora_dropout)

    if hasattr(model, "enable_input_require_grads") and args.mode == "lora":
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    steps_per_epoch = math.ceil(len(train_ds) / (args.bs * args.ga))
    warmup_steps = max(2, int(steps_per_epoch * args.epochs * 0.05))

    train_args = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.ga,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
    )
    trainer.train()

    final_dir = pathlib.Path(args.out) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "lora":
        print("[SAVE] Merging LoRA weights into base model...", flush=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(final_dir))
    else:
        model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))
    print(f"[DONE] saved final checkpoint to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
