"""v3 Stage 3b：可验证规则强化学习 RLVR / GRPO 训练脚本（Colab Pro A100-SXM4-40GB 专版）。

流程:
  1. 手动加载 Stage 3a 的 SFT 权重（默认 ckpt_v21_sft/final，bf16，AutoModelForImageTextToText）；
  2. 冻结视觉塔，挂 peft bf16 LoRA（默认 r=16 / alpha=32 / dropout=0.05，自动探测所有线性层，
     覆盖 Gated DeltaNet 的 in_proj_qkv / in_proj_qkvz / in_proj_z / in_proj_a / in_proj_b / out_proj）；
  3. 读取 ds/v3_grpo_pool.jsonl，提前用 apply_chat_template(..., tokenize=False,
     add_generation_prompt=True, enable_thinking=False) 预格式化成纯字符串 "prompt"，
     只保留 prompt / gold_json / is_negative 三列构建 datasets.Dataset，
     彻底避开 GRPOTrainer 对多模态 processor / thinking 模板的兼容坑；
  4. 动态探测 trl.GRPOConfig / trl.GRPOTrainer 的签名，过滤版本间改名/删除的字段
     （兼容 trl 0.15 ~ 0.25+），并兼容 processing_class=tok 或 tokenizer=tok；
  5. reward_v3.ke_rlvr_reward_func 作为唯一可验证奖励，外包一层统计打印器：
     每 10 次调用在 stdout 打印一次 strict% / fail% / f1 / ans_acc / halluc / neg_ok%；
  6. 训练完成后自动 merge_and_unload() 合并 LoRA 到基座，保存完整 final/（含 tokenizer 与
     chat_template.jinja），并打印训练耗时与文件清单。

用法:
  python train_v3_grpo.py --model ckpt_v21_sft/final --data ds/v3_grpo_pool.jsonl --out ckpt_v3_grpo
  python train_v3_grpo.py --smoke     # 4 条数据 / 2 步 / 2 代 / 128 token 快速冒烟
"""
from __future__ import annotations

import os

# 必须在首次 CUDA 初始化之前设置：缓解 40GB A100 长序列（2048 completion + 248K 词表 logits）碎片化 OOM
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import inspect
import json
import pathlib
import sys
import time
from typing import Any, Callable

# 与脚本同目录的 reward_v3.py 可直接导入（Colab 打包后位于 scripts/ 下）
_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import torch
from transformers import AutoTokenizer

try:
    from reward_v3 import ke_rlvr_reward_func, score_single_completion
except Exception as _e:  # pragma: no cover
    raise ImportError(
        f"无法从 {_HERE} 导入 reward_v3.py（{type(_e).__name__}: {_e}）。"
        "请确认 scripts/reward_v3.py 已随 ke_v3_colab_pack.zip 一并上传。"
    ) from _e


# ---------------------------------------------------------------------------
# 模型 / LoRA 工具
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
    """冻结视觉塔：RLVR 只优化文本侧 JSON 结构化策略，省显存且保护原生视觉表征。"""
    frozen = 0
    for name, param in model.named_parameters():
        if any(k in name for k in ("visual", "vision_tower", "vision_model", "patch_embed", "merger")):
            param.requires_grad = False
            frozen += param.numel()
    if frozen:
        print(f"[FREEZE] 冻结视觉编码器参数: {frozen / 1e6:.2f}M", flush=True)


def _apply_lora_bf16(model, r: int, alpha: int, dropout: float):
    """挂 peft bf16 LoRA：自动探测注意力 + MLP + Gated DeltaNet 线性注意力投影层（排除视觉塔）。"""
    from peft import LoraConfig, get_peft_model

    candidate_names = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_qkvz", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    }
    vision_keys = ("visual", "vision_tower", "vision_model", "patch_embed", "merger")
    found: set[str] = set()
    for name, module in model.named_modules():
        if any(k in name for k in vision_keys):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in candidate_names and isinstance(module, torch.nn.Linear):
            found.add(leaf)
    targets = sorted(found) if found else ["q_proj", "k_proj", "v_proj", "o_proj"]
    print(f"[LoRA] 探测到目标线性层 ({len(targets)} 类): {targets}", flush=True)

    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    try:
        model.print_trainable_parameters()
    except Exception:
        pass
    return model


def _supports_thinking_kwarg(tok) -> bool:
    try:
        sig = inspect.signature(tok.apply_chat_template)
    except (TypeError, ValueError):
        return False
    if "enable_thinking" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _save_chat_template(tok, out_dir: pathlib.Path) -> None:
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
        try:
            model.gradient_checkpointing_enable()
        except Exception as e:
            print(f"[WARN] 开启 gradient checkpointing 失败: {e}", flush=True)
    except Exception as e:
        print(f"[WARN] 开启 gradient checkpointing 失败: {e}", flush=True)


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


# ---------------------------------------------------------------------------
# 奖励函数包装 + 实时统计打印
# ---------------------------------------------------------------------------
def _as_list(x: Any, n: int) -> list[Any]:
    if isinstance(x, (list, tuple)):
        out = list(x)
    elif x is None:
        out = [None] * n
    else:
        out = [x] * n
    if len(out) < n:
        fill = out[-1] if out else None
        out.extend([fill] * (n - len(out)))
    return out[:n]


def _f(v: Any) -> float:
    try:
        if v is None:
            return 0.0
        return float(v)
    except (TypeError, ValueError):
        return 0.0


class RewardStats:
    """累计统计每次 GRPO 批次的奖励分项，每 print_every 次调用打印一次均值。"""

    def __init__(self, print_every: int = 10):
        self.print_every = max(1, int(print_every))
        self.calls = 0
        self.n = 0
        self.score_sum = 0.0
        self.strict = 0
        self.fail = 0
        self.pos_n = 0
        self.f1_sum = 0.0
        self.ans_sum = 0.0
        self.halluc_sum = 0.0
        self.neg_n = 0
        self.neg_ok = 0

    def update(self, scores: list[float], details: list[dict], negs: list[bool]) -> None:
        self.calls += 1
        for s, d, ng in zip(scores, details, negs):
            self.n += 1
            self.score_sum += _f(s)
            lvl = str(d.get("level", "failed"))
            if lvl == "strict":
                self.strict += 1
            if lvl == "failed":
                self.fail += 1
            if ng:
                self.neg_n += 1
                # 负样本：严格 [] (+1.0) 或容错 [] (+0.3) 视为正确；误报(-1.5)/解析失败(-1.2) 视为失败
                if _f(s) > 0.0:
                    self.neg_ok += 1
            else:
                self.pos_n += 1
                self.f1_sum += _f(d.get("f1"))
                self.ans_sum += _f(d.get("ans_acc"))
                self.halluc_sum += _f(d.get("halluc_rate"))
        if self.calls % self.print_every == 0:
            self.print_stats()

    def print_stats(self) -> None:
        n = max(self.n, 1)
        pos = max(self.pos_n, 1)
        neg = max(self.neg_n, 1)
        print(
            f"[REWARD #{self.calls}] samples={self.n} "
            f"mean_score={self.score_sum / n:+.4f} | "
            f"strict={self.strict / n:.1%} fail={self.fail / n:.1%} "
            f"f1={self.f1_sum / pos:.4f} ans_acc={self.ans_sum / pos:.4f} "
            f"halluc={self.halluc_sum / pos:.4f} "
            f"neg_ok={self.neg_ok / neg:.1%} (pos={self.pos_n}, neg={self.neg_n})",
            flush=True,
        )


def make_reward_func(stats: RewardStats) -> Callable:
    """把 reward_v3 包装成 GRPOTrainer 兼容的 reward_func，并顺带累计分项统计。

    兼容各版本 TRL 的调用约定：
      - 旧版: reward_func(prompts=..., completions=..., **kwargs)
      - 新版: reward_func(completions, **kwargs) 或 reward_func(completions=completions, **kwargs)
    """

    def reward_func(*args: Any, completions: Any = None, prompts: Any = None, **kwargs: Any) -> list[float]:
        if completions is None:
            if len(args) >= 2:  # (prompts, completions) 位置参数
                completions = args[1]
            elif len(args) == 1:
                completions = args[0]
            else:
                completions = []
        if isinstance(completions, str):
            completions = [completions]
        completions = list(completions)
        n = len(completions)

        gold_list = _as_list(kwargs.pop("gold_json", None), n)
        neg_list = [bool(x) for x in _as_list(kwargs.pop("is_negative", None), n)]
        gold_list = ["[]" if g is None else str(g) for g in gold_list]

        # 1) 训练实际使用的奖励：严格走 reward_v3.ke_rlvr_reward_func（保证与评测口径完全一致）
        scores: list[float]
        try:
            raw_scores = ke_rlvr_reward_func(completions, gold_json=gold_list, is_negative=neg_list)
            if len(raw_scores) != n:
                raise ValueError(f"ke_rlvr_reward_func 返回长度 {len(raw_scores)} != {n}")
            scores = [_f(s) for s in raw_scores]
        except Exception as e:
            print(f"[REWARD][WARN] ke_rlvr_reward_func 调用异常({type(e).__name__}: {e})，回退逐条打分", flush=True)
            scores = []
            for c, g, ng in zip(completions, gold_list, neg_list):
                try:
                    scores.append(_f(score_single_completion(c, g, ng)["score"]))
                except Exception:
                    scores.append(-1.2)

        # 2) 仅用于 stdout 统计分项（score_single_completion 轻量纯 Python，开销相对生成可忽略）
        details: list[dict] = []
        for c, g, ng in zip(completions, gold_list, neg_list):
            try:
                d = score_single_completion(c, g, ng)
                if not isinstance(d, dict):
                    raise TypeError("score_single_completion 未返回 dict")
            except Exception:
                d = {"score": -1.2, "level": "failed", "is_negative": ng, "f1": 0.0, "ans_acc": 0.0, "halluc_rate": 0.0}
            details.append(d)

        try:
            stats.update(scores, details, neg_list)
        except Exception as e:  # 统计逻辑绝不影响训练
            print(f"[REWARD][WARN] 统计更新异常: {e}", flush=True)

        return scores

    reward_func.__name__ = "ke_rlvr_reward"
    return reward_func


# ---------------------------------------------------------------------------
# trl 版本兼容：GRPOConfig / GRPOTrainer 构建
# ---------------------------------------------------------------------------
def _accepted_init_params(cls: type) -> set[str]:
    """收集类 MRO 上所有 __init__ 的显式参数字段名（过滤不同 trl/transformers 版本的字段增删）。"""
    names: set[str] = set()
    for c in cls.__mro__:
        if c is object:
            continue
        init = c.__dict__.get("__init__")
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (TypeError, ValueError):
            continue
        for pname, p in sig.parameters.items():
            if pname == "self":
                continue
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            names.add(pname)
    return names


def build_grpo_config(GRPOConfig, candidates: dict[str, Any]):
    accepted = _accepted_init_params(GRPOConfig)
    kept = {k: v for k, v in candidates.items() if k in accepted}
    dropped = sorted(set(candidates) - set(kept))
    if dropped:
        print(f"[trl-compat] 当前 trl 的 GRPOConfig 不接受以下字段，已自动跳过: {dropped}", flush=True)
    print(f"[trl-compat] GRPOConfig 生效字段: {sorted(kept.keys())}", flush=True)

    cfg = None
    for _ in range(8):
        try:
            cfg = GRPOConfig(**kept)
            break
        except TypeError as e:
            msg = str(e)
            bad = next((k for k in kept if k in msg), None)
            if bad is None:
                raise
            print(f"[trl-compat][WARN] GRPOConfig 拒绝字段 {bad!r}（{msg}），剔除后重试", flush=True)
            kept.pop(bad, None)
            dropped.append(bad)
    if cfg is None:
        raise RuntimeError("无法构造 GRPOConfig，请检查 trl 版本兼容性。")
    return cfg, sorted(set(dropped))


def build_grpo_trainer(GRPOTrainer, model, reward_func, grpo_args, dataset, tok):
    params = inspect.signature(GRPOTrainer.__init__).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "reward_funcs": [reward_func],
        "args": grpo_args,
        "train_dataset": dataset,
    }
    # 兼容 processing_class（trl >= 0.15/0.16+）与旧命名 tokenizer
    if "processing_class" in params:
        kwargs["processing_class"] = tok
        print("[trl-compat] GRPOTrainer 使用 processing_class=tok", flush=True)
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tok
        print("[trl-compat] GRPOTrainer 使用 tokenizer=tok", flush=True)
    else:
        kwargs["processing_class"] = tok
        print("[trl-compat] GRPOTrainer 未显式声明 processing_class/tokenizer，默认按 processing_class 传入", flush=True)
    if "reward_processing_classes" in params:
        kwargs["reward_processing_classes"] = [None]

    try:
        return GRPOTrainer(**kwargs)
    except TypeError as e:
        print(f"[trl-compat][WARN] GRPOTrainer 首次构造 TypeError({e})，尝试降级兼容参数重试...", flush=True)
        kwargs.pop("reward_processing_classes", None)
        if "processing_class" in kwargs:
            kwargs["tokenizer"] = kwargs.pop("processing_class")
        return GRPOTrainer(**kwargs)


# ---------------------------------------------------------------------------
# LoRA 合并与保存
# ---------------------------------------------------------------------------
def _find_peft_and_merge(*candidates):
    """在 trainer.model / trainer.model_wrapped / 原始 model 中寻找 PeftModel 并 merge_and_unload。"""
    tried: set[int] = set()
    for cand in candidates:
        if cand is None:
            continue
        objs = [cand]
        inner = getattr(cand, "module", None)  # 剥离 DDP / DataParallel 包装
        if inner is not None:
            objs.append(inner)
        for obj in objs:
            if obj is None or id(obj) in tried:
                continue
            tried.add(id(obj))
            if hasattr(obj, "peft_config") and hasattr(obj, "merge_and_unload"):
                try:
                    print(f"[SAVE] 检测到 PeftModel({type(obj).__name__})，执行 merge_and_unload() ...", flush=True)
                    merged = obj.merge_and_unload()
                    if merged is not None:
                        return merged, True
                except Exception as e:
                    print(f"[SAVE][WARN] merge_and_unload 失败({type(e).__name__}: {e})，尝试下一个候选...", flush=True)
    return None, False


def _save_final(merged, tok, final_dir: pathlib.Path) -> None:
    final_dir.mkdir(parents=True, exist_ok=True)
    try:
        merged.config.use_cache = True
        if hasattr(merged, "generation_config") and merged.generation_config is not None:
            merged.generation_config.use_cache = True
    except Exception:
        pass
    merged.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))
    _save_chat_template(tok, final_dir)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="v3 Stage 3b: RLVR / GRPO（Qwen3.5-0.8B + LoRA）")
    ap.add_argument("--model", default="ckpt_v21_sft/final", help="Stage 3a SFT final 权重")
    ap.add_argument("--data", default="ds/v3_grpo_pool.jsonl", help="GRPO 在线 rollout 题池 jsonl 文件（或所在目录）")
    ap.add_argument("--out", default=None, help="输出目录（默认 ckpt_v3_grpo；--smoke 时为 ckpt_v3_grpo_smoke）")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL 正则系数（对 SFT 参考策略）")
    ap.add_argument("--num_generations", type=int, default=4, help="每个 prompt 采样条数")
    ap.add_argument("--bs", type=int, default=4, help="per_device_train_batch_size（需为 num_generations 整数倍）")
    ap.add_argument("--ga", type=int, default=4, help="gradient_accumulation_steps")
    ap.add_argument("--max_steps", type=int, default=120)
    ap.add_argument("--max_prompt_length", type=int, default=1536)
    ap.add_argument("--max_completion_length", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--logging_steps", type=int, default=5)
    ap.add_argument("--save_steps", type=int, default=60)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--reward_print_every", type=int, default=10, help="每 N 次奖励调用打印一次分项均值")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="4 条数据 / 2 步 / 2 代 / 128 token 快速冒烟")
    args = ap.parse_args()

    if args.smoke:
        args.out = f"{args.out or 'ckpt_v3_grpo'}_smoke"
        args.max_steps = 2
        args.num_generations = 2
        args.bs = 2
        args.ga = 1
        args.max_completion_length = 128
        args.logging_steps = 1
        args.save_steps = 0
        args.reward_print_every = 1
    elif args.out is None:
        args.out = "ckpt_v3_grpo"

    torch.manual_seed(args.seed)
    print(f"[ENV] PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}", flush=True)

    # ---- 版本信息 ----
    import datasets as datasets_pkg
    import peft as peft_pkg
    import transformers as tf_pkg
    import trl as trl_pkg

    print(
        f"[VER] torch={torch.__version__} transformers={tf_pkg.__version__} trl={trl_pkg.__version__} "
        f"peft={peft_pkg.__version__} datasets={datasets_pkg.__version__}",
        flush=True,
    )
    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)} | mem={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    t_start = time.time()

    # ---- tokenizer ----
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"  # GRPO 批量生成必须左填充
    supports_thinking = _supports_thinking_kwarg(tok)
    print(
        f"[TOK] pad_id={tok.pad_token_id} eos_id={tok.eos_token_id} padding_side={tok.padding_side} "
        f"supports_enable_thinking={supports_thinking}",
        flush=True,
    )

    # ---- 数据：显式预格式化 prompt 为纯字符串 ----
    data_path = pathlib.Path(args.data)
    if data_path.is_dir():
        data_path = data_path / "v3_grpo_pool.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(f"找不到 GRPO 题池文件: {data_path}")
    rows = load_jsonl(data_path)
    if args.smoke:
        rows = rows[:4]
        print(f"[SMOKE] 只取前 {len(rows)} 条，max_steps={args.max_steps}, num_generations={args.num_generations}, "
              f"bs={args.bs}, max_completion_length={args.max_completion_length}", flush=True)
    if not rows:
        raise ValueError(f"GRPO 题池为空: {data_path}")

    tmpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if supports_thinking:
        tmpl_kwargs["enable_thinking"] = False

    records: list[dict[str, Any]] = []
    for r in rows:
        msgs = r["messages"]
        prompt = tok.apply_chat_template(msgs[:2], **tmpl_kwargs)
        gold_json = r.get("gold_json")
        if gold_json is None:
            # 兼容 SFT 格式（messages[2] 为 assistant 金标）作为兜底
            gold_json = msgs[2]["content"] if len(msgs) > 2 else "[]"
        is_neg = r.get("is_negative")
        if is_neg is None:
            meta = r.get("meta") or {}
            is_neg = bool(meta.get("is_negative", (meta.get("layout") or {}).get("is_negative", False)))
        records.append({
            "prompt": str(prompt),
            "gold_json": str(gold_json),
            "is_negative": bool(is_neg),
        })

    n_pos = sum(1 for x in records if not x["is_negative"])
    n_neg = len(records) - n_pos
    try:
        plens = [len(ids) for ids in tok([x["prompt"] for x in records], add_special_tokens=False)["input_ids"]]
        over = sum(1 for L in plens if L > args.max_prompt_length)
        print(
            f"[DATA] file={data_path} total={len(records)} pos={n_pos} neg={n_neg} | "
            f"prompt_tokens mean={sum(plens) / len(plens):.0f} max={max(plens)} "
            f"(>{args.max_prompt_length}: {over})",
            flush=True,
        )
    except Exception as e:
        print(f"[DATA] total={len(records)} pos={n_pos} neg={n_neg}（prompt 长度统计跳过: {e}）", flush=True)

    dataset = Dataset.from_list(records)
    print(f"[DATA] datasets.Dataset 列: {dataset.column_names} | 示例 prompt 长度(chars)={len(records[0]['prompt'])}", flush=True)

    # ---- 模型 + 冻结视觉塔 + bf16 LoRA ----
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    if not use_bf16:
        print("[WARN] 当前 GPU 不支持 bf16，回退 fp16（A100 应始终支持 bf16）。", flush=True)

    model = load_model(args.model, dtype=dtype)
    _freeze_vision_tower(model)
    model = _apply_lora_bf16(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()  # LoRA + gradient checkpointing 必需
        except Exception as e:
            print(f"[WARN] enable_input_require_grads 失败: {e}", flush=True)
    _enable_gradient_checkpointing(model)
    model.config.use_cache = False  # 训练态必须关闭；生成时由 generate 自行处理

    # ---- GRPOConfig（按当前 trl 签名过滤可选字段） ----
    warmup_steps = 0 if args.smoke else max(1, int(round(args.max_steps * 0.05)))
    cfg_candidates: dict[str, Any] = {
        "output_dir": args.out,
        "per_device_train_batch_size": args.bs,
        "gradient_accumulation_steps": args.ga,
        "learning_rate": args.lr,
        "num_generations": args.num_generations,
        "max_steps": args.max_steps,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "beta": args.beta,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "logging_steps": args.logging_steps,
        "logging_first_step": True,
        "save_steps": args.save_steps,
        "save_strategy": "steps" if args.save_steps > 0 else "no",
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "use_vllm": False,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": args.seed,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "max_grad_norm": 1.0,
        "dataloader_num_workers": 0,
        "num_train_epochs": 1.0,
    }
    grpo_args, dropped_cfg = build_grpo_config(GRPOConfig, cfg_candidates)
    print(
        f"[CFG] lr={args.lr} beta={args.beta} num_generations={args.num_generations} bs={args.bs} ga={args.ga} "
        f"max_steps={args.max_steps} max_prompt_length={args.max_prompt_length} "
        f"max_completion_length={args.max_completion_length} temperature={args.temperature} top_p={args.top_p} "
        f"save_steps={args.save_steps} warmup_steps={warmup_steps}",
        flush=True,
    )

    # ---- 奖励函数包装 + 统计 ----
    stats = RewardStats(print_every=args.reward_print_every)
    reward_func = make_reward_func(stats)
    print(
        f"[REWARD] 使用 reward_v3.ke_rlvr_reward_func（每 {args.reward_print_every} 次调用打印累计均值："
        "strict=严格JSON占比 fail=解析失败占比 f1/ans_acc/halluc=正样本均值 neg_ok=负样本正确输出[]占比）",
        flush=True,
    )

    trainer = build_grpo_trainer(GRPOTrainer, model, reward_func, grpo_args, dataset, tok)

    # ---- 训练 ----
    print("\n========== 开始 GRPO/RLVR 训练 ==========", flush=True)
    t0 = time.time()
    try:
        trainer.train()
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(
                "\n[OOM] 显存不足！A100 40GB 请依次尝试：\n"
                "  1) 确认已设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True；\n"
                "  2) 降低并行生成规模：--bs 2 --num_generations 2（注意 bs 需为 num_generations 整数倍）；\n"
                "  3) 缩短生成长度：--max_completion_length 1536；\n"
                "  4) 降低 --max_prompt_length 到 1280。\n",
                flush=True,
            )
        raise
    elapsed = time.time() - t0
    print(f"\n========== GRPO 训练结束，耗时 {elapsed / 60:.1f} 分钟 ==========", flush=True)
    stats.print_stats()

    # ---- 合并 LoRA 并保存完整 final/ ----
    merged, merged_ok = _find_peft_and_merge(
        getattr(trainer, "model", None),
        getattr(trainer, "model_wrapped", None),
        model,
    )
    if merged is None:
        print(
            "[SAVE][WARN] 未找到可合并的 PeftModel（merge_and_unload 不可用），"
            "将直接保存当前模型；如为 adapter 请手动合并。",
            flush=True,
        )
        merged = model

    final_dir = pathlib.Path(args.out) / "final"
    _save_final(merged, tok, final_dir)

    total_bytes = 0
    print(f"[SAVE] merged={merged_ok} | final 目录文件清单 ({final_dir}):", flush=True)
    for f in sorted(final_dir.rglob("*")):
        if f.is_file():
            sz = f.stat().st_size
            total_bytes += sz
            print(f"  {f.relative_to(final_dir)}  {sz / 1e6:.2f} MB", flush=True)

    if torch.cuda.is_available():
        try:
            print(f"[GPU] peak_mem={torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
        except Exception:
            pass

    print(
        f"[DONE] Stage 3b RLVR/GRPO 完成 | 训练耗时 {elapsed / 60:.1f} 分钟 | "
        f"总耗时 {(time.time() - t_start) / 60:.1f} 分钟 | final={final_dir} ({total_bytes / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
