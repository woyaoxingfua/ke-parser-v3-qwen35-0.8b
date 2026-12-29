#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KE-Parser v3 (Qwen3.5-0.8B) OpenAI 兼容端点推理脚本（零第三方依赖）。

仅使用 Python 标准库：argparse / json / re / urllib.request / pathlib / sys。
适用于 llama.cpp `llama serve`、vLLM、Ollama（OpenAI 兼容接口）等任何
提供 POST /v1/chat/completions 的服务。

特性：
  1. 自动从同仓库 deploy/Modelfile.Q8_0 读取 SYSTEM 提示词（逐字一致）；
     若文件缺失则回退到内置的同文本 fallback。
  2. 默认关闭 thinking（chat_template_kwargs: {"enable_thinking": false}），
     与训练 / 评测口径 100% 对齐。
  3. 四级容错 JSON 解析（与 README 第 8.6.1 节协议一致）：
       L1_strict    : 直接严格解析
       L2_fence     : 剥离 Markdown 代码围栏与前后噪声后解析
       L3_latex     : 修复非法 LaTeX 反斜杠转义后解析
       L4_truncated : 截断输出中截取完整对象并闭合数组抢救
  4. 基础 Schema 校验，并区分“合法空数组 []（负样本）”与“解析失败”。
  5. 统计信息输出到 stderr，JSON 结果输出到 stdout，方便管道使用。

用法示例：
  python examples/infer_openai_compatible.py --input examples/sample_exam.txt --pretty
  python examples/infer_openai_compatible.py --input examples/sample_negative.txt
  cat page.txt | python examples/infer_openai_compatible.py --input - --pretty

退出码：
  0  解析成功（且非严格模式下忽略 schema 错误；严格模式要求零错误）
  1  网络请求失败 或 四级 JSON 解析全部失败
  2  严格模式（--strict）下存在 schema 错误，或命中 L4_truncated
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "ke-parser-v3-qwen35-0.8b-Q8_0"
DEFAULT_API_KEY = "none"

ALLOWED_TYPES = (
    "single_choice",
    "multi_choice",
    "true_false",
    "fill_blank",
    "short_answer",
    "composite",
    "coding",
)
REQUIRED_KEYS = ("no", "type", "stem", "options", "sub_questions", "answer", "explanation")
SUB_REQUIRED_KEYS = ("sub_no", "stem", "answer")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEFILE = REPO_ROOT / "deploy" / "Modelfile.Q8_0"

# 与 deploy/Modelfile.Q8_0 中 SYSTEM """...""" 逐字一致的 fallback。
# 请勿手工改动；若 Modelfile 更新，请同步更新此处。
FALLBACK_SYSTEM_PROMPT = """你是高精度试卷与学习资料结构化解析器。将输入的文档文本解析为严格合法的 JSON 数组；若输入为教材正文、技术讲义、实验指导书、README、教学大纲、目录或空白答题卡等非试题内容，必须严格输出空数组 []。
每道题必须包含且仅包含以下字段：
- no: 整数题号（按出现顺序从 1 递增或沿用原题号）
- type: 题型，七选一："single_choice"|"multi_choice"|"true_false"|"fill_blank"|"short_answer"|"composite"|"coding"
- stem: 完整题干文本（剔除题号前缀、页眉页脚、页码与答案；代码题保留缩进与代码块）
- options: 选择题为 {"A":"...","B":"..."} 映射；非选择题为 {}
- sub_questions: 仅 composite（带子问综合大题）为 [{"sub_no":"(1)","stem":"...","answer":"..."}]；其余为 []
- answer: 原文标准答案（多选如 "ACD"，判断统一 "对" 或 "错"，无答案必须为 ""，严禁编造）
- explanation: 原文解析文本（无解析则为 ""）
忽略页眉、页脚、页码、标题、考生须知与分值说明；答案与解析不要混入题干。只输出 JSON，不要输出任何额外文字或 Markdown 代码围栏。"""


# ---------------------------------------------------------------------------
# SYSTEM 提示词加载
# ---------------------------------------------------------------------------
def load_system_prompt(modelfile_path: Path | None = None) -> tuple[str, str]:
    """从 Modelfile 读取 SYSTEM 提示词；失败时回退到内置文本。

    返回 (prompt, source)，source 为 "modelfile" 或 "fallback"。
    """
    path = modelfile_path if modelfile_path is not None else DEFAULT_MODEFILE
    try:
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
    except OSError:
        return FALLBACK_SYSTEM_PROMPT, "fallback"

    m = re.search(r'^SYSTEM\s+"""(.*?)"""', text, flags=re.S | re.M)
    if not m:
        return FALLBACK_SYSTEM_PROMPT, "fallback"

    prompt = m.group(1).replace("\r\n", "\n").replace("\r", "\n")
    # 兼容多行写法：去掉紧随开引号与闭合引号前的单个换行
    if prompt.startswith("\n"):
        prompt = prompt[1:]
    if prompt.endswith("\n"):
        prompt = prompt[:-1]
    if not prompt.strip():
        return FALLBACK_SYSTEM_PROMPT, "fallback"
    return prompt, "modelfile"


# ---------------------------------------------------------------------------
# 四级容错 JSON 解析（L1 -> L4）
# ---------------------------------------------------------------------------
_FENCE_HEAD = re.compile(r"^```[a-zA-Z0-9_-]*\s*")
_FENCE_TAIL = re.compile(r"\s*```$")
# 未转义且不构成合法 JSON 转义的反斜杠：\" \\ \/ \b \f \n \r \t \u
_BAD_BACKSLASH = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')


def _load_list(s: str):
    """宽松加载并确保结果为 JSON 数组。"""
    obj = json.loads(s, strict=False)
    return obj if isinstance(obj, list) else None


def _top_level_object_ends(s: str):
    """字符串感知地返回数组中每个完整顶层对象结束后的下标。"""
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if ch == "}" and depth == 1:
                yield i + 1


def parse_json_array_l4(raw: str) -> tuple[list, str]:
    """四级容错解析，返回 (items, level)。

    level 取值：L1_strict / L2_fence / L3_latex / L4_truncated。
    全部失败时抛出 ValueError。
    """
    txt = (raw or "").strip()

    # L1: 严格解析 —— 原始输出本身即为合法 JSON 数组（含合法空数组 []）
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return obj, "L1_strict"
    except Exception:
        pass

    # L2: 剥离 Markdown 代码围栏与前后噪声，截取最外层 [...]
    t = _FENCE_TAIL.sub("", _FENCE_HEAD.sub("", txt)).strip()
    m = re.search(r"\[[\s\S]*\]", t)
    cand = m.group(0) if m else t
    # 若首尾存在额外噪声（例如 "Here is the JSON:"），上方正则已截取首个 [ 到最后一个 ] 之间的内容
    try:
        obj = _load_list(cand)
        if obj is not None:
            return obj, "L2_fence"
    except Exception:
        pass

    # L3: 将非法 LaTeX 反斜杠转义（如 \alpha、\sum、\leq）加倍后重试
    repaired = _BAD_BACKSLASH.sub(lambda _m: "\\\\", cand)
    try:
        obj = _load_list(repaired)
        if obj is not None:
            return obj, "L3_latex"
    except Exception:
        pass

    # L4: 截断抢救 —— 从首个 '[' 起保留到文本末尾（避免 L2 正则被内部 '[]' 过早截断）
    l4_start = t.find("[")
    l4_src = t[l4_start:] if l4_start != -1 else t
    l4_repaired = _BAD_BACKSLASH.sub(lambda _m: "\\\\", l4_src)
    for end in reversed(list(_top_level_object_ends(l4_repaired))):
        try:
            obj = _load_list(l4_repaired[:end] + "]")
            if obj:
                return obj, "L4_truncated"
        except Exception:
            continue

    raise ValueError("Unparseable JSON output at all four levels (L1-L4)")


# ---------------------------------------------------------------------------
# 基础 Schema 校验
# ---------------------------------------------------------------------------
def validate_items(items) -> list[str]:
    """对解析出的 JSON 数组做基础 Schema 校验，返回错误信息列表。"""
    errors: list[str] = []
    if not isinstance(items, list):
        return ["root: expected JSON array"]

    for i, item in enumerate(items):
        prefix = f"[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix}: expected object, got {type(item).__name__}")
            continue

        for key in REQUIRED_KEYS:
            if key not in item:
                errors.append(f"{prefix}: missing required key '{key}'")
        for key in item:
            if key not in REQUIRED_KEYS:
                errors.append(f"{prefix}: unexpected key '{key}'")

        if "no" in item and (not isinstance(item["no"], int) or isinstance(item["no"], bool)):
            errors.append(f"{prefix}.no: expected integer")
        if "type" in item:
            if not isinstance(item["type"], str):
                errors.append(f"{prefix}.type: expected string")
            elif item["type"] not in ALLOWED_TYPES:
                errors.append(f"{prefix}.type: invalid enum value {item['type']!r}")
        if "stem" in item and not isinstance(item["stem"], str):
            errors.append(f"{prefix}.stem: expected string")
        if "options" in item:
            if not isinstance(item["options"], dict):
                errors.append(f"{prefix}.options: expected object")
            else:
                for k, v in item["options"].items():
                    if not isinstance(v, str):
                        errors.append(f"{prefix}.options[{k!r}]: expected string")
        if "sub_questions" in item:
            subs = item["sub_questions"]
            if not isinstance(subs, list):
                errors.append(f"{prefix}.sub_questions: expected array")
            else:
                for j, sub in enumerate(subs):
                    sp = f"{prefix}.sub_questions[{j}]"
                    if not isinstance(sub, dict):
                        errors.append(f"{sp}: expected object")
                        continue
                    for key in SUB_REQUIRED_KEYS:
                        if key not in sub:
                            errors.append(f"{sp}: missing required key '{key}'")
                    for key in sub:
                        if key not in SUB_REQUIRED_KEYS:
                            errors.append(f"{sp}: unexpected key '{key}'")
                    for key in SUB_REQUIRED_KEYS:
                        if key in sub and not isinstance(sub[key], str):
                            errors.append(f"{sp}.{key}: expected string")
        if "answer" in item and not isinstance(item["answer"], str):
            errors.append(f"{prefix}.answer: expected string")
        if "explanation" in item and not isinstance(item["explanation"], str):
            errors.append(f"{prefix}.explanation: expected string")

    return errors


# ---------------------------------------------------------------------------
# HTTP 调用（OpenAI 兼容 /chat/completions）
# ---------------------------------------------------------------------------
def chat_completion(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_text: str,
    temperature: float,
    max_tokens: int,
    disable_thinking: bool,
    timeout: float = 300.0,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if disable_thinking:
        # llama.cpp / vLLM / Qwen 模板通用开关：关闭  thinking 块
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip().lower() != "none":
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:  # urllib.error.HTTPError / URLError 等
        detail = ""
        code = getattr(exc, "code", None)
        if code is not None and hasattr(exc, "read"):
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
            except Exception:
                detail = ""
        msg = f"HTTP request failed ({code})" if code is not None else "HTTP request failed"
        raise RuntimeError(f"{msg}: {exc}" + (f" | body: {detail}" if detail else "")) from exc

    try:
        data = json.loads(raw)
        message = data["choices"][0]["message"]
    except Exception as exc:
        raise RuntimeError(f"Unexpected server response: {raw[:500]}") from exc

    content = message.get("content")
    if not content:
        # 少数实现可能把内容放在 reasoning_content / text
        content = message.get("reasoning_content") or message.get("text") or ""
    return content if isinstance(content, str) else str(content)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="KE-Parser v3 OpenAI 兼容端点推理脚本（仅依赖 Python 标准库）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI 兼容服务地址（含 /v1）")
    p.add_argument("--model", default=DEFAULT_MODEL, help="请求使用的模型名")
    p.add_argument("--api-key", default=DEFAULT_API_KEY, help="可选 API Key；默认 none（不发送 Authorization）")
    p.add_argument("--input", default="-", help="输入文本文件路径，或 - 表示从 stdin 读取")
    p.add_argument("--temperature", type=float, default=0.0, help="采样温度，建议 0.0")
    p.add_argument("--max-tokens", type=int, default=4096, help="最大输出 token 数")
    p.add_argument(
        "--disable-thinking",
        dest="disable_thinking",
        action="store_true",
        default=True,
        help="关闭 thinking（默认开启，传 chat_template_kwargs.enable_thinking=false）",
    )
    p.add_argument(
        "--enable-thinking",
        dest="disable_thinking",
        action="store_false",
        help="显式开启 thinking（一般不建议）",
    )
    p.add_argument("--pretty", action="store_true", help="以缩进格式输出 JSON")
    p.add_argument(
        "--strict",
        action="store_true",
        help="严格模式：存在 schema 错误或命中 L4_truncated 时以退出码 2 结束",
    )
    p.add_argument(
        "--modelfile",
        default=str(DEFAULT_MODEFILE),
        help="用于读取 SYSTEM 提示词的 Modelfile 路径",
    )
    p.add_argument("--timeout", type=float, default=300.0, help="HTTP 请求超时秒数")
    return p.parse_args(argv)


def read_input(input_arg: str) -> str:
    if input_arg == "-":
        raw = sys.stdin.buffer.read()
    else:
        raw = Path(input_arg).read_bytes()
    return raw.decode("utf-8-sig", errors="replace").strip()


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args(argv)

    try:
        user_text = read_input(args.input)
    except OSError as exc:
        print(f"[error] 无法读取输入: {exc}", file=sys.stderr)
        return 1

    if not user_text:
        print("[error] 输入文本为空", file=sys.stderr)
        return 1

    system_prompt, prompt_source = load_system_prompt(Path(args.modelfile))

    try:
        raw_output = chat_completion(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            system_prompt=system_prompt,
            user_text=user_text,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            disable_thinking=args.disable_thinking,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"[error] 请求失败: {exc}", file=sys.stderr)
        return 1

    # 四级容错解析：合法 [] 与解析失败严格区分
    try:
        items, level = parse_json_array_l4(raw_output)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        print("[stats] level=FAILED question_count=-1 schema_errors=-1", file=sys.stderr)
        print(f"[raw] {raw_output[:1000]}", file=sys.stderr)
        return 1

    schema_errors = validate_items(items)
    question_count = len(items)

    # 结果输出到 stdout（管道友好）
    if args.pretty:
        out = json.dumps(items, ensure_ascii=False, indent=2)
    else:
        out = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    print(out)

    # 统计信息输出到 stderr
    print(
        f"[stats] level={level} question_count={question_count} "
        f"schema_errors={len(schema_errors)} prompt_source={prompt_source}",
        file=sys.stderr,
    )
    for err in schema_errors[:20]:
        print(f"[schema] {err}", file=sys.stderr)
    if len(schema_errors) > 20:
        print(f"[schema] ... 其余 {len(schema_errors) - 20} 条已省略", file=sys.stderr)

    if args.strict:
        if level == "L4_truncated":
            print("[strict] 命中 L4_truncated：输出被截断，建议重试或增大 --max-tokens", file=sys.stderr)
            return 2
        if schema_errors:
            print("[strict] 存在 schema 校验错误", file=sys.stderr)
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
