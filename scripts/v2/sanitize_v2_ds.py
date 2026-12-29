"""原地清洗 v2/ds/*.jsonl 中的裸制表符 \\t 与非法控制字符（根除 v1 报告中的 JSON 解析失败主因）。

规则:
  - 代码块（```...```）内的 \\t 规范为 4 个空格，保持缩进语义；
  - 普通文本内的 \\t 规范为 1 个空格；
  - 删除除 \\n 外的非法控制字符 [\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]（\\r\\n / \\r 统一为 \\n）。
"""
from __future__ import annotations

import json
import os
import pathlib
import re
from typing import Any

# 实验根目录可通过环境变量 KE_LAB_ROOT 覆盖；默认取仓库根目录
LAB_ROOT = pathlib.Path(os.environ.get("KE_LAB_ROOT") or pathlib.Path(__file__).resolve().parents[2])
DS_DIR = LAB_ROOT / "v2" / "ds"
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_text(s: str) -> str:
    if not s:
        return s
    t = s.replace("\r\n", "\n").replace("\r", "\n")
    t = CTRL_RE.sub("", t)
    if "\t" not in t:
        return t
    if "```" not in t:
        return t.replace("\t", " ")
    # 代码块内 \t -> 4 空格，代码块外 \t -> 1 空格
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


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    return obj


def sanitize_file(path: pathlib.Path) -> None:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    u_tab_fixed = 0
    g_tab_fixed = 0
    u_ctrl_fixed = 0
    g_ctrl_fixed = 0

    new_lines: list[str] = []
    for r in rows:
        msgs = r["messages"]
        u_old = msgs[1]["content"]
        u_tab_fixed += u_old.count("\t")
        u_ctrl_fixed += len(CTRL_RE.findall(u_old))
        msgs[1]["content"] = sanitize_text(u_old)

        g_raw = msgs[2]["content"]
        g_obj = json.loads(g_raw)
        g_str_dump = json.dumps(g_obj, ensure_ascii=False)
        g_tab_fixed += g_str_dump.count("\\t")
        # 统计原始控制字符
        def _count_ctrl(x: Any) -> tuple[int, int]:
            if isinstance(x, str):
                return x.count("\t"), len(CTRL_RE.findall(x))
            if isinstance(x, list):
                ts = cs = 0
                for it in x:
                    t, c = _count_ctrl(it)
                    ts += t; cs += c
                return ts, cs
            if isinstance(x, dict):
                ts = cs = 0
                for v in x.values():
                    t, c = _count_ctrl(v)
                    ts += t; cs += c
                return ts, cs
            return 0, 0
        gt, gc = _count_ctrl(g_obj)
        g_ctrl_fixed += gc
        g_clean = sanitize_obj(g_obj)
        msgs[2]["content"] = json.dumps(g_clean, ensure_ascii=False, separators=(",", ":"))
        new_lines.append(json.dumps(r, ensure_ascii=False))

    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(
        f"[SANITIZE] {path.name:20s}: docs={len(rows):4d}  "
        f"user_tab={u_tab_fixed:4d} user_ctrl={u_ctrl_fixed:3d}  "
        f"gold_tab_esc={g_tab_fixed:4d} gold_ctrl={g_ctrl_fixed:3d}"
    )


def main() -> None:
    for name in ("train", "val", "test_seen", "test_unseen", "test_real_ocr", "test_negative"):
        p = DS_DIR / f"{name}.jsonl"
        if p.exists():
            sanitize_file(p)


if __name__ == "__main__":
    main()
