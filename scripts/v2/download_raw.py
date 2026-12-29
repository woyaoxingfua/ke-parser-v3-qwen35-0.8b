"""下载 v2 所需的公开原始数据集到 v2/raw/。"""
import json
import os
import pathlib
import urllib.request

# 实验根目录可通过环境变量 KE_LAB_ROOT 覆盖；默认取仓库根目录
LAB_ROOT = pathlib.Path(os.environ.get("KE_LAB_ROOT") or pathlib.Path(__file__).resolve().parents[2])
RAW = LAB_ROOT / "v2" / "raw"


def dl(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        print(f"SKIP {dest.relative_to(RAW)} ({dest.stat().st_size / 1024:.1f} KB)", flush=True)
        return
    print(f"DL   {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    print(f"  -> {dest.relative_to(RAW)} ({dest.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)


def check_repo_sizes(repo: str) -> None:
    info = json.loads(
        urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}?blobs=true", timeout=20).read()
    )
    print(f"=== {repo} ===", flush=True)
    for s in info.get("siblings", []):
        name = s["rfilename"]
        if name.endswith((".parquet", ".jsonl", ".json", ".zip")):
            sz = (s.get("size") or 0) / 1024 / 1024
            print(f"  {name}: {sz:.2f} MB", flush=True)


if __name__ == "__main__":
    dl(
        "https://huggingface.co/datasets/CS-Bench/CS-Bench/resolve/main/CS-Bench/Chinese/test.jsonl",
        RAW / "cs_bench" / "test.jsonl",
    )
    dl(
        "https://huggingface.co/datasets/CS-Bench/CS-Bench/resolve/main/CS-Bench/Chinese/valid.jsonl",
        RAW / "cs_bench" / "valid.jsonl",
    )
    dl(
        "https://huggingface.co/datasets/haonan-li/cmmlu/resolve/main/cmmlu_v1_0_1.zip",
        RAW / "cmmlu" / "cmmlu_v1_0_1.zip",
    )
    try:
        dl(
            "https://huggingface.co/datasets/krisfu/awesome-llm-datasets-only-Chinese/resolve/main/sft-phase-processed/%E4%BB%A3%E7%A0%81/leetcode-11k.jsonl",
            RAW / "coding" / "leetcode-11k.jsonl",
        )
    except Exception as e:
        print(f"WARN leetcode-11k: {e}", flush=True)

    check_repo_sizes("ccace/chinese-exam-question-regions")
    check_repo_sizes("jiangxuhao/ExamOCRBench")

    # 下载 ccace 的 validation 分片和 ExamOCRBench 的 task1/task2 作为真实版面与视觉对比集（体积适中）
    for fn, dest in [
        (
            "https://huggingface.co/datasets/ccace/chinese-exam-question-regions/resolve/main/validation-00000-of-00001.parquet",
            RAW / "ccace" / "validation-00000-of-00001.parquet",
        ),
        (
            "https://huggingface.co/datasets/ccace/chinese-exam-question-regions/resolve/main/test-00000-of-00001.parquet",
            RAW / "ccace" / "test-00000-of-00001.parquet",
        ),
        (
            "https://huggingface.co/datasets/jiangxuhao/ExamOCRBench/resolve/main/metadata/task1_manifest.jsonl",
            RAW / "examocr" / "task1_manifest.jsonl",
        ),
        (
            "https://huggingface.co/datasets/jiangxuhao/ExamOCRBench/resolve/main/metadata/task2_manifest.jsonl",
            RAW / "examocr" / "task2_manifest.jsonl",
        ),
        (
            "https://huggingface.co/datasets/jiangxuhao/ExamOCRBench/resolve/main/README.zh-CN.md",
            RAW / "examocr" / "README.zh-CN.md",
        ),
    ]:
        try:
            dl(fn, dest)
        except Exception as e:
            print(f"WARN {fn}: {e}", flush=True)
