#!/usr/bin/env bash
# ============================================================================
# KE-Parser v3 一键启动 llama.cpp (llama serve) OpenAI 兼容服务（Linux / macOS）
#
# 适配新版 llama.cpp 统一入口 `llama serve`，同时兼容旧版 `llama-server`。
# 支持两种模式：
#   1. 单模型模式（默认）：--model 指向单个 GGUF（推荐 Q8_0）
#   2. router 模式：--models-dir 指向包含多个 GGUF 的目录
#
# 默认参数：Q8_0 / -ngl 99 / -c 8192 / --reasoning-budget 0 / --port 8080 / --host 127.0.0.1
# 启动后自动轮询 /health 并打印 OpenAI 兼容端点提示。
#
# 用法：
#   ./deploy/start_llama_server.sh
#   ./deploy/start_llama_server.sh --model /path/to/model-Q8_0.gguf --port 8081
#   ./deploy/start_llama_server.sh --models-dir /path/to/models --ngl 0 --ctx 4096
#   ./deploy/start_llama_server.sh --help
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------------- 默认值 ----------------
MODEL_PATH=""
MODELS_DIR=""
LLAMA_BIN="${LLAMA_BIN:-}"
PORT=8080
BIND_HOST="127.0.0.1"
NGL=99
CTX=8192
REASONING_BUDGET=0
THREADS=0
HEALTH_TIMEOUT_SEC=60
NO_HEALTH_WAIT=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
KE-Parser v3 llama.cpp 启动脚本

参数：
  --model PATH             单个 GGUF 模型路径（默认自动查找仓库根目录 / deploy 下的
                           ke-parser-v3-qwen35-0.8b-Q8_0.gguf）
  --models-dir DIR         router 模式：包含多个 GGUF 的目录（与 --model 二选一，优先）
  --llama-bin PATH         llama / llama-server 可执行文件路径（默认从 PATH 查找，也可用 LLAMA_BIN 环境变量）
  --port PORT              监听端口（默认 8080）
  --host ADDR              监听地址（默认 127.0.0.1）
  --ngl N                  GPU 卸载层数（默认 99；纯 CPU 设为 0）
  --ctx N                  上下文长度（默认 8192）
  --reasoning-budget N     推理预算（默认 0，表示关闭 thinking）
  --threads N              线程数（默认 0，由 llama.cpp 自动决定）
  --no-health-wait         跳过启动后的 /health 健康检查等待
  --health-timeout SEC     健康检查最长等待秒数（默认 60）
  -h, --help               显示本帮助

示例：
  ./deploy/start_llama_server.sh
  ./deploy/start_llama_server.sh --model ./ke-parser-v3-qwen35-0.8b-Q8_0.gguf --port 8081
  ./deploy/start_llama_server.sh --models-dir ./models --ngl 0 --ctx 4096
EOF
}

# ---------------- 参数解析 ----------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)            MODEL_PATH="${2:?缺少 --model 的参数}"; shift 2 ;;
        --models-dir)       MODELS_DIR="${2:?缺少 --models-dir 的参数}"; shift 2 ;;
        --llama-bin)        LLAMA_BIN="${2:?缺少 --llama-bin 的参数}"; shift 2 ;;
        --port)             PORT="${2:?缺少 --port 的参数}"; shift 2 ;;
        --host)             BIND_HOST="${2:?缺少 --host 的参数}"; shift 2 ;;
        --ngl)              NGL="${2:?缺少 --ngl 的参数}"; shift 2 ;;
        --ctx)              CTX="${2:?缺少 --ctx 的参数}"; shift 2 ;;
        --reasoning-budget) REASONING_BUDGET="${2:?缺少 --reasoning-budget 的参数}"; shift 2 ;;
        --threads)          THREADS="${2:?缺少 --threads 的参数}"; shift 2 ;;
        --health-timeout)   HEALTH_TIMEOUT_SEC="${2:?缺少 --health-timeout 的参数}"; shift 2 ;;
        --no-health-wait)   NO_HEALTH_WAIT=1; shift ;;
        -h|--help)          usage; exit 0 ;;
        --)                 shift; EXTRA_ARGS+=("$@"); break ;;
        *)
            echo "[ERROR] 未知参数：$1（使用 --help 查看用法）" >&2
            exit 1
            ;;
    esac
done

log_info() { echo "[INFO] $*"; }
log_warn() { echo "[WARN] $*" >&2; }
log_err()  { echo "[ERROR] $*" >&2; }

# ---------------- 路径检查 ----------------
if [[ -n "${MODELS_DIR}" ]]; then
    if [[ ! -d "${MODELS_DIR}" ]]; then
        log_err "模型目录不存在：${MODELS_DIR}"
        exit 1
    fi
    MODELS_DIR="$(cd "${MODELS_DIR}" && pwd)"
else
    if [[ -z "${MODEL_PATH}" ]]; then
        for cand in \
            "${REPO_ROOT}/ke-parser-v3-qwen35-0.8b-Q8_0.gguf" \
            "${SCRIPT_DIR}/ke-parser-v3-qwen35-0.8b-Q8_0.gguf" \
            "${REPO_ROOT}/models/ke-parser-v3-qwen35-0.8b-Q8_0.gguf"; do
            if [[ -f "${cand}" ]]; then
                MODEL_PATH="${cand}"
                break
            fi
        done
        if [[ -z "${MODEL_PATH}" ]]; then
            log_err "未找到默认 GGUF 模型 ke-parser-v3-qwen35-0.8b-Q8_0.gguf。"
            log_err "请先下载模型权重到仓库根目录，或使用 --model <path> / --models-dir <dir> 指定。"
            log_err "下载地址：https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b"
            exit 1
        fi
    fi
    if [[ ! -f "${MODEL_PATH}" ]]; then
        log_err "模型文件不存在：${MODEL_PATH}"
        exit 1
    fi
fi

# ---------------- 定位 llama.cpp 可执行文件 ----------------
if [[ -z "${LLAMA_BIN}" ]]; then
    if command -v llama >/dev/null 2>&1; then
        LLAMA_BIN="$(command -v llama)"
    elif command -v llama-server >/dev/null 2>&1; then
        LLAMA_BIN="$(command -v llama-server)"
    else
        log_err "未在 PATH 中找到 llama 或 llama-server。请安装新版 llama.cpp，或使用 --llama-bin <path> / LLAMA_BIN 指定。"
        exit 1
    fi
else
    if [[ "${LLAMA_BIN}" == */* ]]; then
        if [[ ! -x "${LLAMA_BIN}" ]]; then
            log_err "指定的 llama 可执行文件不存在或不可执行：${LLAMA_BIN}"
            exit 1
        fi
    else
        resolved="$(command -v "${LLAMA_BIN}" 2>/dev/null || true)"
        if [[ -z "${resolved}" ]]; then
            log_err "未找到可执行文件：${LLAMA_BIN}"
            exit 1
        fi
        LLAMA_BIN="${resolved}"
    fi
fi

EXE_NAME="$(basename "${LLAMA_BIN}" | tr '[:upper:]' '[:lower:]')"
ARGS=()
if [[ "${EXE_NAME}" == "llama" ]]; then
    # 新版统一入口需要 serve 子命令
    ARGS+=("serve")
fi

# ---------------- 组装启动参数 ----------------
if [[ -n "${MODELS_DIR}" ]]; then
    ARGS+=(--models-dir "${MODELS_DIR}")
else
    ARGS+=(-m "${MODEL_PATH}")
fi

ARGS+=(--host "${BIND_HOST}" --port "${PORT}" -ngl "${NGL}" -c "${CTX}")
ARGS+=(--reasoning-budget "${REASONING_BUDGET}")
if [[ "${THREADS}" -gt 0 ]]; then
    ARGS+=(-t "${THREADS}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    # 兼容 bash 3.2（macOS 自带）在 set -u 下展开空数组的问题
    ARGS+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
fi

HEALTH_URL="http://${BIND_HOST}:${PORT}/health"
BASE_URL="http://${BIND_HOST}:${PORT}/v1"

log_info "llama 可执行文件 : ${LLAMA_BIN}"
if [[ -n "${MODELS_DIR}" ]]; then
    log_info "启动模式         : router (--models-dir)"
    log_info "模型目录         : ${MODELS_DIR}"
else
    log_info "启动模式         : 单模型 (-m)"
    log_info "模型文件         : ${MODEL_PATH}"
fi
log_info "监听地址         : http://${BIND_HOST}:${PORT}"
log_info "GPU 层数 (-ngl)  : ${NGL}"
log_info "上下文 (-c)      : ${CTX}"
log_info "推理预算         : ${REASONING_BUDGET}（0 = 关闭 thinking）"
log_info "OpenAI 兼容端点  : ${BASE_URL}"
log_info "启动命令         : ${LLAMA_BIN} ${ARGS[*]}"
echo

# ---------------- 启动服务 ----------------
"${LLAMA_BIN}" "${ARGS[@]}" &
SERVER_PID=$!

cleanup() {
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
        log_info "正在停止 llama serve (PID ${SERVER_PID})..."
        kill -INT "${SERVER_PID}" 2>/dev/null || true
        # 最多等待 10 秒优雅退出
        for _ in $(seq 1 20); do
            if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
                break
            fi
            sleep 0.5
        done
        if kill -0 "${SERVER_PID}" 2>/dev/null; then
            kill -TERM "${SERVER_PID}" 2>/dev/null || true
        fi
    fi
}
trap cleanup INT TERM

# 若进程秒退，提示常见原因
sleep 0.5
if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    wait "${SERVER_PID}" || exit_code=$?
    log_err "llama serve 启动后立即退出（退出码 ${exit_code:-未知}）。请检查模型路径、端口占用与 llama.cpp 版本。"
    exit 1
fi

# ---------------- 健康检查 ----------------
http_health_ok() {
    if command -v curl >/dev/null 2>&1; then
        status="$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "${HEALTH_URL}" 2>/dev/null || true)"
        [[ "${status}" == "200" ]]
    elif command -v python3 >/dev/null 2>&1; then
        python3 - "${HEALTH_URL}" >/dev/null 2>&1 <<'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
    else
        return 1
    fi
}

if [[ "${NO_HEALTH_WAIT}" -eq 0 ]]; then
    log_info "等待服务就绪：GET ${HEALTH_URL}（最长 ${HEALTH_TIMEOUT_SEC}s）..."
    deadline=$(( $(date +%s) + HEALTH_TIMEOUT_SEC ))
    healthy=0
    while [[ "$(date +%s)" -lt "${deadline}" ]]; do
        if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
            wait "${SERVER_PID}" || exit_code=$?
            log_err "llama serve 在健康检查期间退出（退出码 ${exit_code:-未知}）。"
            exit 1
        fi
        if http_health_ok; then
            healthy=1
            break
        fi
        sleep 0.5
    done
    if [[ "${healthy}" -eq 1 ]]; then
        log_info "服务已就绪 ✓"
        log_info "模型列表：GET ${BASE_URL}/models"
        log_info "推理示例：python examples/infer_openai_compatible.py --input examples/sample_exam.txt --pretty"
    else
        log_warn "健康检查在 ${HEALTH_TIMEOUT_SEC}s 内未通过，服务可能仍在加载模型。"
        log_warn "可手动检查：curl ${HEALTH_URL}  或  curl ${BASE_URL}/models"
    fi
else
    log_info "已跳过健康检查（--no-health-wait）。可手动检查：curl ${HEALTH_URL}"
fi

echo
log_info "按 Ctrl+C 停止服务（进程 PID: ${SERVER_PID}）。"

# 前台等待服务进程退出
wait "${SERVER_PID}"
