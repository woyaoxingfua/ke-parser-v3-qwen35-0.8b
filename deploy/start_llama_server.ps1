<#
.SYNOPSIS
    KE-Parser v3 一键启动 llama.cpp (llama serve) OpenAI 兼容服务（Windows / PowerShell）。

.DESCRIPTION
    适配新版 llama.cpp 统一入口 `llama serve`（同时兼容旧版 `llama-server`）。
    支持两种模式：
      1. 单模型模式（默认）：-ModelPath 指向单个 GGUF（推荐 Q8_0）
      2. router 模式：-ModelsDir 指向包含多个 GGUF 的目录，llama serve 自动加载路由

    默认参数：Q8_0 / -ngl 99 / -c 8192 / --reasoning-budget 0 / --port 8080 / --host 127.0.0.1
    启动后会自动轮询 http://127.0.0.1:8080/health 并打印 OpenAI 兼容端点提示。

.EXAMPLE
    .\deploy\start_llama_server.ps1
    .\deploy\start_llama_server.ps1 -ModelPath D:\models\ke-parser-v3-qwen35-0.8b-Q4_K_M.gguf -Port 8081
    .\deploy\start_llama_server.ps1 -ModelsDir D:\models -Ngl 0 -Ctx 4096
#>
[CmdletBinding()]
param(
    # 单个 GGUF 模型路径（默认自动在仓库根目录 / deploy 目录查找 Q8_0）
    [string]$ModelPath = "",
    # router 模式：包含多个 GGUF 的目录（与 -ModelPath 二选一，优先使用本参数）
    [string]$ModelsDir = "",
    # llama / llama-server 可执行文件路径（默认从 PATH 中查找）
    [string]$LlamaBin = "",
    # 监听端口
    [int]$Port = 8080,
    # 监听地址（避免使用 PowerShell 保留变量名 $Host）
    [string]$BindHost = "127.0.0.1",
    # GPU 卸载层数，99 表示尽量全部卸载到 GPU；纯 CPU 请设为 0
    [int]$Ngl = 99,
    # 上下文长度
    [int]$Ctx = 8192,
    # 推理预算：0 表示关闭 thinking（与训练 / 评测口径对齐）
    [int]$ReasoningBudget = 0,
    # 线程数（0 表示使用 llama.cpp 默认值）
    [int]$Threads = 0,
    # 是否跳过启动后的健康检查等待
    [switch]$NoHealthWait,
    # 健康检查最长等待秒数
    [int]$HealthTimeoutSec = 60,
    # 额外透传给 llama serve 的参数
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

# 尝试以 UTF-8 输出中文提示
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

function Write-Info([string]$msg) { Write-Host "[INFO] $msg" -ForegroundColor Cyan }
function Write-Warn([string]$msg) { Write-Host "[WARN] $msg" -ForegroundColor Yellow }
function Write-Err([string]$msg)  { Write-Host "[ERROR] $msg" -ForegroundColor Red }

# ---------------------------------------------------------------------------
# 1. 路径解析
# ---------------------------------------------------------------------------
$ScriptDir = $PSScriptRoot
$RepoRoot = Split-Path -Parent $ScriptDir

if ($ModelsDir) {
    # router 模式
    if (-not (Test-Path -LiteralPath $ModelsDir -PathType Container)) {
        Write-Err "模型目录不存在：$ModelsDir"
        exit 1
    }
    $ModelsDir = (Resolve-Path -LiteralPath $ModelsDir).Path
} else {
    if (-not $ModelPath) {
        $candidates = @(
            (Join-Path $RepoRoot "ke-parser-v3-qwen35-0.8b-Q8_0.gguf"),
            (Join-Path $ScriptDir "ke-parser-v3-qwen35-0.8b-Q8_0.gguf"),
            (Join-Path $RepoRoot "models\ke-parser-v3-qwen35-0.8b-Q8_0.gguf")
        )
        foreach ($c in $candidates) {
            if (Test-Path -LiteralPath $c -PathType Leaf) {
                $ModelPath = $c
                break
            }
        }
        if (-not $ModelPath) {
            Write-Err "未找到默认 GGUF 模型 ke-parser-v3-qwen35-0.8b-Q8_0.gguf。"
            Write-Err "请先下载模型权重到仓库根目录，或使用 -ModelPath <path> / -ModelsDir <dir> 指定。"
            Write-Err "下载地址：https://huggingface.co/zhegebuxing/ke-parser-v3-qwen35-0.8b"
            exit 1
        }
    }
    if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
        Write-Err "模型文件不存在：$ModelPath"
        exit 1
    }
    $ModelPath = (Resolve-Path -LiteralPath $ModelPath).Path
}

# ---------------------------------------------------------------------------
# 2. 定位 llama.cpp 可执行文件
# ---------------------------------------------------------------------------
function Resolve-LlamaBinary([string]$explicitPath) {
    if ($explicitPath) {
        if (Test-Path -LiteralPath $explicitPath -PathType Leaf) {
            return (Resolve-Path -LiteralPath $explicitPath).Path
        }
        $cmd = Get-Command $explicitPath -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        throw "找不到指定的 llama 可执行文件：$explicitPath"
    }
    foreach ($name in @("llama", "llama-server")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
    }
    throw "未在 PATH 中找到 llama 或 llama-server。请安装新版 llama.cpp 并加入 PATH，或使用 -LlamaBin <path> 指定。"
}

try {
    $LlamaExe = Resolve-LlamaBinary $LlamaBin
} catch {
    Write-Err $_.Exception.Message
    exit 1
}

$ExeName = [System.IO.Path]::GetFileNameWithoutExtension($LlamaExe).ToLowerInvariant()
$IsUnified = ($ExeName -eq "llama")   # 新版统一入口 llama serve；旧版 llama-server 无需 serve 子命令

# ---------------------------------------------------------------------------
# 3. 组装启动参数
# ---------------------------------------------------------------------------
$ArgList = New-Object System.Collections.Generic.List[string]
if ($IsUnified) { $ArgList.Add("serve") }

if ($ModelsDir) {
    $ArgList.AddRange([string[]]@("--models-dir", $ModelsDir))
} else {
    $ArgList.AddRange([string[]]@("-m", $ModelPath))
}

$ArgList.AddRange([string[]]@("--host", $BindHost))
$ArgList.AddRange([string[]]@("--port", "$Port"))
$ArgList.AddRange([string[]]@("-ngl", "$Ngl"))
$ArgList.AddRange([string[]]@("-c", "$Ctx"))
$ArgList.AddRange([string[]]@("--reasoning-budget", "$ReasoningBudget"))
if ($Threads -gt 0) {
    $ArgList.AddRange([string[]]@("-t", "$Threads"))
}
if ($ExtraArgs) {
    foreach ($a in $ExtraArgs) { if ($a -ne $null -and "$a" -ne "") { $ArgList.Add("$a") } }
}

# ---------------------------------------------------------------------------
# 4. 启动服务
# ---------------------------------------------------------------------------
$HealthUrl = "http://${BindHost}:${Port}/health"
$BaseUrl = "http://${BindHost}:${Port}/v1"

Write-Info "llama 可执行文件 : $LlamaExe"
if ($ModelsDir) {
    Write-Info "启动模式         : router (--models-dir)"
    Write-Info "模型目录         : $ModelsDir"
} else {
    Write-Info "启动模式         : 单模型 (-m)"
    Write-Info "模型文件         : $ModelPath"
}
Write-Info "监听地址         : http://${BindHost}:${Port}"
Write-Info "GPU 层数 (-ngl)  : $Ngl"
Write-Info "上下文 (-c)      : $Ctx"
Write-Info "推理预算         : $ReasoningBudget（0 = 关闭 thinking）"
Write-Info "OpenAI 兼容端点  : $BaseUrl"
Write-Info "启动命令         : `"$LlamaExe`" $($ArgList -join ' ')"
Write-Host ""

# 对含空白字符的参数加引号，避免模型路径包含空格时被拆分
$QuotedArgs = $ArgList | ForEach-Object {
    if ($_ -match '\s') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
}

try {
    $Proc = Start-Process -FilePath $LlamaExe -ArgumentList ($QuotedArgs -join ' ') -PassThru -NoNewWindow
} catch {
    Write-Err "启动 llama serve 失败：$($_.Exception.Message)"
    exit 1
}

# 若进程秒退，提示常见原因
Start-Sleep -Milliseconds 500
if ($Proc.HasExited) {
    Write-Err "llama serve 启动后立即退出（退出码 $($Proc.ExitCode)）。请检查模型路径、端口占用与 llama.cpp 版本。"
    exit 1
}

# ---------------------------------------------------------------------------
# 5. 健康检查
# ---------------------------------------------------------------------------
if (-not $NoHealthWait) {
    $deadline = (Get-Date).AddSeconds($HealthTimeoutSec)
    $healthy = $false
    Write-Info "等待服务就绪：GET $HealthUrl（最长 ${HealthTimeoutSec}s）..."
    while ((Get-Date) -lt $deadline) {
        if ($Proc.HasExited) {
            Write-Err "llama serve 在健康检查期间退出（退出码 $($Proc.ExitCode)）。"
            exit 1
        }
        try {
            $resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
            if ($resp.StatusCode -eq 200) {
                $healthy = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if ($healthy) {
        Write-Info "服务已就绪 ✓"
        Write-Info "模型列表：GET $BaseUrl/models"
        Write-Info "推理示例：python examples/infer_openai_compatible.py --input examples/sample_exam.txt --pretty"
    } else {
        Write-Warn "健康检查在 ${HealthTimeoutSec}s 内未通过，服务可能仍在加载模型。"
        Write-Warn "可手动检查：curl.exe $HealthUrl  或  curl.exe $BaseUrl/models"
    }
} else {
    Write-Info "已跳过健康检查（-NoHealthWait）。可手动检查：curl.exe $HealthUrl"
}

Write-Host ""
Write-Info "按 Ctrl+C 停止服务（进程 PID: $($Proc.Id)）。"

# 前台等待服务进程退出
try {
    Wait-Process -Id $Proc.Id
} catch {
    # 进程已结束
}
