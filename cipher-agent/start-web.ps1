param(
    [int]$Port = 8765,
    [string]$HostAddr = "127.0.0.1",
    [string]$Root = "",
    [switch]$Bg,
    [switch]$Status,
    [switch]$Stop,
    [switch]$InstallOnly,
    [switch]$Reinstall,
    [switch]$NoTorch,
    [switch]$CpuOnly,
    [switch]$Cuda,
    [string]$TorchIndexUrl = "",
    [string]$Mirror = "",
    [switch]$NoBrowser,
    [switch]$AllowNonLocal,
    [switch]$Help
)

$ErrorActionPreference = "Stop"

try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = Join-Path $ScriptDir "runs"
}
if ([string]::IsNullOrWhiteSpace($TorchIndexUrl) -and -not [string]::IsNullOrWhiteSpace($env:CIPHER_AGENT_TORCH_INDEX_URL)) {
    $TorchIndexUrl = $env:CIPHER_AGENT_TORCH_INDEX_URL
}
if ([string]::IsNullOrWhiteSpace($Mirror) -and -not [string]::IsNullOrWhiteSpace($env:CIPHER_AGENT_PYPI_MIRROR)) {
    $Mirror = $env:CIPHER_AGENT_PYPI_MIRROR
}

$StaticIndex = Join-Path (Join-Path (Join-Path (Join-Path (Join-Path $ScriptDir "src") "cipher_agent") "web") "static") "index.html"
$ToolsUvDir = Join-Path (Join-Path $ScriptDir ".tools") "uv"
$WinVenv = Join-Path $ScriptDir ".venv-win"
$WinPython = Join-Path (Join-Path $WinVenv "Scripts") "python.exe"
$ReadyStamp = Join-Path $WinVenv ".cipher-agent-ready"
$PidFile = Join-Path $ScriptDir ".web-server.pid"
$LogFile = Join-Path $ScriptDir ".web-server.log"
$ErrLogFile = Join-Path $ScriptDir ".web-server.err.log"
$Url = "http://${HostAddr}:${Port}"
$WithTorch = -not $NoTorch.IsPresent

function Show-Usage {
    @"
Cipher Agent Windows 免环境一键安装与启动脚本（自动下载 uv + Python 3.12 + 独立虚拟环境）

无需预先安装 Python、pip、Conda 或 Node.js，无需管理员权限。
可直接双击 start-web.bat，或在 PowerShell 中运行 .\start-web.ps1。

用法:
  .\start-web.ps1 [参数]
  .\start-web.bat [参数]

参数:
  -Port <int>              监听端口（默认: 8765）
  -HostAddr <string>       监听地址（默认: 127.0.0.1，仅回环）
  -Root <dir>              运行记录目录（默认: .\runs）
  -Bg                      后台启动并等待健康检查就绪
  -Status                  查看后台服务状态与健康检查
  -Stop                    停止通过 -Bg 启动的后台服务
  -InstallOnly             仅完成免环境安装与自检，不启动 Web 服务
  -Reinstall               删除并重建 .venv-win 虚拟环境
  -NoTorch                 跳过安装 PyTorch（轻量模式，仅浏览结果与 LLM 抽取）
  -CpuOnly                 强制安装 CPU 版 PyTorch（体积更小）
  -Cuda                    强制安装 CUDA 版 PyTorch（默认 cu128）
  -TorchIndexUrl <url>     自定义 PyTorch wheel 源（例如 https://download.pytorch.org/whl/cu126）
  -Mirror <name_or_url>    指定 PyPI 镜像加速（支持 tuna / aliyun / 自定义 URL）
  -NoBrowser               启动后不自动打开浏览器
  -AllowNonLocal           显式允许非回环监听地址（谨慎使用）
  -Help                    显示帮助信息

环境变量:
  CIPHER_AGENT_PYTHON          手动指定 Python 解释器路径（优先使用）
  CIPHER_AGENT_TORCH_INDEX_URL 指定 PyTorch wheel 源（等同 -TorchIndexUrl）
  CIPHER_AGENT_PYPI_MIRROR     指定 PyPI 镜像（等同 -Mirror）
  UV_PYTHON_INSTALL_MIRROR     可选：自定义 uv 下载独立 Python 的镜像源
"@
}

if ($Help.IsPresent) {
    Show-Usage
    exit 0
}

function Enable-Tls12 {
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    }
}

function Resolve-PyPiIndex {
    param([string]$MirrorValue)
    if ([string]::IsNullOrWhiteSpace($MirrorValue)) {
        return ""
    }
    $lower = $MirrorValue.Trim().ToLowerInvariant()
    if ($lower -eq "tuna" -or $lower -eq "tsinghua") {
        return "https://pypi.tuna.tsinghua.edu.cn/simple"
    }
    if ($lower -eq "aliyun") {
        return "https://mirrors.aliyun.com/pypi/simple"
    }
    return $MirrorValue.Trim()
}

function Test-PidRunning {
    param([int]$ProcessId)
    if ($ProcessId -le 0) {
        return $false
    }
    try {
        $proc = Get-Process -Id $ProcessId -ErrorAction Stop
        return ($null -ne $proc) -and (-not $proc.HasExited)
    } catch {
        return $false
    }
}

function Test-Health {
    try {
        $resp = Invoke-WebRequest -Uri "${Url}/api/v1/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Find-NvidiaSmi {
    $cmd = Get-Command "nvidia-smi.exe" -ErrorAction SilentlyContinue
    if ($null -ne $cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source)) {
        return $cmd.Source
    }
    $pf = $env:ProgramFiles
    if ([string]::IsNullOrWhiteSpace($pf)) {
        $pf = "C:\Program Files"
    }
    $cand = Join-Path (Join-Path (Join-Path $pf "NVIDIA Corporation") "NVSMI") "nvidia-smi.exe"
    if (Test-Path -LiteralPath $cand) {
        return $cand
    }
    return ""
}

function Test-NvidiaGpu {
    $smi = Find-NvidiaSmi
    if ([string]::IsNullOrWhiteSpace($smi)) {
        return $false
    }
    try {
        $null = & $smi -L 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Test-PythonWebReady {
    param([string]$PythonExe)
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        return $false
    }
    try {
        & $PythonExe -B -c "import numpy, fastapi, uvicorn, pydantic, pypdf, matplotlib, langgraph, langchain_openai, httpx" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Test-PythonHasTorch {
    param([string]$PythonExe)
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        return $false
    }
    try {
        & $PythonExe -B -c "import torch" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Find-OrInstallUv {
    $localUv = Join-Path $ToolsUvDir "uv.exe"
    if (Test-Path -LiteralPath $localUv) {
        return $localUv
    }

    $cmd = Get-Command "uv.exe" -ErrorAction SilentlyContinue
    if ($null -ne $cmd -and -not [string]::IsNullOrWhiteSpace($cmd.Source)) {
        return $cmd.Source
    }

    $userLocalUv = Join-Path (Join-Path (Join-Path $env:USERPROFILE ".local") "bin") "uv.exe"
    if (Test-Path -LiteralPath $userLocalUv) {
        return $userLocalUv
    }

    $cargoUv = Join-Path (Join-Path (Join-Path $env:USERPROFILE ".cargo") "bin") "uv.exe"
    if (Test-Path -LiteralPath $cargoUv) {
        return $cargoUv
    }

    Write-Host "未检测到 uv，正在自动下载独立版 uv 到 $ToolsUvDir（无需管理员权限，不修改系统环境）..."
    Enable-Tls12
    New-Item -ItemType Directory -Force -Path $ToolsUvDir | Out-Null

    # Method 1: Official Astral unmanaged installer into project-local .tools\uv
    $oldUnmanaged = $env:UV_UNMANAGED_INSTALL
    try {
        $env:UV_UNMANAGED_INSTALL = $ToolsUvDir
        $installerScript = Invoke-RestMethod -Uri "https://astral.sh/uv/install.ps1" -TimeoutSec 30
        if (-not [string]::IsNullOrWhiteSpace($installerScript)) {
            $sb = [scriptblock]::Create($installerScript)
            & $sb
        }
    } catch {
        Write-Host "官方安装脚本下载失败，尝试直接下载 GitHub Release 压缩包..."
    } finally {
        if ($null -eq $oldUnmanaged) {
            Remove-Item Env:UV_UNMANAGED_INSTALL -ErrorAction SilentlyContinue
        } else {
            $env:UV_UNMANAGED_INSTALL = $oldUnmanaged
        }
    }

    if (Test-Path -LiteralPath $localUv) {
        return $localUv
    }

    # Method 2: Direct GitHub release zip fallback
    $arch = "x86_64"
    if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") {
        $arch = "aarch64"
    }
    $zipName = "uv-${arch}-pc-windows-msvc.zip"
    $baseDownload = "https://github.com/astral-sh/uv/releases/latest/download"
    if (-not [string]::IsNullOrWhiteSpace($env:UV_INSTALLER_GITHUB_BASE_URL)) {
        $baseDownload = $env:UV_INSTALLER_GITHUB_BASE_URL.TrimEnd("/") + "/astral-sh/uv/releases/latest/download"
    }
    $zipUrl = "${baseDownload}/${zipName}"
    $zipPath = Join-Path $ToolsUvDir $zipName
    try {
        Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing -TimeoutSec 60
        Expand-Archive -LiteralPath $zipPath -DestinationPath $ToolsUvDir -Force
        Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
        if (-not (Test-Path -LiteralPath $localUv)) {
            $found = Get-ChildItem -Path $ToolsUvDir -Filter "uv.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -ne $found) {
                Copy-Item -LiteralPath $found.FullName -Destination $localUv -Force
            }
        }
    } catch {
        Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
    }

    if (Test-Path -LiteralPath $localUv) {
        return $localUv
    }

    throw "无法自动下载 uv。请检查网络或代理设置后重试，或手动安装 uv (https://docs.astral.sh/uv/)。"
}

function Resolve-EffectiveTorchIndex {
    if (-not [string]::IsNullOrWhiteSpace($TorchIndexUrl)) {
        return $TorchIndexUrl.Trim()
    }
    if ($CpuOnly.IsPresent) {
        return "https://download.pytorch.org/whl/cpu"
    }
    if ($Cuda.IsPresent) {
        return "https://download.pytorch.org/whl/cu128"
    }
    if (Test-NvidiaGpu) {
        return "https://download.pytorch.org/whl/cu128"
    }
    return "https://download.pytorch.org/whl/cpu"
}

function Invoke-Checked {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "命令执行失败 (exit=$LASTEXITCODE): $Executable $($Arguments -join ' ')"
    }
}

function Setup-WinVenv {
    if ($Reinstall.IsPresent -and (Test-Path -LiteralPath $WinVenv)) {
        Write-Host "正在清理旧的 Windows 虚拟环境: $WinVenv"
        Remove-Item -LiteralPath $WinVenv -Recurse -Force
    }

    Write-Host "正在初始化 Windows 独立免环境虚拟目录: $WinVenv"
    $pypiIndex = Resolve-PyPiIndex -MirrorValue $Mirror
    if (-not [string]::IsNullOrWhiteSpace($pypiIndex)) {
        Write-Host "使用 PyPI 镜像源: $pypiIndex"
        $env:UV_DEFAULT_INDEX = $pypiIndex
    }

    $uvExe = Find-OrInstallUv
    Write-Host "使用 uv: $uvExe"

    if (-not (Test-Path -LiteralPath $WinPython)) {
        Write-Host "正在使用 uv 创建 Python 3.12 独立环境（若本机无 Python 3.12 将自动下载独立版）..."
        & $uvExe venv --python 3.12 $WinVenv
        if ($LASTEXITCODE -ne 0) {
            Invoke-Checked -Executable $uvExe -Arguments @("venv", "--python", "3.12", "--managed-python", $WinVenv)
        }
    }

    $basePkgs = @(
        "numpy>=2.0",
        "pydantic>=2.8",
        "langchain-core>=0.3",
        "langgraph>=0.2",
        "langgraph-checkpoint-sqlite>=2.0",
        "langchain-openai>=0.2",
        "pypdf>=5.0",
        "matplotlib>=3.9",
        "fastapi>=0.115",
        "uvicorn>=0.32",
        "python-multipart>=0.0.12",
        "httpx>=0.27"
    )

    Write-Host "正在安装基础依赖..."
    $baseArgs = @("pip", "install", "--python", $WinPython) + $basePkgs
    Invoke-Checked -Executable $uvExe -Arguments $baseArgs

    if ($WithTorch) {
        $effectiveTorchIndex = Resolve-EffectiveTorchIndex
        if ($effectiveTorchIndex -like "*cu*") {
            Write-Host "检测到 NVIDIA GPU（或已指定 CUDA），正在安装 CUDA 版 PyTorch（源: $effectiveTorchIndex）..."
        } else {
            Write-Host "正在安装 PyTorch（源: $effectiveTorchIndex）..."
        }
        $torchArgs = @("pip", "install", "--python", $WinPython, "--index-url", $effectiveTorchIndex, "torch>=2.6")
        Invoke-Checked -Executable $uvExe -Arguments $torchArgs
    }

    if (-not (Test-PythonWebReady -PythonExe $WinPython)) {
        throw "Windows 独立虚拟环境依赖自检失败，请检查网络后运行 .\start-web.ps1 -Reinstall"
    }

    & $WinPython -I -B -c "import numpy" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "孤立模式导入 numpy 失败，请检查 $WinVenv 完整性。"
    }

    if ($WithTorch -and (-not (Test-PythonHasTorch -PythonExe $WinPython))) {
        throw "PyTorch 安装校验失败。"
    }

    (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ") | Set-Content -LiteralPath $ReadyStamp -Encoding UTF8
    Write-Host "Windows 独立免环境虚拟目录已就绪: $WinPython"
}

function Start-BrowserOpener {
    if ($NoBrowser.IsPresent) {
        return
    }
    $safeUrl = $Url.Replace("'", "''")
    $helperCode = @"
for (`$i = 0; `$i -lt 80; `$i++) {
    try {
        `$r = Invoke-WebRequest -Uri '$safeUrl/api/v1/health' -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        if (`$r.StatusCode -eq 200) {
            Start-Process '$safeUrl'
            break
        }
    } catch {
    }
    Start-Sleep -Milliseconds 250
}
"@
    try {
        Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoProfile", "-WindowStyle", "Hidden", "-Command", $helperCode) -WindowStyle Hidden | Out-Null
    } catch {
    }
}

function Format-QuotedArgList {
    param([string[]]$Items)
    $quoted = @()
    foreach ($item in $Items) {
        if ($item -match '[\s"]') {
            $quoted += ('"' + $item.Replace('"', '\"') + '"')
        } else {
            $quoted += $item
        }
    }
    return $quoted
}

# Handle -Status
if ($Status.IsPresent) {
    if (Test-Path -LiteralPath $PidFile) {
        $rawPid = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        $parsedPid = 0
        if ([int]::TryParse([string]$rawPid, [ref]$parsedPid) -and (Test-PidRunning -ProcessId $parsedPid)) {
            if (Test-Health) {
                Write-Host "RUNNING (pid=$parsedPid) -> $Url"
                exit 0
            }
            Write-Host "STARTING_OR_UNHEALTHY (pid=$parsedPid) -> $Url (log: $LogFile)"
            exit 1
        }
        Write-Host "STOPPED (stale pid file removed: $rawPid)"
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
        exit 1
    }
    Write-Host "STOPPED"
    exit 1
}

# Handle -Stop
if ($Stop.IsPresent) {
    if (-not (Test-Path -LiteralPath $PidFile)) {
        Write-Host "未发现后台服务 PID 文件（$PidFile）。"
        exit 0
    }
    $rawPid = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $parsedPid = 0
    if ([int]::TryParse([string]$rawPid, [ref]$parsedPid) -and (Test-PidRunning -ProcessId $parsedPid)) {
        Stop-Process -Id $parsedPid -Force -ErrorAction SilentlyContinue
        Write-Host "已停止 Cipher Agent 工作台 (pid=$parsedPid)。"
    } else {
        Write-Host "进程 (pid=$rawPid) 已不在运行，清理残留 PID 文件。"
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    exit 0
}

# Explicit install / reinstall
if ($InstallOnly.IsPresent -or $Reinstall.IsPresent) {
    Setup-WinVenv
    if ($InstallOnly.IsPresent) {
        Write-Host "免环境安装完成。可双击 start-web.bat 或执行 .\start-web.ps1 启动工作台。"
        exit 0
    }
}

# Resolve Python interpreter
$SelectedPy = ""
if (-not [string]::IsNullOrWhiteSpace($env:CIPHER_AGENT_PYTHON)) {
    if (-not (Test-Path -LiteralPath $env:CIPHER_AGENT_PYTHON)) {
        throw "CIPHER_AGENT_PYTHON 不存在: $env:CIPHER_AGENT_PYTHON"
    }
    $SelectedPy = $env:CIPHER_AGENT_PYTHON
} elseif (Test-PythonWebReady -PythonExe $WinPython) {
    if ((-not $WithTorch) -or (Test-PythonHasTorch -PythonExe $WinPython)) {
        $SelectedPy = $WinPython
    } else {
        Write-Host "检测到 $WinVenv 缺少 PyTorch，将自动补装（如不需要训练可加 -NoTorch）..."
        Setup-WinVenv
        $SelectedPy = $WinPython
    }
} else {
    Write-Host "未检测到可用的本地虚拟环境，正在自动执行 Windows 免环境一键安装（.venv-win）..."
    Setup-WinVenv
    $SelectedPy = $WinPython
}

if (-not (Test-Path -LiteralPath $StaticIndex)) {
    Write-Warning "未检测到前端构建产物 $StaticIndex，仅启动 API 服务。"
}

New-Item -ItemType Directory -Force -Path $Root | Out-Null

$SrcPath = Join-Path $ScriptDir "src"
if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
    $env:PYTHONPATH = $SrcPath
} else {
    $env:PYTHONPATH = "${SrcPath};$($env:PYTHONPATH)"
}
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
if ([string]::IsNullOrWhiteSpace($env:OPENBLAS_NUM_THREADS)) {
    $env:OPENBLAS_NUM_THREADS = "1"
}
if ([string]::IsNullOrWhiteSpace($env:OMP_NUM_THREADS)) {
    $env:OMP_NUM_THREADS = "1"
}

$WebArgs = @("-B", "-m", "cipher_agent", "web", "--root", $Root, "--host", $HostAddr, "--port", "$Port")
if ($AllowNonLocal.IsPresent) {
    $WebArgs += "--allow-non-local"
}

if ($Bg.IsPresent) {
    if (Test-Path -LiteralPath $PidFile) {
        $oldRaw = (Get-Content -LiteralPath $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        $oldPid = 0
        if ([int]::TryParse([string]$oldRaw, [ref]$oldPid) -and (Test-PidRunning -ProcessId $oldPid)) {
            Write-Host "后台服务已在运行 (pid=$oldPid) -> $Url"
            if (-not $NoBrowser.IsPresent) {
                Start-Process $Url
            }
            exit 0
        }
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    }

    $bgArgList = Format-QuotedArgList -Items $WebArgs
    $proc = Start-Process -FilePath $SelectedPy -ArgumentList $bgArgList -WorkingDirectory $ScriptDir -WindowStyle Hidden -RedirectStandardOutput $LogFile -RedirectStandardError $ErrLogFile -PassThru
    Set-Content -LiteralPath $PidFile -Value "$($proc.Id)" -Encoding ASCII

    for ($i = 0; $i -lt 120; $i++) {
        if (-not (Test-PidRunning -ProcessId $proc.Id)) {
            Write-Host "启动失败，错误日志（$ErrLogFile）："
            if (Test-Path -LiteralPath $ErrLogFile) {
                Get-Content -LiteralPath $ErrLogFile -Tail 30
            }
            Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
            exit 1
        }
        if (Test-Health) {
            Write-Host "Cipher Agent 工作台已后台启动 (pid=$($proc.Id))"
            Write-Host "使用解释器: $SelectedPy"
            Write-Host "访问地址: $Url"
            Write-Host "运行目录: $Root"
            Write-Host "日志文件: $LogFile / $ErrLogFile"
            Write-Host "停止命令: .\start-web.ps1 -Stop"
            if (-not $NoBrowser.IsPresent) {
                Start-Process $Url
            }
            exit 0
        }
        Start-Sleep -Milliseconds 250
    }
    Write-Host "等待健康检查超时 (pid=$($proc.Id))，请查看日志: $LogFile / $ErrLogFile"
    exit 1
}

Write-Host "正在启动 Cipher Agent 工作台..."
Write-Host "使用解释器: $SelectedPy"
Write-Host "访问地址: $Url"
Write-Host "运行目录: $Root"
Write-Host "按 Ctrl+C 停止服务。"
Start-BrowserOpener
& $SelectedPy @WebArgs
exit $LASTEXITCODE
