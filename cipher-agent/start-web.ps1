param(
    [int]$Port = 8765,
    [string]$HostAddr = "127.0.0.1",
    [string]$Root = "",
    [switch]$Bg,
    [switch]$Status,
    [switch]$Stop,
    [switch]$InstallOnly,
    [switch]$SwitchDevice,
    [switch]$Yes,
    [switch]$Reinstall,
    [switch]$NoTorch,
    [switch]$NoPiExtractor,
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
$ToolsNodeDir = Join-Path (Join-Path $ScriptDir ".tools") "node"
$PiExtractorDir = Join-Path $ScriptDir "pi-extractor"
$PiReadyStamp = Join-Path (Join-Path $ScriptDir ".tools") "pi-extractor.ready"
$NodeVersion = if (-not [string]::IsNullOrWhiteSpace($env:CIPHER_AGENT_NODE_VERSION)) { $env:CIPHER_AGENT_NODE_VERSION } else { "22.24.0" }
$WinVenv = Join-Path $ScriptDir ".venv-win"
$WinPython = Join-Path (Join-Path $WinVenv "Scripts") "python.exe"
$ReadyStamp = Join-Path $WinVenv ".cipher-agent-ready"
$ComputeModeFile = Join-Path $WinVenv ".compute-mode"
$PidFile = Join-Path $ScriptDir ".web-server.pid"
$LogFile = Join-Path $ScriptDir ".web-server.log"
$ErrLogFile = Join-Path $ScriptDir ".web-server.err.log"
$Url = "http://${HostAddr}:${Port}"

$script:UseTorch = -not $NoTorch.IsPresent
$script:UseCpuOnly = $CpuOnly.IsPresent
$script:UseCuda = $Cuda.IsPresent
$script:ExplicitComputeMode = ($NoTorch.IsPresent -or $CpuOnly.IsPresent -or $Cuda.IsPresent -or (-not [string]::IsNullOrWhiteSpace($TorchIndexUrl)))

function Show-Usage {
    @"
Cipher Agent Windows 免环境一键安装与启动脚本（自动下载 uv + Python 3.12 + 独立虚拟环境）

无需预先安装 Python、pip、Conda 或 Node.js，无需管理员权限。
首次运行自动检测 CPU 与 GPU；若检测到 NVIDIA GPU，将提示你选择使用 GPU 加速或仅使用 CPU。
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
  -SwitchDevice            重新检测 CPU/GPU 并切换 PyTorch 计算模式（GPU / CPU / 轻量）
  -Yes                     非交互模式（检测到 GPU 时自动选用 GPU，无 GPU 自动用 CPU）
  -Reinstall               删除并重建 .venv-win 虚拟环境
  -NoTorch                 跳过安装 PyTorch（轻量模式，仅浏览结果与 LLM 抽取）
  -NoPiExtractor           跳过自动安装 Node.js 22 与 Pi Agent SDK 提取引擎
  -CpuOnly                 强制安装 CPU 版 PyTorch（即使存在 GPU 也不使用 GPU）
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

function Get-CpuSummary {
    $cores = [Environment]::ProcessorCount
    $cpuName = ""
    try {
        $cpuObj = Get-CimInstance -ClassName Win32_Processor -ErrorAction Stop | Select-Object -First 1
        if ($null -ne $cpuObj -and -not [string]::IsNullOrWhiteSpace($cpuObj.Name)) {
            $cpuName = $cpuObj.Name.Trim()
        }
    } catch {
    }
    if ([string]::IsNullOrWhiteSpace($cpuName)) {
        $cpuName = $env:PROCESSOR_IDENTIFIER
    }
    if ([string]::IsNullOrWhiteSpace($cpuName)) {
        $cpuName = $env:PROCESSOR_ARCHITECTURE
    }
    return "${cpuName} (${cores} 核)"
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

function Get-GpuSummary {
    $smi = Find-NvidiaSmi
    if ([string]::IsNullOrWhiteSpace($smi)) {
        return ""
    }
    try {
        $lines = & $smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null
        if ($LASTEXITCODE -ne 0 -or $null -eq $lines) {
            return ""
        }
        $first = ($lines | Select-Object -First 1)
        if ($null -eq $first) {
            return ""
        }
        return ([string]$first).Trim()
    } catch {
        return ""
    }
}

function Test-NvidiaGpu {
    $summary = Get-GpuSummary
    return (-not [string]::IsNullOrWhiteSpace($summary))
}

function Select-ComputeModeIfNeeded {
    $cpuInfo = Get-CpuSummary
    $gpuInfo = Get-GpuSummary

    Write-Host "============================================================"
    Write-Host "硬件环境检测"
    Write-Host "  CPU : $cpuInfo"
    if (-not [string]::IsNullOrWhiteSpace($gpuInfo)) {
        Write-Host "  GPU : $gpuInfo"
    } else {
        Write-Host "  GPU : 未检测到 NVIDIA GPU"
    }
    Write-Host "============================================================"

    if ($script:ExplicitComputeMode) {
        return
    }

    if ([string]::IsNullOrWhiteSpace($gpuInfo)) {
        Write-Host "未检测到 NVIDIA GPU，将自动配置为 CPU 模式（安装轻量 CPU 版 PyTorch）。"
        $script:UseTorch = $true
        $script:UseCpuOnly = $true
        $script:UseCuda = $false
        return
    }

    $isInteractive = [Environment]::UserInteractive -and (-not [Console]::IsInputRedirected)
    if ($Yes.IsPresent -or (-not $isInteractive)) {
        Write-Host "检测到 NVIDIA GPU（非交互模式），默认启用 GPU 加速（CUDA 版 PyTorch）。"
        $script:UseTorch = $true
        $script:UseCuda = $true
        $script:UseCpuOnly = $false
        return
    }

    Write-Host "检测到可用 NVIDIA GPU，请选择计算模式："
    Write-Host "  [1] 使用 GPU 加速（安装 CUDA 版 PyTorch，默认，推荐用于训练）"
    Write-Host "  [2] 仅使用 CPU（安装轻量 CPU 版 PyTorch，不使用 GPU）"
    Write-Host "  [3] 轻量浏览模式（不安装 PyTorch，仅浏览结果与调用 LLM）"
    $choice = Read-Host "请输入选项 [1/2/3]（直接回车默认 1）"
    if ([string]::IsNullOrWhiteSpace($choice) -or $choice.Trim() -eq "1") {
        $script:UseTorch = $true
        $script:UseCuda = $true
        $script:UseCpuOnly = $false
        Write-Host "已选择：使用 NVIDIA GPU 加速（CUDA 版 PyTorch）。"
    } elseif ($choice.Trim() -eq "2") {
        $script:UseTorch = $true
        $script:UseCpuOnly = $true
        $script:UseCuda = $false
        Write-Host "已选择：仅使用 CPU（轻量 CPU 版 PyTorch）。"
    } elseif ($choice.Trim() -eq "3") {
        $script:UseTorch = $false
        $script:UseCpuOnly = $false
        $script:UseCuda = $false
        Write-Host "已选择：轻量浏览模式（跳过 PyTorch）。"
    } else {
        Write-Host "未识别选项 '$choice'，默认选择 [1] 使用 NVIDIA GPU 加速。"
        $script:UseTorch = $true
        $script:UseCuda = $true
        $script:UseCpuOnly = $false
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
    if ($script:UseCpuOnly) {
        return "https://download.pytorch.org/whl/cpu"
    }
    if ($script:UseCuda) {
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

function Install-OrSwitchTorch {
    param(
        [string]$UvExe,
        [bool]$ForceReinstall = $false
    )
    if (-not $script:UseTorch) {
        try {
            & $UvExe pip uninstall --python $WinPython torch 2>$null
        } catch {
        }
        Set-Content -LiteralPath $ComputeModeFile -Value "no-torch" -Encoding ASCII
        return
    }

    $effectiveTorchIndex = Resolve-EffectiveTorchIndex
    if ($effectiveTorchIndex -like "*cu*") {
        Write-Host "正在安装 CUDA 版 PyTorch（源: $effectiveTorchIndex）..."
    } else {
        Write-Host "正在安装 CPU 版 PyTorch（源: $effectiveTorchIndex）..."
    }

    $torchArgs = @("pip", "install", "--python", $WinPython)
    if ($ForceReinstall) {
        $torchArgs += @("--reinstall-package", "torch")
    }
    $torchArgs += @("--index-url", $effectiveTorchIndex, "torch>=2.6")
    Invoke-Checked -Executable $UvExe -Arguments $torchArgs

    if ($script:UseCpuOnly -or ($effectiveTorchIndex -like "*/cpu*")) {
        Set-Content -LiteralPath $ComputeModeFile -Value "cpu" -Encoding ASCII
    } else {
        Set-Content -LiteralPath $ComputeModeFile -Value "gpu" -Encoding ASCII
    }
}

function Setup-WinVenv {
    Select-ComputeModeIfNeeded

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
        "pypdfium2>=4.30",
        "matplotlib>=3.9",
        "fastapi>=0.115",
        "uvicorn>=0.32",
        "python-multipart>=0.0.12",
        "httpx>=0.27"
    )

    Write-Host "正在安装基础依赖..."
    $baseArgs = @("pip", "install", "--python", $WinPython) + $basePkgs
    Invoke-Checked -Executable $uvExe -Arguments $baseArgs

    Install-OrSwitchTorch -UvExe $uvExe -ForceReinstall:$false

    if (-not (Test-PythonWebReady -PythonExe $WinPython)) {
        throw "Windows 独立虚拟环境依赖自检失败，请检查网络后运行 .\start-web.ps1 -Reinstall"
    }

    & $WinPython -I -B -c "import numpy" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "孤立模式导入 numpy 失败，请检查 $WinVenv 完整性。"
    }

    if ($script:UseTorch -and (-not (Test-PythonHasTorch -PythonExe $WinPython))) {
        throw "PyTorch 安装校验失败。"
    }

    (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ") | Set-Content -LiteralPath $ReadyStamp -Encoding UTF8
    $modeLabel = "unknown"
    if (Test-Path -LiteralPath $ComputeModeFile) {
        $modeLabel = (Get-Content -LiteralPath $ComputeModeFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    }
    Write-Host "Windows 独立免环境虚拟目录已就绪: $WinPython（计算模式: $modeLabel）"
}

function Resolve-NodeMirror {
    if (-not [string]::IsNullOrWhiteSpace($env:CIPHER_AGENT_NODE_MIRROR)) {
        return $env:CIPHER_AGENT_NODE_MIRROR.TrimEnd("/")
    }
    $lower = if ([string]::IsNullOrWhiteSpace($Mirror)) { "" } else { $Mirror.Trim().ToLowerInvariant() }
    if ($lower -eq "tuna" -or $lower -eq "tsinghua" -or $lower -eq "aliyun") {
        return "https://npmmirror.com/mirrors/node"
    }
    return "https://nodejs.org/dist"
}

function Resolve-NpmRegistry {
    if (-not [string]::IsNullOrWhiteSpace($env:CIPHER_AGENT_NPM_REGISTRY)) {
        return $env:CIPHER_AGENT_NPM_REGISTRY.TrimEnd("/")
    }
    $lower = if ([string]::IsNullOrWhiteSpace($Mirror)) { "" } else { $Mirror.Trim().ToLowerInvariant() }
    if ($lower -eq "tuna" -or $lower -eq "tsinghua" -or $lower -eq "aliyun") {
        return "https://registry.npmmirror.com"
    }
    return ""
}

function Test-NodeMinVersion {
    param([string]$NodeExe)
    if ([string]::IsNullOrWhiteSpace($NodeExe) -or (-not (Test-Path -LiteralPath $NodeExe))) {
        return $false
    }
    try {
        $raw = (& $NodeExe -v 2>$null | Select-Object -First 1)
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($raw)) {
            return $false
        }
        $clean = ([string]$raw).Trim().TrimStart("v")
        $parts = $clean.Split(".")
        if ($parts.Length -lt 2) {
            return $false
        }
        $major = [int]$parts[0]
        $minor = [int]$parts[1]
        return ($major -gt 22) -or (($major -eq 22) -and ($minor -ge 19))
    } catch {
        return $false
    }
}

function Find-OrInstallNode {
    if (-not [string]::IsNullOrWhiteSpace($env:CIPHER_AGENT_NODE) -and (Test-NodeMinVersion -NodeExe $env:CIPHER_AGENT_NODE)) {
        return $env:CIPHER_AGENT_NODE
    }
    $localNode = Join-Path $ToolsNodeDir "node.exe"
    if (Test-NodeMinVersion -NodeExe $localNode) {
        return $localNode
    }
    $sysCmd = Get-Command node.exe -ErrorAction SilentlyContinue
    if ($sysCmd -and (Test-NodeMinVersion -NodeExe $sysCmd.Source)) {
        return $sysCmd.Source
    }

    Enable-Tls12
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
    $baseUrl = Resolve-NodeMirror
    $fileName = "node-v${NodeVersion}-win-${arch}.zip"
    $url = "${baseUrl}/v${NodeVersion}/${fileName}"
    $tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("cipher-node-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
    $zipPath = Join-Path $tmpRoot $fileName

    try {
        Write-Host "正在自动下载独立 Node.js v${NodeVersion} 到 $ToolsNodeDir ..."
        Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing -TimeoutSec 300
        Expand-Archive -LiteralPath $zipPath -DestinationPath $tmpRoot -Force
        $extractedDir = Join-Path $tmpRoot "node-v${NodeVersion}-win-${arch}"
        if (-not (Test-Path -LiteralPath (Join-Path $extractedDir "node.exe"))) {
            Write-Warning "解压 Node.js 后未找到 node.exe。"
            return ""
        }
        if (Test-Path -LiteralPath $ToolsNodeDir) {
            Remove-Item -LiteralPath $ToolsNodeDir -Recurse -Force
        }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ToolsNodeDir) | Out-Null
        Move-Item -LiteralPath $extractedDir -Destination $ToolsNodeDir
        return (Join-Path $ToolsNodeDir "node.exe")
    } catch {
        Write-Warning "自动下载 Node.js 失败（$url）：$($_.Exception.Message)"
        return ""
    } finally {
        Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Ensure-PiExtractor {
    if ($NoPiExtractor.IsPresent) {
        return
    }
    $pkgJson = Join-Path $PiExtractorDir "package.json"
    if (-not (Test-Path -LiteralPath $pkgJson)) {
        return
    }

    $lockFile = Join-Path $PiExtractorDir "package-lock.json"
    $lockHash = "nolock"
    if (Test-Path -LiteralPath $lockFile) {
        $lockHash = (Get-FileHash -LiteralPath $lockFile -Algorithm SHA256).Hash.ToLowerInvariant()
    }

    $nodeExe = Find-OrInstallNode
    if ([string]::IsNullOrWhiteSpace($nodeExe)) {
        Write-Warning "未能就绪 Node.js >= 22.19.0，Pi Agent SDK 提取引擎暂不可用（可在界面切换为 LangChain 提取器或传 -NoPiExtractor）。"
        return
    }

    $sdkPkg = Join-Path (Join-Path (Join-Path (Join-Path $PiExtractorDir "node_modules") "@earendil-works") "pi-coding-agent") "package.json"
    $distEntry = Join-Path (Join-Path $PiExtractorDir "dist") "index.js"
    $currentStamp = ""
    if (Test-Path -LiteralPath $PiReadyStamp) {
        $currentStamp = ([string](Get-Content -LiteralPath $PiReadyStamp -ErrorAction SilentlyContinue | Select-Object -First 1)).Trim().ToLowerInvariant()
    }
    if ((-not $Reinstall.IsPresent) -and (Test-Path -LiteralPath $sdkPkg) -and (Test-Path -LiteralPath $distEntry) -and ($currentStamp -eq $lockHash)) {
        return
    }

    $nodeDir = Split-Path -Parent $nodeExe
    $npmCmd = Join-Path $nodeDir "npm.cmd"
    if (-not (Test-Path -LiteralPath $npmCmd)) {
        $sysNpm = Get-Command npm.cmd -ErrorAction SilentlyContinue
        if ($sysNpm) { $npmCmd = $sysNpm.Source } else { $npmCmd = "" }
    }
    if ([string]::IsNullOrWhiteSpace($npmCmd)) {
        Write-Warning "未找到 npm.cmd，无法自动安装 Pi Agent SDK 提取依赖。"
        return
    }

    $npmArgs = if (Test-Path -LiteralPath $lockFile) {
        @("ci", "--omit=dev", "--no-audit", "--no-fund")
    } else {
        @("install", "--omit=dev", "--no-audit", "--no-fund")
    }
    $registry = Resolve-NpmRegistry
    if (-not [string]::IsNullOrWhiteSpace($registry)) {
        Write-Host "使用 npm 镜像源: $registry"
        $npmArgs += "--registry=$registry"
    }

    Write-Host "正在自动安装 Pi Agent SDK 论文提取引擎依赖（$PiExtractorDir）..."
    $prevPath = $env:PATH
    Push-Location -LiteralPath $PiExtractorDir
    try {
        $env:PATH = "${nodeDir};${prevPath}"
        & $npmCmd @npmArgs
        if ($LASTEXITCODE -eq 0) {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $PiReadyStamp) | Out-Null
            Set-Content -LiteralPath $PiReadyStamp -Value $lockHash -Encoding ASCII
            $ver = (& $nodeExe -v 2>$null | Select-Object -First 1)
            Write-Host "Pi Agent SDK 论文提取引擎已就绪（Node $ver）。"
        } else {
            Write-Warning "Pi Agent SDK 依赖安装失败；你仍可运行工作台并在高级参数中切换为 LangChain 提取器。"
        }
    } finally {
        $env:PATH = $prevPath
        Pop-Location
    }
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

# Handle -SwitchDevice
if ($SwitchDevice.IsPresent) {
    if (-not (Test-Path -LiteralPath $WinPython)) {
        Setup-WinVenv
    } else {
        Select-ComputeModeIfNeeded
        $uvExe = Find-OrInstallUv
        Install-OrSwitchTorch -UvExe $uvExe -ForceReinstall:$true
        $newMode = (Get-Content -LiteralPath $ComputeModeFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        Write-Host "已切换计算模式为: $newMode。请重启工作台使其生效。"
    }
    exit 0
}

# Explicit install / reinstall
if ($InstallOnly.IsPresent -or $Reinstall.IsPresent) {
    Setup-WinVenv
    Ensure-PiExtractor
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
    $savedMode = ""
    if (Test-Path -LiteralPath $ComputeModeFile) {
        $savedMode = ([string](Get-Content -LiteralPath $ComputeModeFile -ErrorAction SilentlyContinue | Select-Object -First 1)).Trim()
    }
    if ((-not $script:UseTorch) -or (($savedMode -eq "no-torch") -and (-not $script:ExplicitComputeMode)) -or (Test-PythonHasTorch -PythonExe $WinPython)) {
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

Ensure-PiExtractor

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
