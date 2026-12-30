#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
WORKTREE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
REPO_ROOT="$WORKTREE_ROOT"
if GIT_COMMON="$(git -C "$WORKTREE_ROOT" rev-parse --git-common-dir 2>/dev/null)"; then
  REPO_ROOT="$(cd "$WORKTREE_ROOT/$GIT_COMMON/.." 2>/dev/null && pwd -P || cd "$GIT_COMMON/.." && pwd -P)"
fi

STATIC_INDEX="$SCRIPT_DIR/src/cipher_agent/web/static/index.html"
AGENT_SITE="$SCRIPT_DIR/.venv/lib/python3.12/site-packages"
ROOT_SITE="$REPO_ROOT/.venv/lib/python3.12/site-packages"
TOOLS_UV_DIR="$SCRIPT_DIR/.tools/uv"
TOOLS_NODE_DIR="$SCRIPT_DIR/.tools/node"
PI_EXTRACTOR_DIR="$SCRIPT_DIR/pi-extractor"
PI_EXTRACTOR_READY_STAMP="$SCRIPT_DIR/.tools/pi-extractor.ready"
HOST_VENV="$SCRIPT_DIR/.venv-host"
HOST_READY_STAMP="$HOST_VENV/.cipher-agent-ready"
COMPUTE_MODE_FILE="$HOST_VENV/.compute-mode"

HOST="127.0.0.1"
PORT="8765"
ROOT_DIR="$SCRIPT_DIR/runs"
ALLOW_NON_LOCAL=0
MODE="foreground"
SETUP_HOST=0
REINSTALL_HOST=0
INSTALL_ONLY=0
SWITCH_DEVICE=0
YES_NONINTERACTIVE=0
EXPLICIT_COMPUTE_MODE=0
WITH_TORCH=1
WITH_PI_EXTRACTOR=1
CPU_ONLY=0
FORCE_CUDA=0
REUSE_SITE=0
OPEN_BROWSER=0
TORCH_INDEX_URL="${CIPHER_AGENT_TORCH_INDEX_URL:-}"
PYPI_MIRROR="${CIPHER_AGENT_PYPI_MIRROR:-}"
NODE_VERSION="${CIPHER_AGENT_NODE_VERSION:-22.24.0}"

if [[ -n "$TORCH_INDEX_URL" ]]; then
  EXPLICIT_COMPUTE_MODE=1
fi

usage() {
  cat <<'EOF'
Cipher Agent Linux 免环境一键安装与启动脚本（自动下载 uv + Python 3.12 + 独立虚拟环境）

无需预先安装 Python、pip、Conda 或 Node.js，首次运行自动检测 CPU 与 GPU；
若检测到 NVIDIA GPU，将提示你选择使用 GPU 加速或仅使用 CPU。

用法:
  ./start-web.sh [选项]

选项:
  --port PORT                 监听端口（默认: 8765）
  --host HOST                 监听地址（默认: 127.0.0.1，仅允许回环地址）
  --root DIR                  运行记录目录（默认: ./runs）
  --bg                        后台启动并等待健康检查就绪
  --status                    查看后台服务状态与健康检查
  --stop                      停止通过 --bg 启动的后台服务
  --open                      就绪后尝试用默认浏览器打开工作台
  --install-only              仅完成免环境安装与自检，不启动 Web 服务
  --switch-device             重新检测 CPU/GPU 并切换 PyTorch 计算模式（GPU / CPU / 轻量）
  --yes, -y                   非交互模式（检测到 GPU 时自动选用 GPU，无 GPU 自动用 CPU）
  --setup-host                显式创建/补齐宿主机 .venv-host（宿主机首次运行会自动触发）
  --reinstall-host            重建宿主机 .venv-host 并重新安装依赖
  --with-torch                安装 PyTorch（默认开启，支持本地 CPU/GPU 训练）
  --no-torch                  跳过安装 PyTorch（轻量模式，仅浏览结果与调用 LLM）
  --no-pi-extractor           跳过自动安装 Node.js 22 与 Pi Agent SDK 提取引擎
  --cpu-only                  强制安装 CPU 版 PyTorch（即使存在 GPU 也不使用 GPU）
  --cuda                      强制按 CUDA/默认 PyPI 源安装 PyTorch
  --torch-index-url URL       指定 PyTorch wheel 源（例如 https://download.pytorch.org/whl/cu128）
  --mirror NAME_OR_URL        指定 PyPI 镜像加速（支持 tuna / aliyun / 自定义 URL）
  --reuse-site                宿主机跳过自动建 venv，尝试复用容器 3.12 site-packages
  --allow-non-local           显式允许非回环监听地址（谨慎使用）
  -h, --help                  显示帮助信息

环境变量:
  CIPHER_AGENT_PYTHON          手动指定 Python 解释器路径（优先使用）
  CIPHER_AGENT_TORCH_INDEX_URL 指定 PyTorch wheel 源（等同 --torch-index-url）
  CIPHER_AGENT_PYPI_MIRROR     指定 PyPI 镜像（等同 --mirror）
  UV_PYTHON_INSTALL_MIRROR     可选：自定义 uv 下载独立 Python 的镜像源
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --host)
      HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --root)
      ROOT_DIR="${2:?--root requires a value}"
      shift 2
      ;;
    --bg)
      MODE="background"
      shift
      ;;
    --status)
      MODE="status"
      shift
      ;;
    --stop)
      MODE="stop"
      shift
      ;;
    --open)
      OPEN_BROWSER=1
      shift
      ;;
    --install-only)
      INSTALL_ONLY=1
      SETUP_HOST=1
      shift
      ;;
    --switch-device)
      SWITCH_DEVICE=1
      shift
      ;;
    --yes|-y)
      YES_NONINTERACTIVE=1
      shift
      ;;
    --setup-host)
      SETUP_HOST=1
      shift
      ;;
    --reinstall-host)
      SETUP_HOST=1
      REINSTALL_HOST=1
      shift
      ;;
    --with-torch)
      WITH_TORCH=1
      shift
      ;;
    --no-torch)
      WITH_TORCH=0
      EXPLICIT_COMPUTE_MODE=1
      shift
      ;;
    --no-pi-extractor)
      WITH_PI_EXTRACTOR=0
      shift
      ;;
    --cpu-only)
      WITH_TORCH=1
      CPU_ONLY=1
      FORCE_CUDA=0
      EXPLICIT_COMPUTE_MODE=1
      shift
      ;;
    --cuda)
      WITH_TORCH=1
      FORCE_CUDA=1
      CPU_ONLY=0
      EXPLICIT_COMPUTE_MODE=1
      shift
      ;;
    --torch-index-url)
      WITH_TORCH=1
      TORCH_INDEX_URL="${2:?--torch-index-url requires a value}"
      EXPLICIT_COMPUTE_MODE=1
      shift 2
      ;;
    --mirror)
      PYPI_MIRROR="${2:?--mirror requires a value}"
      shift 2
      ;;
    --reuse-site)
      REUSE_SITE=1
      shift
      ;;
    --allow-non-local)
      ALLOW_NON_LOCAL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

PID_FILE="$SCRIPT_DIR/.web-server.pid"
LOG_FILE="$SCRIPT_DIR/.web-server.log"
URL="http://${HOST}:${PORT}"

resolve_pypi_index() {
  case "${PYPI_MIRROR}" in
    "")
      echo ""
      ;;
    tuna|tsinghua)
      echo "https://pypi.tuna.tsinghua.edu.cn/simple"
      ;;
    aliyun)
      echo "https://mirrors.aliyun.com/pypi/simple"
      ;;
    *)
      echo "$PYPI_MIRROR"
      ;;
  esac
}

is_pid_running() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

detect_cpu_summary() {
  local cores="1"
  if command -v nproc >/dev/null 2>&1; then
    cores="$(nproc)"
  elif [[ -r /proc/cpuinfo ]]; then
    cores="$(grep -c '^processor' /proc/cpuinfo 2>/dev/null || echo 1)"
  fi
  local model=""
  if [[ -r /proc/cpuinfo ]]; then
    model="$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null | sed 's/^[[:space:]]*//')"
  fi
  if [[ -z "$model" ]]; then
    model="$(uname -m)"
  fi
  echo "${model} (${cores} 核)"
}

detect_gpu_summary() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 1
  fi
  local line
  line="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [[ -z "$line" ]]; then
    return 1
  fi
  echo "$line"
  return 0
}

has_nvidia_gpu() {
  detect_gpu_summary >/dev/null 2>&1
}

prompt_compute_mode_if_needed() {
  local cpu_info gpu_info
  cpu_info="$(detect_cpu_summary)"
  gpu_info="$(detect_gpu_summary || true)"

  echo "============================================================"
  echo "硬件环境检测"
  echo "  CPU : $cpu_info"
  if [[ -n "$gpu_info" ]]; then
    echo "  GPU : $gpu_info"
  else
    echo "  GPU : 未检测到 NVIDIA GPU"
  fi
  echo "============================================================"

  if [[ "$EXPLICIT_COMPUTE_MODE" -eq 1 ]]; then
    return 0
  fi

  if [[ -z "$gpu_info" ]]; then
    echo "未检测到 NVIDIA GPU，将自动配置为 CPU 模式（安装轻量 CPU 版 PyTorch）。"
    WITH_TORCH=1
    CPU_ONLY=1
    FORCE_CUDA=0
    return 0
  fi

  # NVIDIA GPU detected: let user choose when interactive
  if [[ "$YES_NONINTERACTIVE" -eq 1 ]] || [[ ! -t 0 ]]; then
    echo "检测到 NVIDIA GPU（非交互模式），默认启用 GPU 加速（CUDA 版 PyTorch）。"
    WITH_TORCH=1
    FORCE_CUDA=1
    CPU_ONLY=0
    return 0
  fi

  echo "检测到可用 NVIDIA GPU，请选择计算模式："
  echo "  [1] 使用 GPU 加速（安装 CUDA 版 PyTorch，默认，推荐用于训练）"
  echo "  [2] 仅使用 CPU（安装轻量 CPU 版 PyTorch，不使用 GPU）"
  echo "  [3] 轻量浏览模式（不安装 PyTorch，仅浏览结果与调用 LLM）"
  local choice=""
  read -r -p "请输入选项 [1/2/3]（直接回车默认 1）: " choice || choice=""
  case "${choice:-1}" in
    1|"")
      WITH_TORCH=1
      FORCE_CUDA=1
      CPU_ONLY=0
      echo "已选择：使用 NVIDIA GPU 加速（CUDA 版 PyTorch）。"
      ;;
    2)
      WITH_TORCH=1
      CPU_ONLY=1
      FORCE_CUDA=0
      echo "已选择：仅使用 CPU（轻量 CPU 版 PyTorch）。"
      ;;
    3)
      WITH_TORCH=0
      CPU_ONLY=0
      FORCE_CUDA=0
      echo "已选择：轻量浏览模式（跳过 PyTorch）。"
      ;;
    *)
      echo "未识别选项 '${choice}'，默认选择 [1] 使用 NVIDIA GPU 加速。"
      WITH_TORCH=1
      FORCE_CUDA=1
      CPU_ONLY=0
      ;;
  esac
}

python_is_312() {
  local py="$1"
  [[ -x "$py" ]] && "$py" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null
}

python_is_ge_312() {
  local py="$1"
  [[ -x "$py" ]] && "$py" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null
}

python_can_run_web() {
  local py="$1"
  local extra_pp="${2:-}"
  [[ -x "$py" ]] || return 1
  if [[ -n "$extra_pp" ]]; then
    PYTHONPATH="$extra_pp" "$py" -B -c 'import numpy, fastapi, uvicorn, pydantic, pypdf, matplotlib, langgraph, langchain_openai, httpx' 2>/dev/null
  else
    "$py" -B -c 'import numpy, fastapi, uvicorn, pydantic, pypdf, matplotlib, langgraph, langchain_openai, httpx' 2>/dev/null
  fi
}

python_has_torch() {
  local py="$1"
  [[ -x "$py" ]] && "$py" -B -c 'import torch' 2>/dev/null
}

find_host_python_ge_312() {
  local cand
  for cand in python3.12 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      local resolved
      resolved="$(command -v "$cand")"
      if python_is_ge_312 "$resolved"; then
        echo "$resolved"
        return 0
      fi
    fi
  done
  for cand in \
    "$HOME"/.local/share/uv/python/cpython-3.12*/bin/python3.12 \
    "$HOME"/miniconda3/bin/python \
    "$HOME"/miniconda3/envs/*/bin/python \
    "$HOME"/anaconda3/bin/python \
    "$HOME"/anaconda3/envs/*/bin/python \
    "$HOME"/mambaforge/envs/*/bin/python \
    /usr/bin/python3.12 \
    /usr/local/bin/python3.12; do
    if python_is_ge_312 "$cand"; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

find_or_install_uv() {
  if [[ -x "$TOOLS_UV_DIR/uv" ]]; then
    echo "$TOOLS_UV_DIR/uv"
    return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [[ -x "$HOME/.local/bin/uv" ]]; then
    echo "$HOME/.local/bin/uv"
    return 0
  fi
  if [[ -x "$HOME/.cargo/bin/uv" ]]; then
    echo "$HOME/.cargo/bin/uv"
    return 0
  fi

  echo "未检测到 uv，正在自动下载独立版 uv 到 $TOOLS_UV_DIR（无需 root，不修改系统配置）..." >&2
  mkdir -p "$TOOLS_UV_DIR"
  if command -v curl >/dev/null 2>&1; then
    if curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$TOOLS_UV_DIR" sh >&2; then
      if [[ -x "$TOOLS_UV_DIR/uv" ]]; then
        echo "$TOOLS_UV_DIR/uv"
        return 0
      fi
    fi
  elif command -v wget >/dev/null 2>&1; then
    if wget -qO- https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$TOOLS_UV_DIR" sh >&2; then
      if [[ -x "$TOOLS_UV_DIR/uv" ]]; then
        echo "$TOOLS_UV_DIR/uv"
        return 0
      fi
    fi
  fi
  return 1
}

resolve_effective_torch_index() {
  if [[ -n "$TORCH_INDEX_URL" ]]; then
    echo "$TORCH_INDEX_URL"
    return 0
  fi
  if [[ "$CPU_ONLY" -eq 1 ]]; then
    echo "https://download.pytorch.org/whl/cpu"
    return 0
  fi
  if [[ "$FORCE_CUDA" -eq 1 ]]; then
    echo ""
    return 0
  fi
  if has_nvidia_gpu; then
    echo ""
  else
    echo "https://download.pytorch.org/whl/cpu"
  fi
}

install_or_switch_torch() {
  local uv_bin="$1"
  local effective_torch_index
  effective_torch_index="$(resolve_effective_torch_index)"

  if [[ "$WITH_TORCH" -eq 0 ]]; then
    if [[ -n "$uv_bin" ]]; then
      "$uv_bin" pip uninstall --python "$HOST_VENV/bin/python" torch 2>/dev/null || true
    elif [[ -x "$HOST_VENV/bin/pip" ]]; then
      "$HOST_VENV/bin/pip" uninstall -y torch 2>/dev/null || true
    fi
    echo "no-torch" > "$COMPUTE_MODE_FILE"
    return 0
  fi

  local reinstall_flag=()
  if [[ "$SWITCH_DEVICE" -eq 1 ]]; then
    reinstall_flag=(--reinstall-package torch)
  fi

  if [[ -n "$uv_bin" ]]; then
    if [[ -n "$effective_torch_index" ]]; then
      echo "正在使用 uv 安装 PyTorch（源: $effective_torch_index）..."
      "$uv_bin" pip install --python "$HOST_VENV/bin/python" "${reinstall_flag[@]}" --index-url "$effective_torch_index" "torch>=2.6"
    else
      echo "正在使用 uv 安装 CUDA 版 PyTorch..."
      "$uv_bin" pip install --python "$HOST_VENV/bin/python" "${reinstall_flag[@]}" "torch>=2.6"
    fi
  else
    local pip_force=()
    if [[ "$SWITCH_DEVICE" -eq 1 ]]; then
      pip_force=(--force-reinstall --no-deps)
    fi
    if [[ -n "$effective_torch_index" ]]; then
      echo "正在使用 pip 安装 PyTorch（源: $effective_torch_index）..."
      "$HOST_VENV/bin/pip" install "${pip_force[@]}" --index-url "$effective_torch_index" "torch>=2.6"
    else
      echo "正在使用 pip 安装 CUDA 版 PyTorch..."
      "$HOST_VENV/bin/pip" install "${pip_force[@]}" "torch>=2.6"
    fi
  fi

  if [[ "$CPU_ONLY" -eq 1 ]] || [[ "$effective_torch_index" == *"/cpu"* ]]; then
    echo "cpu" > "$COMPUTE_MODE_FILE"
  else
    echo "gpu" > "$COMPUTE_MODE_FILE"
  fi
}

setup_host_venv() {
  prompt_compute_mode_if_needed

  if [[ "$REINSTALL_HOST" -eq 1 ]] && [[ -d "$HOST_VENV" ]]; then
    echo "正在清理旧的宿主机虚拟环境: $HOST_VENV"
    rm -rf "$HOST_VENV"
  fi

  echo "正在初始化项目独立免环境虚拟目录: $HOST_VENV"
  local pypi_index
  pypi_index="$(resolve_pypi_index)"
  if [[ -n "$pypi_index" ]]; then
    echo "使用 PyPI 镜像源: $pypi_index"
    export UV_DEFAULT_INDEX="$pypi_index"
    export PIP_INDEX_URL="$pypi_index"
  fi

  local base_pkgs=(
    "numpy>=2.0"
    "pydantic>=2.8"
    "langchain-core>=0.3"
    "langgraph>=0.2"
    "langgraph-checkpoint-sqlite>=2.0"
    "langchain-openai>=0.2"
    "pypdf>=5.0"
    "pypdfium2>=4.30"
    "matplotlib>=3.9"
    "fastapi>=0.115"
    "uvicorn>=0.32"
    "python-multipart>=0.0.12"
    "httpx>=0.27"
  )

  local uv_bin=""
  uv_bin="$(find_or_install_uv || true)"

  if [[ -n "$uv_bin" ]]; then
    if [[ ! -x "$HOST_VENV/bin/python" ]]; then
      echo "正在使用 uv 创建 Python 3.12 独立环境（若本机无 Python 3.12 将自动下载独立版）..."
      if ! "$uv_bin" venv --python 3.12 "$HOST_VENV"; then
        "$uv_bin" venv --python 3.12 --managed-python "$HOST_VENV"
      fi
    fi
    echo "正在使用 uv ($uv_bin) 安装基础依赖..."
    "$uv_bin" pip install --python "$HOST_VENV/bin/python" "${base_pkgs[@]}"
  else
    local base_py=""
    base_py="$(find_host_python_ge_312 || true)"
    if [[ -z "$base_py" ]]; then
      echo "错误：无法自动下载 uv，且本机未找到 Python >= 3.12。" >&2
      echo "请检查网络连接或代理设置后重试，或手动安装 uv (https://docs.astral.sh/uv/)。" >&2
      exit 1
    fi
    if [[ ! -x "$HOST_VENV/bin/python" ]]; then
      "$base_py" -m venv "$HOST_VENV"
    fi
    echo "正在使用 pip 安装基础依赖（解释器: $base_py）..."
    "$HOST_VENV/bin/python" -m pip install --upgrade pip
    "$HOST_VENV/bin/pip" install "${base_pkgs[@]}"
  fi

  install_or_switch_torch "$uv_bin"

  if ! python_can_run_web "$HOST_VENV/bin/python"; then
    echo "错误：独立虚拟环境依赖自检失败，请检查网络或代理后执行 ./start-web.sh --reinstall-host。" >&2
    exit 1
  fi
  if ! "$HOST_VENV/bin/python" -I -B -c "import numpy" 2>/dev/null; then
    echo "警告：孤立模式导入 numpy 失败，请检查 $HOST_VENV 环境完整性。" >&2
  fi
  if [[ "$WITH_TORCH" -eq 1 ]] && ! python_has_torch "$HOST_VENV/bin/python"; then
    echo "错误：PyTorch 安装校验失败。" >&2
    exit 1
  fi

  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$HOST_READY_STAMP"
  echo "项目独立免环境虚拟目录已就绪: $HOST_VENV/bin/python（计算模式: $(cat "$COMPUTE_MODE_FILE" 2>/dev/null || echo unknown)）"
}

resolve_node_mirror() {
  if [[ -n "${CIPHER_AGENT_NODE_MIRROR:-}" ]]; then
    echo "${CIPHER_AGENT_NODE_MIRROR%/}"
    return 0
  fi
  case "${PYPI_MIRROR}" in
    tuna|tsinghua|aliyun)
      echo "https://npmmirror.com/mirrors/node"
      ;;
    *)
      echo "https://nodejs.org/dist"
      ;;
  esac
}

resolve_npm_registry() {
  if [[ -n "${CIPHER_AGENT_NPM_REGISTRY:-}" ]]; then
    echo "${CIPHER_AGENT_NPM_REGISTRY%/}"
    return 0
  fi
  case "${PYPI_MIRROR}" in
    tuna|tsinghua|aliyun)
      echo "https://registry.npmmirror.com"
      ;;
    *)
      echo ""
      ;;
  esac
}

node_meets_min_version() {
  local node_bin="$1"
  [[ -x "$node_bin" ]] || return 1
  local raw
  raw="$("$node_bin" -v 2>/dev/null || true)"
  raw="${raw#v}"
  local major="${raw%%.*}"
  local rest="${raw#*.}"
  local minor="${rest%%.*}"
  [[ "$major" =~ ^[0-9]+$ && "$minor" =~ ^[0-9]+$ ]] || return 1
  if (( major > 22 )) || (( major == 22 && minor >= 19 )); then
    return 0
  fi
  return 1
}

find_or_install_node() {
  if [[ -n "${CIPHER_AGENT_NODE:-}" ]] && node_meets_min_version "$CIPHER_AGENT_NODE"; then
    echo "$CIPHER_AGENT_NODE"
    return 0
  fi
  if node_meets_min_version "$TOOLS_NODE_DIR/bin/node"; then
    echo "$TOOLS_NODE_DIR/bin/node"
    return 0
  fi
  local sys_node=""
  sys_node="$(command -v node 2>/dev/null || true)"
  if [[ -n "$sys_node" ]] && node_meets_min_version "$sys_node"; then
    echo "$sys_node"
    return 0
  fi

  local uname_s uname_m node_os node_arch
  uname_s="$(uname -s)"
  uname_m="$(uname -m)"
  case "$uname_s" in
    Linux) node_os="linux" ;;
    Darwin) node_os="darwin" ;;
    *)
      echo "警告：当前系统 ($uname_s) 不支持自动下载 Node.js，请手动安装 Node >= 22.19.0。" >&2
      return 1
      ;;
  esac
  case "$uname_m" in
    x86_64|amd64) node_arch="x64" ;;
    aarch64|arm64) node_arch="arm64" ;;
    *)
      echo "警告：当前架构 ($uname_m) 不支持自动下载 Node.js，请手动安装 Node >= 22.19.0。" >&2
      return 1
      ;;
  esac

  local ext="tar.gz"
  if command -v xz >/dev/null 2>&1; then
    ext="tar.xz"
  fi
  local base_url filename url tmp_dir archive extracted_dir
  base_url="$(resolve_node_mirror)"
  filename="node-v${NODE_VERSION}-${node_os}-${node_arch}.${ext}"
  url="${base_url}/v${NODE_VERSION}/${filename}"
  tmp_dir="$(mktemp -d)"
  archive="$tmp_dir/$filename"

  echo "正在自动下载独立 Node.js v${NODE_VERSION} 到 $TOOLS_NODE_DIR ..." >&2
  local downloaded=0
  if command -v curl >/dev/null 2>&1; then
    if curl -fsSL "$url" -o "$archive"; then
      downloaded=1
    fi
  elif command -v wget >/dev/null 2>&1; then
    if wget -qO "$archive" "$url"; then
      downloaded=1
    fi
  fi

  if [[ "$downloaded" -ne 1 ]]; then
    rm -rf "$tmp_dir"
    echo "警告：下载 Node.js 失败（$url）。" >&2
    return 1
  fi

  if [[ "$ext" == "tar.xz" ]]; then
    tar -xJf "$archive" -C "$tmp_dir"
  else
    tar -xzf "$archive" -C "$tmp_dir"
  fi
  extracted_dir="$tmp_dir/node-v${NODE_VERSION}-${node_os}-${node_arch}"
  if [[ ! -x "$extracted_dir/bin/node" ]]; then
    rm -rf "$tmp_dir"
    echo "警告：解压 Node.js 后未找到 bin/node。" >&2
    return 1
  fi

  rm -rf "$TOOLS_NODE_DIR"
  mkdir -p "$(dirname "$TOOLS_NODE_DIR")"
  mv "$extracted_dir" "$TOOLS_NODE_DIR"
  rm -rf "$tmp_dir"
  echo "$TOOLS_NODE_DIR/bin/node"
}

ensure_pi_extractor() {
  if [[ "$WITH_PI_EXTRACTOR" -eq 0 ]]; then
    return 0
  fi
  if [[ ! -f "$PI_EXTRACTOR_DIR/package.json" ]]; then
    return 0
  fi

  local lock_hash="nolock"
  if [[ -f "$PI_EXTRACTOR_DIR/package-lock.json" ]]; then
    if command -v sha256sum >/dev/null 2>&1; then
      lock_hash="$(sha256sum "$PI_EXTRACTOR_DIR/package-lock.json" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
      lock_hash="$(shasum -a 256 "$PI_EXTRACTOR_DIR/package-lock.json" | awk '{print $1}')"
    fi
  fi

  local node_bin=""
  node_bin="$(find_or_install_node || true)"
  if [[ -z "$node_bin" ]]; then
    echo "警告：未能就绪 Node.js >= 22.19.0，Pi Agent SDK 提取引擎暂不可用（可在界面切换为 LangChain 提取器或使用 --no-pi-extractor）。" >&2
    return 0
  fi

  local sdk_pkg="$PI_EXTRACTOR_DIR/node_modules/@earendil-works/pi-coding-agent/package.json"
  local current_stamp=""
  if [[ -f "$PI_EXTRACTOR_READY_STAMP" ]]; then
    current_stamp="$(tr -d '[:space:]' < "$PI_EXTRACTOR_READY_STAMP")"
  fi
  if [[ "$REINSTALL_HOST" -eq 0 ]] && [[ -f "$sdk_pkg" ]] && [[ -f "$PI_EXTRACTOR_DIR/dist/index.js" ]] && [[ "$current_stamp" == "$lock_hash" ]]; then
    return 0
  fi

  local node_dir npm_bin npm_registry
  node_dir="$(dirname "$node_bin")"
  npm_bin="$node_dir/npm"
  if [[ ! -x "$npm_bin" ]]; then
    npm_bin="$(command -v npm 2>/dev/null || true)"
  fi
  if [[ -z "$npm_bin" ]]; then
    echo "警告：未找到 npm，无法自动安装 Pi Agent SDK 提取依赖。" >&2
    return 0
  fi

  npm_registry="$(resolve_npm_registry)"
  local npm_args=(ci --omit=dev --no-audit --no-fund)
  if [[ ! -f "$PI_EXTRACTOR_DIR/package-lock.json" ]]; then
    npm_args=(install --omit=dev --no-audit --no-fund)
  fi
  if [[ -n "$npm_registry" ]]; then
    echo "使用 npm 镜像源: $npm_registry"
    npm_args+=(--registry="$npm_registry")
  fi

  echo "正在自动安装 Pi Agent SDK 论文提取引擎依赖（$PI_EXTRACTOR_DIR）..."
  if (cd "$PI_EXTRACTOR_DIR" && PATH="$node_dir:$PATH" "$npm_bin" "${npm_args[@]}"); then
    mkdir -p "$(dirname "$PI_EXTRACTOR_READY_STAMP")"
    printf '%s\n' "$lock_hash" > "$PI_EXTRACTOR_READY_STAMP"
    echo "Pi Agent SDK 论文提取引擎已就绪（Node $("$node_bin" -v)）。"
  else
    echo "警告：Pi Agent SDK 依赖安装失败；你仍可运行工作台并在高级参数中切换为 LangChain 提取器。" >&2
  fi
}

SELECTED_PY=""
EXTRA_PYTHONPATH="$SCRIPT_DIR/src"

resolve_python() {
  # 1. Explicit user override
  if [[ -n "${CIPHER_AGENT_PYTHON:-}" ]]; then
    if [[ -x "$CIPHER_AGENT_PYTHON" ]]; then
      SELECTED_PY="$CIPHER_AGENT_PYTHON"
      if python_is_312 "$SELECTED_PY" && [[ -d "$AGENT_SITE" ]]; then
        EXTRA_PYTHONPATH="$SCRIPT_DIR/src:$AGENT_SITE${ROOT_SITE:+:$ROOT_SITE}"
      fi
      return 0
    fi
    echo "错误：CIPHER_AGENT_PYTHON 不可执行: $CIPHER_AGENT_PYTHON" >&2
    exit 1
  fi

  # 2. Host-native venv (.venv-host)
  if [[ -x "$HOST_VENV/bin/python" ]] && python_can_run_web "$HOST_VENV/bin/python"; then
    local saved_mode=""
    if [[ -f "$COMPUTE_MODE_FILE" ]]; then
      saved_mode="$(tr -d '[:space:]' < "$COMPUTE_MODE_FILE")"
    fi
    if [[ "$WITH_TORCH" -eq 0 ]] || [[ "$saved_mode" == "no-torch" && "$EXPLICIT_COMPUTE_MODE" -eq 0 ]] || python_has_torch "$HOST_VENV/bin/python"; then
      SELECTED_PY="$HOST_VENV/bin/python"
      return 0
    fi
    echo "检测到 $HOST_VENV 缺少 PyTorch，将自动补装（如不需要训练可加 --no-torch）..."
    setup_host_venv
    SELECTED_PY="$HOST_VENV/bin/python"
    return 0
  fi

  # 3. Container venv (.venv) when running inside container
  if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]] && python_can_run_web "$SCRIPT_DIR/.venv/bin/python"; then
    if [[ "$WITH_TORCH" -eq 0 ]] || python_has_torch "$SCRIPT_DIR/.venv/bin/python"; then
      SELECTED_PY="$SCRIPT_DIR/.venv/bin/python"
      return 0
    fi
  fi

  # 4. Optional zero-install host site-packages reuse (--reuse-site)
  if [[ "$REUSE_SITE" -eq 1 ]] && [[ -d "$AGENT_SITE" ]]; then
    local shared_pp="$SCRIPT_DIR/src:$AGENT_SITE"
    if [[ -d "$ROOT_SITE" ]]; then
      shared_pp="$shared_pp:$ROOT_SITE"
    fi
    local cand
    cand="$(find_host_python_ge_312 || true)"
    if [[ -n "$cand" ]] && python_is_312 "$cand" && python_can_run_web "$cand" "$shared_pp"; then
      SELECTED_PY="$cand"
      EXTRA_PYTHONPATH="$shared_pp"
      return 0
    fi
  fi

  # 5. Default on host: zero-environment automatic bootstrap into .venv-host
  echo "未检测到可用的本地虚拟环境，正在自动执行免环境一键安装（.venv-host）..."
  setup_host_venv
  SELECTED_PY="$HOST_VENV/bin/python"
  return 0
}

check_health() {
  local py="${SELECTED_PY:-}"
  if [[ -z "$py" ]]; then
    if [[ -x "$HOST_VENV/bin/python" ]]; then
      py="$HOST_VENV/bin/python"
    elif [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
      py="$SCRIPT_DIR/.venv/bin/python"
    else
      py="$(command -v python3 || true)"
    fi
  fi
  if [[ -n "$py" ]] && [[ -x "$py" ]]; then
    "$py" -B -c "
import sys, urllib.request
try:
    with urllib.request.urlopen('${URL}/api/v1/health', timeout=2) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
"
  elif command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 "${URL}/api/v1/health" >/dev/null 2>&1
  else
    return 1
  fi
}

try_open_browser() {
  if [[ "$OPEN_BROWSER" -ne 1 ]]; then
    return 0
  fi
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  elif command -v open >/dev/null 2>&1; then
    open "$URL" >/dev/null 2>&1 || true
  fi
}

if [[ "$MODE" == "status" ]]; then
  if [[ -f "$PID_FILE" ]]; then
    PID="$(cat "$PID_FILE")"
    if is_pid_running "$PID"; then
      if check_health; then
        echo "RUNNING (pid=$PID) -> $URL"
        exit 0
      fi
      echo "STARTING_OR_UNHEALTHY (pid=$PID) -> $URL (log: $LOG_FILE)"
      exit 1
    fi
    echo "STOPPED (stale pid file removed: $PID)"
    rm -f "$PID_FILE"
    exit 1
  fi
  echo "STOPPED"
  exit 1
fi

if [[ "$MODE" == "stop" ]]; then
  if [[ ! -f "$PID_FILE" ]]; then
    echo "未发现后台服务 PID 文件（$PID_FILE）。"
    exit 0
  fi
  PID="$(cat "$PID_FILE")"
  if is_pid_running "$PID"; then
    kill "$PID" 2>/dev/null || true
    for _ in $(seq 1 25); do
      if ! is_pid_running "$PID"; then
        break
      fi
      sleep 0.2
    done
    if is_pid_running "$PID"; then
      kill -9 "$PID" 2>/dev/null || true
    fi
    echo "已停止 Cipher Agent 工作台 (pid=$PID)。"
  else
    echo "进程 (pid=$PID) 已不在运行，清理残留 PID 文件。"
  fi
  rm -f "$PID_FILE"
  exit 0
fi

if [[ "$SWITCH_DEVICE" -eq 1 ]]; then
  if [[ ! -x "$HOST_VENV/bin/python" ]]; then
    setup_host_venv
  else
    prompt_compute_mode_if_needed
    uv_bin="$(find_or_install_uv || true)"
    install_or_switch_torch "$uv_bin"
    echo "已切换计算模式为: $(cat "$COMPUTE_MODE_FILE" 2>/dev/null || echo unknown)"
  fi
  exit 0
fi

if [[ "$SETUP_HOST" -eq 1 ]]; then
  setup_host_venv
  ensure_pi_extractor
  if [[ "$INSTALL_ONLY" -eq 1 ]]; then
    echo "免环境安装完成。可执行 ./start-web.sh 启动工作台。"
    exit 0
  fi
fi

resolve_python
ensure_pi_extractor

if [[ ! -f "$STATIC_INDEX" ]]; then
  echo "提示：未检测到前端构建产物 $STATIC_INDEX，仅启动 API 服务。" >&2
fi

mkdir -p "$ROOT_DIR"

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}"

CMD=(
  "$SELECTED_PY" -B -m cipher_agent web
  --root "$ROOT_DIR"
  --host "$HOST"
  --port "$PORT"
)
if [[ "$ALLOW_NON_LOCAL" -eq 1 ]]; then
  CMD+=(--allow-non-local)
fi

if [[ "$MODE" == "background" ]]; then
  if [[ -f "$PID_FILE" ]]; then
    OLD_PID="$(cat "$PID_FILE")"
    if is_pid_running "$OLD_PID"; then
      echo "后台服务已在运行 (pid=$OLD_PID) -> $URL"
      try_open_browser
      exit 0
    fi
    rm -f "$PID_FILE"
  fi
  nohup "${CMD[@]}" >"$LOG_FILE" 2>&1 &
  NEW_PID=$!
  echo "$NEW_PID" > "$PID_FILE"
  for _ in $(seq 1 60); do
    if ! is_pid_running "$NEW_PID"; then
      echo "启动失败，日志如下（$LOG_FILE）：" >&2
      tail -n 30 "$LOG_FILE" >&2 || true
      rm -f "$PID_FILE"
      exit 1
    fi
    if check_health; then
      echo "Cipher Agent 工作台已后台启动 (pid=$NEW_PID)"
      echo "使用解释器: $SELECTED_PY"
      echo "访问地址: $URL"
      echo "运行目录: $ROOT_DIR"
      echo "日志文件: $LOG_FILE"
      echo "停止命令: $SCRIPT_DIR/start-web.sh --stop"
      try_open_browser
      exit 0
    fi
    sleep 0.25
  done
  echo "等待健康检查超时（pid=$NEW_PID），请查看日志: $LOG_FILE" >&2
  exit 1
fi

echo "正在启动 Cipher Agent 工作台..."
echo "使用解释器: $SELECTED_PY"
echo "访问地址: $URL"
echo "运行目录: $ROOT_DIR"
echo "按 Ctrl+C 停止服务。"
if [[ "$OPEN_BROWSER" -eq 1 ]]; then
  (
    for _ in $(seq 1 40); do
      if check_health; then
        try_open_browser
        break
      fi
      sleep 0.25
    done
  ) &
fi
exec "${CMD[@]}"
