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
HOST_VENV="$SCRIPT_DIR/.venv-host"

HOST="127.0.0.1"
PORT="8765"
ROOT_DIR="$SCRIPT_DIR/runs"
ALLOW_NON_LOCAL=0
MODE="foreground"
SETUP_HOST=0
WITH_TORCH=0

usage() {
  cat <<'EOF'
Cipher Agent 本地工作台一键启动脚本（兼容容器与宿主机）

用法:
  ./start-web.sh [选项]

选项:
  --port PORT         监听端口（默认: 8765）
  --host HOST         监听地址（默认: 127.0.0.1，仅允许回环地址）
  --root DIR          运行记录目录（默认: ./runs）
  --bg                后台启动并等待健康检查就绪
  --status            查看后台服务状态与健康检查
  --stop              停止通过 --bg 启动的后台服务
  --setup-host        在宿主机创建独立 .venv-host 并安装运行依赖
  --with-torch        配合 --setup-host 一并安装 torch（用于宿主机本地训练）
  --allow-non-local   显式允许非回环监听地址（谨慎使用）
  -h, --help          显示帮助信息

环境变量:
  CIPHER_AGENT_PYTHON 可手动指定宿主机 Python 解释器路径（优先使用）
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
    --setup-host)
      SETUP_HOST=1
      shift
      ;;
    --with-torch)
      WITH_TORCH=1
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

is_pid_running() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

python_is_312() {
  local py="$1"
  [[ -x "$py" ]] && "$py" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null
}

python_can_run_web() {
  local py="$1"
  local extra_pp="${2:-}"
  [[ -x "$py" ]] || return 1
  if [[ -n "$extra_pp" ]]; then
    PYTHONPATH="$extra_pp" "$py" -B -c 'import fastapi, uvicorn, pydantic, pypdf, matplotlib, langgraph' 2>/dev/null
  else
    "$py" -B -c 'import fastapi, uvicorn, pydantic, pypdf, matplotlib, langgraph' 2>/dev/null
  fi
}

setup_host_venv() {
  echo "正在宿主机初始化独立虚拟环境: $HOST_VENV"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$HOST_VENV"
    local pkgs=(
      "numpy>=2.0"
      "pydantic>=2.8"
      "langchain-core>=0.3"
      "langgraph>=0.2"
      "langgraph-checkpoint-sqlite>=2.0"
      "langchain-openai>=0.2"
      "pypdf>=5.0"
      "matplotlib>=3.9"
      "fastapi>=0.115"
      "uvicorn>=0.32"
      "python-multipart>=0.0.12"
    )
    if [[ "$WITH_TORCH" -eq 1 ]]; then
      pkgs+=("torch>=2.6")
    fi
    uv pip install --python "$HOST_VENV/bin/python" "${pkgs[@]}"
  else
    local base_py=""
    for cand in python3.12 python3; do
      if command -v "$cand" >/dev/null 2>&1; then
        base_py="$(command -v "$cand")"
        break
      fi
    done
    if [[ -z "$base_py" ]]; then
      echo "错误：宿主机未找到 uv 或 python3，无法自动创建虚拟环境。" >&2
      exit 1
    fi
    "$base_py" -m venv "$HOST_VENV"
    local pkgs=(
      "numpy>=2.0"
      "pydantic>=2.8"
      "langchain-core>=0.3"
      "langgraph>=0.2"
      "langgraph-checkpoint-sqlite>=2.0"
      "langchain-openai>=0.2"
      "pypdf>=5.0"
      "matplotlib>=3.9"
      "fastapi>=0.115"
      "uvicorn>=0.32"
      "python-multipart>=0.0.12"
    )
    if [[ "$WITH_TORCH" -eq 1 ]]; then
      pkgs+=("torch>=2.6")
    fi
    "$HOST_VENV/bin/pip" install "${pkgs[@]}"
  fi
  echo "宿主机环境初始化完成: $HOST_VENV/bin/python"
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
  if [[ -x "$HOST_VENV/bin/python" ]]; then
    SELECTED_PY="$HOST_VENV/bin/python"
    return 0
  fi

  # 3. Container venv (.venv) when running inside container
  if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    SELECTED_PY="$SCRIPT_DIR/.venv/bin/python"
    return 0
  fi

  # 4. Zero-install host reuse: find any host Python 3.12 and reuse existing 3.12 site-packages
  if [[ -d "$AGENT_SITE" ]]; then
    local shared_pp="$SCRIPT_DIR/src:$AGENT_SITE"
    if [[ -d "$ROOT_SITE" ]]; then
      shared_pp="$shared_pp:$ROOT_SITE"
    fi
    local candidates=()
    if command -v python3.12 >/dev/null 2>&1; then
      candidates+=("$(command -v python3.12)")
    fi
    if command -v python3 >/dev/null 2>&1; then
      candidates+=("$(command -v python3)")
    fi
    for p in \
      "$HOME"/.local/share/uv/python/cpython-3.12*/bin/python3.12 \
      "$HOME"/miniconda3/bin/python \
      "$HOME"/miniconda3/envs/*/bin/python \
      "$HOME"/anaconda3/bin/python \
      "$HOME"/anaconda3/envs/*/bin/python \
      "$HOME"/mambaforge/envs/*/bin/python \
      /usr/bin/python3.12 \
      /usr/local/bin/python3.12; do
      [[ -x "$p" ]] && candidates+=("$p")
    done
    local cand
    for cand in "${candidates[@]}"; do
      if python_is_312 "$cand" && python_can_run_web "$cand" "$shared_pp"; then
        SELECTED_PY="$cand"
        EXTRA_PYTHONPATH="$shared_pp"
        return 0
      fi
    done
  fi

  return 1
}

check_health() {
  local py="${SELECTED_PY:-}"
  if [[ -z "$py" ]]; then
    py="$(command -v python3 || true)"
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

if [[ "$SETUP_HOST" -eq 1 ]]; then
  setup_host_venv
fi

if ! resolve_python; then
  cat >&2 <<EOF
错误：当前宿主机无法直接使用容器内创建的 .venv（其 python 软链指向容器内部 /home/node/...），且未在宿主机自动探测到可直接复用的 Python 3.12。

请选择以下任一方式在宿主机一键运行：
  1) 自动初始化宿主机虚拟环境并启动（推荐，约 30 秒，不改容器 .venv）：
     $SCRIPT_DIR/start-web.sh --setup-host
     （如需在宿主机直接跑 GPU 训练，请加 --with-torch）
  2) 若宿主机已有 Python 3.12（如 conda 环境），直接指定解释器零安装启动：
     CIPHER_AGENT_PYTHON=/path/to/python3.12 $SCRIPT_DIR/start-web.sh
EOF
  exit 1
fi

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
exec "${CMD[@]}"
