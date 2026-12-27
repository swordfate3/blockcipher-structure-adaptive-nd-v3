#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
VENV_PY="$SCRIPT_DIR/.venv/bin/python"
STATIC_INDEX="$SCRIPT_DIR/src/cipher_agent/web/static/index.html"

HOST="127.0.0.1"
PORT="8765"
ROOT_DIR="$SCRIPT_DIR/runs"
ALLOW_NON_LOCAL=0
MODE="foreground"

usage() {
  cat <<'EOF'
Cipher Agent 本地工作台一键启动脚本

用法:
  ./start-web.sh [选项]

选项:
  --port PORT         监听端口（默认: 8765）
  --host HOST         监听地址（默认: 127.0.0.1，仅允许回环地址）
  --root DIR          运行记录目录（默认: ./runs）
  --bg                后台启动并等待健康检查就绪
  --status            查看后台服务状态与健康检查
  --stop              停止通过 --bg 启动的后台服务
  --allow-non-local   显式允许非回环监听地址（谨慎使用）
  -h, --help          显示帮助信息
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

check_health() {
  "$VENV_PY" -B -c "
import sys, urllib.request
try:
    with urllib.request.urlopen('${URL}/api/v1/health', timeout=2) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
"
}

if [[ "$MODE" == "status" ]]; then
  if [[ -f "$PID_FILE" ]]; then
    PID="$(cat "$PID_FILE")"
    if is_pid_running "$PID"; then
      if [[ -x "$VENV_PY" ]] && check_health; then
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

if [[ ! -x "$VENV_PY" ]]; then
  echo "错误：未找到独立虚拟环境 Python: $VENV_PY" >&2
  exit 1
fi

if [[ ! -f "$STATIC_INDEX" ]]; then
  echo "提示：未检测到前端构建产物 $STATIC_INDEX，仅启动 API 服务。" >&2
fi

mkdir -p "$ROOT_DIR"

export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

CMD=(
  "$VENV_PY" -B -m cipher_agent web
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
echo "访问地址: $URL"
echo "运行目录: $ROOT_DIR"
echo "按 Ctrl+C 停止服务。"
exec "${CMD[@]}"
