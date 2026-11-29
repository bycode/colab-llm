#!/usr/bin/env bash
# 在已挂载 Drive 的 Colab session 上跑服务 / 关闭 session（WSL）。
#
# 重要：colab exec -f 不能给脚本传 argv（kernel 的 sys.argv 仍是
# colab_kernel_launcher.py -f kernel.json）。开关只能走 --env。
#
# 用法见下方 usage()（./scripts/serve.sh -h）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/profile.sh"
COLAB_BIN="${COLAB_BIN:-colab}"
VERBOSE="${VERBOSE:-0}"
SERVE_CONNECT_RETRIES="${SERVE_CONNECT_RETRIES:-3}"

usage() {
  cat <<'EOF'
在已申请好的 Colab session 上启动 llama-server + Cloudflare 隧道，或关闭 session。

重要：colab exec -f 不能传 argv，开关由本脚本转成 SERVE_* 环境变量。

用法：
  ./scripts/serve.sh                              # 正式：session=grab-gpu
  ./scripts/serve.sh grab-gpu --chat
  ./scripts/serve.sh --test                       # CPU 冒烟：session=grab-cpu
  ./scripts/serve.sh --test-gpu                   # GPU 冒烟：session=grab-gpu-test
  ./scripts/serve.sh my-gpu --test-gpu            # 显式指定会话名
  ./scripts/serve.sh --profile profiles/t4-smoke.json
  ./scripts/serve.sh grab-gpu \
      --model-dir AtomicChat/Inkling-2-Mini-Uncensored-GGUF \
      --model-file Inkling-2-Mini-Q4_K_M.gguf
  ./scripts/serve.sh close                        # 关默认 grab-gpu
  ./scripts/serve.sh close grab-cpu
  ./scripts/serve.sh close grab-gpu-test
  ./scripts/serve.sh close all
  ./scripts/serve.sh close --profile profiles/t4-smoke.json

冒烟模式（test）配对：
  CPU 冒烟：
    ./scripts/apply.sh --cpu
    ./scripts/serve.sh --test [--no-monitor]
      → 0.5B、官方 CPU 预编译 llama-server、-ngl 0、默认本地对话 + 隧道

  GPU 冒烟：
    ./scripts/apply.sh --test-gpu
    ./scripts/serve.sh --test-gpu [--no-monitor]
      → 0.5B、官方 CUDA 预编译、-ngl 99、上下文 4096、默认对话 + 隧道

  正式：
    ./scripts/apply.sh
    ./scripts/serve.sh
      → 27B Q8、CUDA 预编译、-ngl 99、按显存设上下文

开关：
  --profile FILE      读取 JSON 配置；显式命令行参数优先
  --test              CPU 冒烟（SERVE_TEST=1）；勿与 --test-gpu 同用
  --test-gpu          GPU 冒烟（SERVE_TEST_GPU=1）；勿与 --test 同用
  --production        覆盖 profile 的冒烟模式，使用正式 GPU 模式
  --chat              启动后再做一次本地流式对话（--test / --test-gpu 已默认会聊）
  --no-monitor        隧道起来后退出 exec，不进保活循环
  --model-dir NAME    覆盖模型目录（org__repo 或 org/repo）
  --model-file NAME   覆盖 GGUF 全名；API alias 取自文件名
  --drive-mount PATH  Drive 挂载点，用于推导默认模型根目录
  --models-dir PATH   Drive 模型根目录
  --local-models PATH VM 本地模型目录
  -h, --help          显示本说明

关闭：
  close [NAME|all]    停掉 llama-server/cloudflared 后 colab stop（默认 grab-gpu）
EOF
  exit "${1:-0}"
}

log() { printf '[serve] %s\n' "$*"; }

# org/repo → org__repo（与 Drive 目录一致）
normalize_model_dir() {
  local d="${1%/}"
  d="${d//\//__}"
  printf '%s' "$d"
}

summarize_colab_error() {
  local raw="$1" msg=""
  msg=$(printf '%s\n' "$raw" | grep -E '^ColabRequestError:|^TooManyAssignmentsError:|^RuntimeError:|^Error:' | tail -n1 || true)
  if [[ -z "$msg" ]]; then
    msg=$(printf '%s\n' "$raw" | grep -E 'Service Unavailable|Connection was lost|403|401|404' | tail -n1 || true)
  fi
  [[ -z "$msg" ]] && msg="（无摘要；VERBOSE=1 看完整输出）"
  if echo "$raw$msg" | grep -qi 'Connection was lost'; then
    echo "与 Colab kernel 连接断开（Connection was lost）"
  else
    echo "$msg" | sed -E 's|https?://[^[:space:]]+|[url]|g'
  fi
}

wait_kernel_ready() {
  local name="$1" i out
  for i in 1 2 3 4 5 6; do
    out=$(
      "$COLAB_BIN" exec -s "$name" --timeout 60 <<'PY' 2>&1
print("PING_OK")
PY
    ) || true
    if printf '%s\n' "$out" | grep -q 'PING_OK'; then
      [[ "$i" -gt 1 ]] && log "kernel 已就绪"
      return 0
    fi
    log "kernel 未就绪（$(summarize_colab_error "$out")），${i}/6 等待 5s…"
    if [[ "$VERBOSE" == "1" ]]; then
      echo "$out" | sed 's/^/  /' >&2
    fi
    sleep 5
  done
  return 1
}

ensure_kernel() {
  local name="$1"
  if wait_kernel_ready "$name"; then
    return 0
  fi
  log "尝试 restart-kernel…"
  "$COLAB_BIN" restart-kernel -s "$name" >/dev/null 2>&1 || true
  sleep 5
  wait_kernel_ready "$name"
}

list_session_names() {
  # 行格式: [name] endpoint | Hardware: ...
  # 无名服务端残留显示为 [?]，跳过（colab stop -s 认不出）
  "$COLAB_BIN" sessions 2>/dev/null \
    | sed -n 's/^\[\([^]]*\)\].*/\1/p' \
    | grep -vx '?' \
    || true
}

close_one() {
  local name="$1"
  log "关闭 session: $name"
  # 尽量先停掉推理/隧道，再释放 VM（失败也继续 stop）
  "$COLAB_BIN" ssh -s "$name" -- bash -lc \
    'pkill -f llama-server || true; pkill -f cloudflared || true' \
    >/dev/null 2>&1 || true
  if "$COLAB_BIN" stop -s "$name"; then
    log "已关闭: $name"
  else
    log "关闭失败: $name" >&2
    return 1
  fi
}

cmd_close() {
  local target="${1:-grab-gpu}"
  local name failed=0

  if [[ "$target" == "all" || "$target" == "--all" ]]; then
    mapfile -t names < <(list_session_names)
    if [[ ${#names[@]} -eq 0 ]]; then
      log "没有可关闭的活跃 session"
      return 0
    fi
    log "将关闭 ${#names[@]} 个 session: ${names[*]}"
    for name in "${names[@]}"; do
      close_one "$name" || failed=1
    done
    return "$failed"
  fi

  close_one "$target"
}

cmd_serve() {
  local session="" mode="${PROFILE[mode]:-gpu}"
  local test_cpu=0 test_gpu=0 production=0
  local chat="${PROFILE[chat]:-0}" no_monitor="${PROFILE[no_monitor]:-0}"
  local model_dir model_file="${PROFILE[model_file]:-}"
  local drive_mount="${PROFILE[drive_mount]:-${DRIVE_MOUNT:-}}"
  local models_dir="${PROFILE[models_dir]:-${MODELS_DIR:-}}"
  local local_models="${PROFILE[local_models]:-${LOCAL_MODELS:-}}"
  model_dir="$(normalize_model_dir "${PROFILE[model_dir]:-}")"

  if [[ $# -gt 0 && "$1" != -* ]]; then
    session="$1"
    shift
  fi

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --test) test_cpu=1; shift ;;
      --test-gpu) test_gpu=1; shift ;;
      --production) production=1; shift ;;
      --chat) chat=1; shift ;;
      --no-monitor) no_monitor=1; shift ;;
      --model-dir)
        [[ $# -ge 2 ]] || { echo "--model-dir 需要参数" >&2; exit 1; }
        model_dir="$(normalize_model_dir "$2")"
        shift 2
        ;;
      --model-file)
        [[ $# -ge 2 ]] || { echo "--model-file 需要参数" >&2; exit 1; }
        model_file="$2"
        shift 2
        ;;
      --drive-mount|--models-dir|--local-models)
        [[ $# -ge 2 ]] || { echo "$1 需要路径" >&2; return 1; }
        case "$1" in
          --drive-mount) drive_mount="$2" ;;
          --models-dir) models_dir="$2" ;;
          --local-models) local_models="$2" ;;
        esac
        shift 2
        ;;
      -h|--help) usage 0 ;;
      *)
        echo "未知参数: $1" >&2
        usage 1
        ;;
    esac
  done

  if (( test_cpu + test_gpu + production > 1 )); then
    echo "不能同时使用 --test、--test-gpu 和 --production 中的多个选项" >&2
    return 1
  elif (( test_gpu )); then
    mode="test-gpu"
  elif (( test_cpu )); then
    mode="cpu"
  elif (( production )); then
    mode="gpu"
  fi
  session="${session:-${PROFILE[session]:-$(default_session_for_mode "$mode")}}"
  case "$mode" in
    cpu) test_cpu=1 ;;
    test-gpu) test_gpu=1 ;;
  esac

  if [[ -n "$model_file" && "$model_file" != *.gguf ]]; then
    echo "--model-file 须是 .gguf 全名，收到: $model_file" >&2
    exit 1
  fi
  # colab exec 的 --env 会留在 kernel 中，每次都覆盖全部服务参数。
  local env_args=(
    --env "SERVE_TEST=$test_cpu"
    --env "SERVE_TEST_GPU=$test_gpu"
    --env "SERVE_CHAT=$chat"
    --env "SERVE_NO_MONITOR=$no_monitor"
    --env "SERVE_MODEL_DIR=$model_dir"
    --env "SERVE_MODEL_FILE=$model_file"
    --env "SERVE_DRIVE_MOUNT=$drive_mount"
    --env "SERVE_MODELS_DIR=$models_dir"
    --env "SERVE_LOCAL_MODELS=$local_models"
  )

  log "session=$session mode=$mode"
  log "file=$ROOT/scripts/serve.py"

  if (( no_monitor )) || ! command -v python3 >/dev/null 2>&1; then
    run_server "$session" "${env_args[@]}"
  else
    run_server "$session" "${env_args[@]}" | python3 "$ROOT/scripts/serve_output.py" "$COLAB_BIN"
  fi
}

run_server() {
  local session="$1" attempt logf rc
  shift

  if ! ensure_kernel "$session"; then
    log "kernel 不可用。可手动："
    log "  colab sessions"
    log "  colab restart-kernel -s $session"
    log "  或重新 ./scripts/apply.sh …"
    exit 1
  fi

  attempt=1
  while [[ "$attempt" -le "$SERVE_CONNECT_RETRIES" ]]; do
    log "启动 serve.py（尝试 ${attempt}/${SERVE_CONNECT_RETRIES}）…"
    logf=$(mktemp)
    set +e
    # tee：正常跑时实时看日志；失败时用文件摘要，避免只剩巨型 Traceback
    "$COLAB_BIN" exec -s "$session" --timeout 0 \
      "$@" -f "$ROOT/scripts/serve.py" 2>&1 | tee "$logf"
    rc=${PIPESTATUS[0]}
    set -e

    if [[ "$rc" -eq 0 ]]; then
      rm -f "$logf"
      return 0
    fi

    if grep -qi 'Connection was lost' "$logf"; then
      log "连接断开（$(summarize_colab_error "$(cat "$logf")")）"
      if [[ "$attempt" -lt "$SERVE_CONNECT_RETRIES" ]]; then
        log "restart-kernel 后重试…"
        "$COLAB_BIN" restart-kernel -s "$session" >/dev/null 2>&1 || true
        sleep 5
        ensure_kernel "$session" || true
        attempt=$((attempt + 1))
        rm -f "$logf"
        continue
      fi
    fi

    log "serve 失败: $(summarize_colab_error "$(cat "$logf")")"
    if [[ "$VERBOSE" == "1" ]]; then
      # 完整输出已在 tee 里打过；verbose 时再提示
      log "完整日志见上方 tee 输出"
    else
      log "需要完整 Traceback 时：VERBOSE=1 ./scripts/serve.sh $session …"
    fi
    rm -f "$logf"
    exit "$rc"
  done

  log "多次连接失败，放弃。可试：colab restart-kernel -s $session 后再跑"
  exit 1
}

main() {
  load_profile "$@" || return 1
  set -- "${PROFILE_ARGS[@]}"
  case "${1:-}" in
    -h|--help) usage 0 ;;
    close)
      shift
      if [[ $# -gt 1 ]]; then
        echo "close 只接受一个会话名" >&2
        return 1
      fi
      case "${1:-}" in
        -h|--help) usage 0 ;;
        --all) cmd_close --all ;;
        -*) echo "未知参数: $1" >&2; return 1 ;;
        *) cmd_close "${1:-${PROFILE[session]:-$(default_session_for_mode "${PROFILE[mode]:-gpu}")}}" ;;
      esac
      ;;
    *)
      cmd_serve "$@"
      ;;
  esac
}

main "$@"
