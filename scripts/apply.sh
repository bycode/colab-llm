#!/usr/bin/env bash
# 在 WSL 里用官方 google-colab-cli 循环抢指定 GPU。
# 没抢到 / 实际型号或显存不达标 → stop 清 session → 随机等 1–3 分钟再抢。
# 抢到后：挂载 Drive → 立刻把模型 rsync 到 VM 本地盘 → ntfy 通知。
#
# 用法：
#   ./scripts/apply.sh                     # 默认 G4 / 90GB，并拷 27B Q8
#   ./scripts/apply.sh --gpu A100 --high-mem --min-vram 40
#   ./scripts/apply.sh --cpu               # CPU + 默认拷 0.5B（给 serve --test）
#   ./scripts/apply.sh --test-gpu          # 最低档 T4 + 0.5B（给 serve --test-gpu）
#   ./scripts/apply.sh --no-copy           # 只抢机器，不拷模型
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/profile.sh"
load_profile "$@" || exit 1
set -- "${PROFILE_ARGS[@]}"

GPU="${PROFILE[gpu]:-G4}"
GPU_SET=0
CPU_ONLY=0
TEST_GPU=0
MIN_VRAM_GB="${PROFILE[min_vram]:-90}"
MIN_VRAM_SET=0
HIGH_MEM="${PROFILE[high_mem]:-0}"
SESSION="${PROFILE[session]:-grab-gpu}"
SESSION_SET=0
MAX_TRIES="${PROFILE[max_tries]:-0}"  # 0 = 无限
WAIT_MIN=60
WAIT_MAX=180
DO_COPY=$((1 - ${PROFILE[no_copy]:-0}))
# 相对 MODELS_DIR 的子目录 / 文件名；可用 --model-dir / --model-file 覆盖
MODEL_SUBDIR="${PROFILE[model_dir]:-}"
MODEL_FILE="${PROFILE[model_file]:-}"
DRIVE_MOUNT="${PROFILE[drive_mount]:-${DRIVE_MOUNT:-/content/drive}}"
MODELS_DIR="${PROFILE[models_dir]:-${MODELS_DIR:-}}"
LOCAL_MODELS="${PROFILE[local_models]:-${LOCAL_MODELS:-/content/models}}"
read_dotenv_var() {
  local key="$1" file="$ROOT/.env" line val
  [[ -f "$file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" == "${key}="* ]] || continue
    val="${line#*=}"
    val="${val#\"}"
    val="${val%\"}"
    val="${val#\'}"
    val="${val%\'}"
    printf '%s' "$val"
    return 0
  done < "$file"
}

if [[ ! -v NTFY_URL ]]; then
  NTFY_URL="$(read_dotenv_var NTFY_URL)"
fi
COLAB_BIN="${COLAB_BIN:-colab}"
VERBOSE="${VERBOSE:-0}"   # 1 或 --verbose：打印 colab 完整 Traceback
FAIL_NOTIFY_EVERY="${FAIL_NOTIFY_EVERY:-5}"  # 每 N 次失败发一次 ntfy；0=关闭
DRIVE_FAIL_REASON=""

[[ -v 'PROFILE[gpu]' ]] && GPU_SET=1
[[ -v 'PROFILE[min_vram]' ]] && MIN_VRAM_SET=1
[[ -v 'PROFILE[session]' ]] && SESSION_SET=1
case "${PROFILE[mode]:-gpu}" in
  cpu) CPU_ONLY=1 ;;
  test-gpu) TEST_GPU=1 ;;
esac

# 与 serve.py 默认保持一致
PROD_SUBDIR="JonathanColetti__Qwen3.8-27B-Uncensored-GGUF"
PROD_FILE="Qwen3.8-27B-Uncensored-Q8_0.gguf"
TEST_SUBDIR="bartowski__Qwen2.5-0.5B-Instruct-GGUF"
TEST_FILE="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"

usage() {
  cat <<'EOF'
在 WSL 里用官方 google-colab-cli 循环申请 Colab GPU / CPU。
没抢到 / 实际型号或显存不达标 → stop 清 session → 随机等 1–3 分钟再抢。
抢到后：挂载 Drive → 立刻同步模型到 /content/models → ntfy 通知。

用法：
  ./scripts/apply.sh                              # 正式：G4 / ≥90GB，拷 27B Q8
  ./scripts/apply.sh --gpu A100 --high-mem --min-vram 40
  ./scripts/apply.sh --cpu                        # CPU 冒烟（配 serve --test）
  ./scripts/apply.sh --test-gpu                   # GPU 冒烟：T4（配 serve --test-gpu）
  ./scripts/apply.sh --no-copy
  ./scripts/apply.sh --model-dir org/repo --model-file name.gguf
  ./scripts/apply.sh --profile profiles/t4-smoke.json

冒烟模式（test）配对：
  CPU 冒烟（不耗 GPU）：
    ./scripts/apply.sh --cpu
    ./scripts/serve.sh grab-cpu --test
    ./scripts/serve.sh close grab-cpu
      → session=grab-cpu，默认拷 0.5B Q4_K_M；serve 用 CPU 预编译、-ngl 0

  GPU 冒烟（最低档卡，验证 CUDA 链路）：
    ./scripts/apply.sh --test-gpu
    ./scripts/serve.sh grab-gpu-test --test-gpu
    ./scripts/serve.sh close grab-gpu-test
      → 默认 T4、≥14GB、session=grab-gpu-test，拷 0.5B；
        serve 用 CUDA 预编译、-ngl 99、上下文 4096
      → 可用 --gpu L4 / --min-vram / -s 覆盖默认

选项：
  --profile FILE      读取 JSON 配置；显式命令行参数优先
  --gpu NAME          T4|L4|G4|A100|H100（默认 G4；--test-gpu 时默认 T4）
  --cpu               CPU 冒烟：申请 CPU 运行时；默认 session=grab-cpu、拷 0.5B
  --test-gpu          GPU 冒烟：默认 T4、≥14GB、session=grab-gpu-test、拷 0.5B
  --min-vram GB       最低显存 GB（默认 90；--test-gpu 默认 14；--cpu 时忽略）
  --high-mem          申请高内存机型
  -s, --session NAME  session 名（默认 grab-gpu / --cpu→grab-cpu / --test-gpu→grab-gpu-test）
  --max-tries N       最大尝试次数，0=无限（默认 0）
  --wait-min SEC      重试最短等待（默认 60）
  --wait-max SEC      重试最长等待（默认 180）
  --drive-mount PATH  Drive 挂载点（默认 /content/drive）
  --models-dir PATH   Drive 模型根目录（默认 /content/drive/MyDrive/models）
  --local-models PATH VM 本地模型目录（默认 /content/models）
  --no-copy           抢到后不复制模型（默认会拷）
  --model-dir NAME    models 下子目录：org__repo 或 org/repo（/→__）
  --model-file NAME   GGUF 全文件名（须以 .gguf 结尾）
  --ntfy URL          通知地址（未指定时读环境变量或 .env 的 NTFY_URL；留空跳过）
  --fail-notify-every N  每 N 次申请失败发一次 ntfy（默认 5；0=关闭）
  --verbose           申请失败时打印 colab 完整 Traceback（默认只打摘要）
  -h, --help          显示本说明
EOF
  exit "${1:-0}"
}

# Drive 上目录两种写法统一成 org__repo
normalize_model_dir() {
  local d="${1%/}"
  d="${d//\//__}"
  printf '%s' "$d"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="${2^^}"; GPU_SET=1; CPU_ONLY=0; shift 2 ;;
    --cpu) CPU_ONLY=1; TEST_GPU=0; shift ;;
    --test-gpu) TEST_GPU=1; CPU_ONLY=0; shift ;;
    --min-vram) MIN_VRAM_GB="$2"; MIN_VRAM_SET=1; shift 2 ;;
    --high-mem) HIGH_MEM=1; shift ;;
    -s|--session) SESSION="$2"; SESSION_SET=1; shift 2 ;;
    --max-tries) MAX_TRIES="$2"; shift 2 ;;
    --wait-min) WAIT_MIN="$2"; shift 2 ;;
    --wait-max) WAIT_MAX="$2"; shift 2 ;;
    --drive-mount) DRIVE_MOUNT="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --local-models) LOCAL_MODELS="$2"; shift 2 ;;
    --no-copy) DO_COPY=0; shift ;;
    --model-dir) MODEL_SUBDIR="$2"; shift 2 ;;
    --model-file) MODEL_FILE="$2"; shift 2 ;;
    --ntfy) NTFY_URL="$2"; shift 2 ;;
    --fail-notify-every) FAIL_NOTIFY_EVERY="$2"; shift 2 ;;
    --verbose|-v) VERBOSE=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "未知参数: $1" >&2; usage 1 ;;
  esac
done
MODELS_DIR="${MODELS_DIR:-${DRIVE_MOUNT%/}/MyDrive/models}"

# --test-gpu：默认最低档 T4 + 14GB + grab-gpu-test（可被显式 --gpu/--min-vram/-s 覆盖）
if [[ "$TEST_GPU" -eq 1 ]]; then
  [[ "$GPU_SET" -eq 0 ]] && GPU="T4"
  [[ "$MIN_VRAM_SET" -eq 0 ]] && MIN_VRAM_GB=14
  [[ "$SESSION_SET" -eq 0 ]] && SESSION="grab-gpu-test"
fi

# 未显式指定时按模式选默认模型（CPU / test-gpu → 0.5B；正式 → 27B）
USE_TEST_MODEL=0
if [[ "$CPU_ONLY" -eq 1 || "$TEST_GPU" -eq 1 ]]; then
  USE_TEST_MODEL=1
fi
if [[ -z "$MODEL_SUBDIR" ]]; then
  if [[ "$USE_TEST_MODEL" -eq 1 ]]; then MODEL_SUBDIR="$TEST_SUBDIR"; else MODEL_SUBDIR="$PROD_SUBDIR"; fi
fi
if [[ -z "$MODEL_FILE" ]]; then
  if [[ "$USE_TEST_MODEL" -eq 1 ]]; then MODEL_FILE="$TEST_FILE"; else MODEL_FILE="$PROD_FILE"; fi
fi
MODEL_SUBDIR="$(normalize_model_dir "$MODEL_SUBDIR")"
if [[ "$MODEL_FILE" != *.gguf ]]; then
  echo "--model-file 须是 .gguf 全名，收到: $MODEL_FILE" >&2
  exit 1
fi

if [[ "$CPU_ONLY" -eq 1 ]]; then
  GPU="CPU"
  [[ "$SESSION_SET" -eq 0 ]] && SESSION="grab-cpu"
else
  case "$GPU" in
    T4|L4|G4|A100|H100) ;;
    *) echo "不支持的 --gpu: $GPU（可选 T4 L4 G4 A100 H100）" >&2; exit 1 ;;
  esac
fi

if ! command -v "$COLAB_BIN" >/dev/null 2>&1; then
  echo "找不到 colab CLI。先在 WSL 安装: uv tool install google-colab-cli" >&2
  exit 1
fi

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

log_command() {
  local label="$1" preview
  shift
  printf -v preview '%q ' "$@"
  log "${label}${preview% }"
}

log_serve_command() {
  local args=(./scripts/serve.sh "$SESSION")
  if [[ -n "$PROFILE_FILE" ]]; then
    args+=(--profile "$PROFILE_FILE" --drive-mount "$DRIVE_MOUNT" --models-dir "$MODELS_DIR"
      --local-models "$LOCAL_MODELS" --model-dir "$MODEL_SUBDIR" --model-file "$MODEL_FILE")
  fi
  if [[ "$TEST_GPU" -eq 1 ]]; then
    args+=(--test-gpu)
  elif [[ "$CPU_ONLY" -eq 1 ]]; then
    args+=(--test)
  elif [[ -n "$PROFILE_FILE" ]]; then
    args+=(--production)
  fi
  log_command "继续: " "${args[@]}"
}

# 把 colab CLI 的长 Traceback 收成一行人话
summarize_colab_error() {
  local raw="$1"
  local msg=""

  # 常见：ColabRequestError: Failed to issue request POST ...: Service Unavailable
  msg=$(printf '%s\n' "$raw" | grep -E '^ColabRequestError:|^TooManyAssignmentsError:|^RuntimeError:|^Error:' | tail -n1 || true)
  if [[ -z "$msg" ]]; then
    msg=$(printf '%s\n' "$raw" | grep -E 'Service Unavailable|Too Many|RESOURCE_EXHAUSTED|403|401|404|Quota|unavailable' | tail -n1 || true)
  fi
  if [[ -z "$msg" ]]; then
    msg=$(printf '%s\n' "$raw" | grep -vE '^[[:space:]]*│|^[[:space:]]*\||^[[:space:]]*$|^[[:space:]]*File |^[[:space:]]*res = |Traceback|typer\.|^[[:space:]]*url = ' | tail -n3 | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g')
  fi
  [[ -z "$msg" ]] && msg="（无摘要，加 --verbose 看完整输出）"

  # 提炼常见原因
  if echo "$raw$msg" | grep -qi 'Connection was lost'; then
    echo "与 Colab kernel 连接断开（Connection was lost），稍后重试即可"
  elif echo "$msg" | grep -qi 'Service Unavailable'; then
    echo "Colab 返回 503 Service Unavailable（${GPU} 暂无空位或后端忙）"
  elif echo "$msg" | grep -qi 'Too Many'; then
    echo "账号并发 session 过多（TooManyAssignments），先 close/stop 再建"
  elif echo "$msg" | grep -qiE '401|Unauthorized|credentials'; then
    echo "认证失败（401）：重新 colab sessions / gcloud ADC 登录"
  elif echo "$msg" | grep -qiE '403|Forbidden'; then
    echo "无权限（403）：当前账号可能没有 ${GPU} 配额"
  else
    # 去掉超长 URL，只留原因尾部
    echo "$msg" | sed -E 's|https?://[^[:space:]]+|[url]|g' | sed -E 's/^ColabRequestError: Failed to issue request [^:]+: //'
  fi
}

# 抢到后 kernel 偶发未就绪：轻量 ping + 短暂等待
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

cleanup_session() {
  local name="$1"
  "$COLAB_BIN" stop -s "$name" >/dev/null 2>&1 || true
}

# 从 nvidia-smi / 设备名判断是否匹配目标型号
gpu_name_matches() {
  local name_lc
  name_lc=$(echo "$1" | tr '[:upper:]' '[:lower:]')
  case "$GPU" in
    T4)  [[ "$name_lc" == *t4* ]] ;;
    L4)  [[ "$name_lc" == *l4* && "$name_lc" != *blackwell* ]] ;;
    G4)  [[ "$name_lc" == *g4* || "$name_lc" == *rtx*pro*6000* || "$name_lc" == *blackwell* ]] ;;
    A100) [[ "$name_lc" == *a100* ]] ;;
    H100) [[ "$name_lc" == *h100* ]] ;;
    *) return 1 ;;
  esac
}

probe_gpu() {
  local name="$1"
  # 单行 CSV: name, memory.total (MiB)
  "$COLAB_BIN" exec -s "$name" <<'PY' 2>/dev/null || true
import subprocess, sys
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.DEVNULL,
    ).strip().splitlines()[0]
    print("PROBE|" + out)
except Exception as e:
    print("PROBE_ERR|" + str(e), file=sys.stderr)
    sys.exit(1)
PY
}

probe_cpu() {
  local name="$1"
  "$COLAB_BIN" exec -s "$name" <<'PY' 2>/dev/null || true
import os, platform
print(f"PROBE|CPU, {os.cpu_count() or 0} cores, {platform.machine()}")
PY
}

show_nvidia_smi() {
  local name="$1" i out
  log "nvidia-smi："
  for i in 1 2 3; do
    out=$(
      "$COLAB_BIN" exec -s "$name" --timeout 120 <<'PY' 2>&1
import subprocess
print(subprocess.check_output(["nvidia-smi"], text=True), end="")
PY
    ) || true
    if printf '%s\n' "$out" | grep -qE 'NVIDIA-SMI|CUDA Version|GeForce|A100|H100|T4|L4|RTX'; then
      # 只打印 nvidia-smi 表格，丢掉可能夹杂的 colab 噪音行
      printf '%s\n' "$out" | grep -vE '^\[colab\]|Traceback|RuntimeError|Connection was lost|^[[:space:]]*│|^[[:space:]]*File ' || printf '%s\n' "$out"
      return 0
    fi
    log "nvidia-smi 回显失败（$(summarize_colab_error "$out")），${i}/3 重试…"
    if [[ "$VERBOSE" == "1" ]]; then
      echo "$out" | sed 's/^/  /' >&2
    fi
    sleep 3
  done
  log "nvidia-smi 回显仍失败（不影响继续挂载/拷贝，可稍后 colab exec -s ${name} 再看）"
  return 1
}

watch_drive_auth() {
  local name="$1" line notified=0
  while IFS= read -r line; do
    if [[ "$notified" -eq 0 && "$line" == *'REQUIRED: Google Drive Authorization needed'* ]]; then
      notified=1
      local body="session=${name}
reason=drive_auth_required
action=打开 WSL 终端中 colab drivemount 输出的 Google 授权链接，完成后回到终端按 Enter
time=$(date '+%F %T')"
      notify_stage "需要 Drive 授权" "key,warning" "high" "$body"
    fi
  done
}

mount_drive_and_prepare_models() {
  local name="$1" out i mount_status=0 mount_timeout=600 mount_ready prepared_models
  DRIVE_FAIL_REASON=""
  log "挂载 Google Drive → ${DRIVE_MOUNT}（如需授权，使用 CLI 打印的链接，完成后按 Enter）…"
  # 保持终端输入可用，并实时透传 CLI 输出，包括没有换行的回车提示。
  out=$(timeout --foreground "$mount_timeout" "$COLAB_BIN" drivemount -s "$name" "$DRIVE_MOUNT" 2>&1 \
    | tee >(cat >&2) >(watch_drive_auth "$name" >&2)) || mount_status=$?
  if [[ "$mount_status" -eq 124 ]]; then
    log "Drive 挂载命令超时（${mount_timeout}s）"
    DRIVE_FAIL_REASON="drivemount_timeout"
    return 1
  fi
  # 部分 CLI 版本在凭据传递失败后仍会返回 0。
  if [[ "$mount_status" -ne 0 ]] || grep -qiE 'Error propagating:|Drive credentials could not be propagated|TimeoutError' <<<"$out"; then
    log "Drive 挂载异常（CLI 退出码 ${mount_status}），详情见上方输出。"
    DRIVE_FAIL_REASON="drivemount_error"
    return 1
  fi

  # 挂载命令结束后，再确认 Drive 目录就绪。
  mount_ready=0
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
    out=$(
      "$COLAB_BIN" exec -s "$name" --timeout 60 \
        --env "DRIVE_MOUNT=${DRIVE_MOUNT}" <<'PY' 2>&1
import os
from pathlib import Path
mount = Path(os.environ["DRIVE_MOUNT"])
if mount.is_dir():
    if (mount / "MyDrive").is_dir() or (mount / "My Drive").is_dir():
        print("MOUNT_READY|1")
    else:
        print("MOUNT_READY|0")
else:
    print("MOUNT_READY|0")
PY
    ) || true
    if printf '%s\n' "$out" | grep -q 'MOUNT_READY|1'; then
      mount_ready=1
      break
    fi
    log "等待 Drive 挂载就绪（${i}/12）…"
    sleep 5
  done
  if [[ "$mount_ready" -ne 1 ]]; then
    log "Drive 挂载点仍未就绪。"
    DRIVE_FAIL_REASON="drive_mount_not_ready"
    return 1
  fi

  log "确保模型目录: ${MODELS_DIR}"
  for i in 1 2 3; do
    out=$(
      "$COLAB_BIN" exec -s "$name" --timeout 120 \
        --env "DRIVE_MOUNT=${DRIVE_MOUNT}" \
        --env "MODELS_DIR=${MODELS_DIR}" <<'PY' 2>&1
import os
from pathlib import Path

mount = Path(os.environ["DRIVE_MOUNT"])
models = Path(os.environ["MODELS_DIR"])
mydrive = mount / "MyDrive"
alternate = mount / "My Drive"
if models.is_relative_to(mydrive) and not mydrive.is_dir() and alternate.is_dir():
    models = alternate / models.relative_to(mydrive)
if not mount.is_dir():
    raise SystemExit(f"mount missing: {mount}")
models.mkdir(parents=True, exist_ok=True)
print(f"MOUNT_OK|{mount}")
print(f"MODELS_OK|{models}")
print(f"MODELS_LIST|{', '.join(sorted(p.name for p in models.iterdir())[:20])}")
PY
    ) || true
    prepared_models=$(printf '%s\n' "$out" | sed -n 's/^MODELS_OK|//p' | tail -n1)
    if [[ -n "$prepared_models" ]]; then
      MODELS_DIR="$prepared_models"
      printf '%s\n' "$out" | grep -E '^(MOUNT_OK|MODELS_OK|MODELS_LIST)\|' | sed 's/^/  /'
      return 0
    fi
    log "创建/检查 models 失败（$(summarize_colab_error "$out")），${i}/3 重试…"
    if [[ "$VERBOSE" == "1" ]]; then
      echo "$out" | sed 's/^/  /' >&2
    fi
    sleep 5
  done
  DRIVE_FAIL_REASON="models_dir_check_failed"
  return 1
}

# 抢到并挂载后立刻拷：Drive → VM 本地盘（serve 里已有则跳过）
# 用 tee 实时刷进度（不能包在 $() 里，否则要拷完才看见）
copy_model_to_local() {
  local name="$1"
  local src="${MODELS_DIR}/${MODEL_SUBDIR}/${MODEL_FILE}"
  local dst_dir="${LOCAL_MODELS}"
  local dst="${dst_dir}/${MODEL_FILE}"
  local i logf

  log "复制模型到本机盘：${src} → ${dst}"
  logf=$(mktemp)
  for i in 1 2 3; do
    : >"$logf"
    set +e
    "$COLAB_BIN" exec -s "$name" --timeout 0 \
      --env "SRC=${src}" \
      --env "DST_DIR=${dst_dir}" \
      --env "DST=${dst}" <<'PY' 2>&1 | tee -a "$logf"
import os, subprocess
from pathlib import Path

src = Path(os.environ["SRC"])
dst_dir = Path(os.environ["DST_DIR"])
dst = Path(os.environ["DST"])
if not src.is_file():
    raise SystemExit(f"Drive 上找不到模型: {src}")
dst_dir.mkdir(parents=True, exist_ok=True)
if dst.is_file() and dst.stat().st_size == src.stat().st_size:
    print(f"SKIP|{dst}（同尺寸，跳过复制）", flush=True)
else:
    total = src.stat().st_size
    gb = 1024 ** 3
    print(f"COPY_START|{src.name}  {total / gb:.2f} GB", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".partial")
    chunk = 16 * 1024 * 1024
    # 约每 5% 或至少每 256MB 打一行（websocket 上 \r 进度条不可靠）
    report_every = max(total // 20, 256 * 1024 * 1024)
    copied = 0
    last = 0
    with open(src, "rb") as fsrc, open(tmp, "wb") as fdst:
        while True:
            buf = fsrc.read(chunk)
            if not buf:
                break
            fdst.write(buf)
            copied += len(buf)
            if copied - last >= report_every or copied >= total:
                last = copied
                pct = 100.0 * copied / total if total else 100.0
                print(
                    f"COPY_PROGRESS| {pct:5.1f}%  {copied / gb:.2f}/{total / gb:.2f} GB",
                    flush=True,
                )
    tmp.replace(dst)
    if dst.stat().st_size != total:
        raise SystemExit(f"复制后尺寸不一致: dst={dst.stat().st_size} src={total}")
    print(f"COPY_OK|{dst}（{total / gb:.2f} GB）", flush=True)
subprocess.run(["ls", "-lh", str(dst)], check=False)
PY
    set -e

    if grep -qE '^(SKIP|COPY_OK)\|' "$logf"; then
      rm -f "$logf"
      return 0
    fi
    if grep -q 'Drive 上找不到模型' "$logf"; then
      log "模型复制失败: Drive 上找不到 ${src}"
      rm -f "$logf"
      return 1
    fi
    # 把夹杂的 Traceback 收成一行
    log "模型复制中断（$(summarize_colab_error "$(cat "$logf")")），${i}/3 重试…"
    if [[ "$VERBOSE" == "1" ]]; then
      grep -E 'Traceback|Error|Connection' "$logf" | sed 's/^/  /' >&2 || true
    fi
    sleep 5
  done
  rm -f "$logf"
  log "模型复制失败（session 仍保留；可稍后手动拷或再跑 serve）"
  return 1
}

notify_success() {
  local hw_name="$1" vram_gb="$2" attempt="$3" drive_ok="$4" copy_ok="$5"
  local title="Colab ${GPU} 抢到了"
  local body="session=${SESSION}
hardware=${hw_name}
vram=${vram_gb}GB
attempt=${attempt}
drive=${DRIVE_MOUNT} (${drive_ok})
copy=${copy_ok}
model=${MODEL_SUBDIR}/${MODEL_FILE}
models=${MODELS_DIR}
time=$(date '+%F %T')"
  if [[ -z "$NTFY_URL" ]]; then
    log "未配置 NTFY_URL，跳过通知"
    return 0
  fi
  if curl -fsS -X POST "$NTFY_URL" \
      -H "Title: ${title}" \
      -H "Priority: high" \
      -H "Tags: white_check_mark,computer" \
      -d "$body" >/dev/null; then
    log "已通知 ntfy: ${title}"
  else
    log "ntfy 发送失败（不影响已抢到的 session）"
  fi
}

notify_stage() {
  local title="$1" tags="$2" priority="$3" body="$4"
  if [[ -z "$NTFY_URL" ]]; then
    log "未配置 NTFY_URL，跳过通知"
    return 0
  fi
  if curl -fsS -X POST "$NTFY_URL" \
      -H "Title: ${title}" \
      -H "Priority: ${priority}" \
      -H "Tags: ${tags}" \
      -d "$body" >/dev/null; then
    log "已通知 ntfy: ${title}"
  else
    log "ntfy 发送失败（${title}）"
  fi
}

notify_gpu_acquired() {
  local hw_name="$1" vram_gb="$2" attempt="$3"
  local mode="GPU"
  [[ "$CPU_ONLY" -eq 1 ]] && mode="CPU"
  local title="Colab 申请成功（${mode}）"
  local body="session=${SESSION}
target=${GPU}
hardware=${hw_name}
vram=${vram_gb}GB
attempt=${attempt}
time=$(date '+%F %T')"
  notify_stage "$title" "zap,computer" "high" "$body"
}

notify_sync_result() {
  local status="$1" reason="$2"
  local title tags pri
  if [[ "$status" == "ok" ]]; then
    title="模型同步成功"
    tags="package,white_check_mark"
    pri="default"
  elif [[ "$status" == "skipped" ]]; then
    title="模型同步已跳过"
    tags="package,information_source"
    pri="default"
  else
    title="模型同步失败"
    tags="package,x,warning"
    pri="high"
  fi
  local body="session=${SESSION}
status=${status}
model=${MODEL_SUBDIR}/${MODEL_FILE}
dst=${LOCAL_MODELS}/${MODEL_FILE}
reason=${reason}
time=$(date '+%F %T')"
  notify_stage "$title" "$tags" "$pri" "$body"
}

notify_failure_progress() {
  local attempt="$1" reason="$2"
  local title="Colab ${GPU} 已失败 ${attempt} 次"
  local body="session=${SESSION}
target=${GPU} min_vram>=${MIN_VRAM_GB}GB
attempt=${attempt}
reason=${reason}
time=$(date '+%F %T')
仍在重试…"
  if [[ -z "$NTFY_URL" ]]; then
    return 0
  fi
  if curl -fsS -X POST "$NTFY_URL" \
      -H "Title: ${title}" \
      -H "Priority: default" \
      -H "Tags: warning,hourglass" \
      -d "$body" >/dev/null; then
    log "已通知 ntfy（第 ${attempt} 次失败进度）"
  else
    log "ntfy 进度通知发送失败（忽略）"
  fi
}

# 失败收尾：必要时发 ntfy → 等待 → continue 由调用方做
on_attempt_failed() {
  local reason="$1"
  if [[ "$FAIL_NOTIFY_EVERY" -gt 0 && $((attempt % FAIL_NOTIFY_EVERY)) -eq 0 ]]; then
    notify_failure_progress "$attempt" "$reason"
  fi
  random_wait
}

random_wait() {
  local span=$((WAIT_MAX - WAIT_MIN + 1))
  local sec=$((WAIT_MIN + RANDOM % span))
  log "等待 ${sec}s 后重试…"
  sleep "$sec"
}

trap 'log "中断，清理 session ${SESSION}"; cleanup_session "$SESSION"; exit 130' INT TERM

if [[ "$CPU_ONLY" -eq 1 ]]; then
  log "目标: CPU high_mem=${HIGH_MEM} session=${SESSION}"
else
  log "目标: GPU=${GPU} min_vram>=${MIN_VRAM_GB}GB high_mem=${HIGH_MEM} session=${SESSION}"
fi
attempt=0

while true; do
  attempt=$((attempt + 1))
  if [[ "$MAX_TRIES" -gt 0 && "$attempt" -gt "$MAX_TRIES" ]]; then
    log "已达最大尝试次数 ${MAX_TRIES}，退出"
    exit 1
  fi

  log "第 ${attempt} 次尝试：先清理旧 session…"
  cleanup_session "$SESSION"

  new_args=(-s "$SESSION")
  if [[ "$CPU_ONLY" -eq 0 ]]; then
    new_args+=(--gpu "$GPU")
  fi
  if [[ "$HIGH_MEM" -eq 1 ]]; then
    new_args+=(--high-mem)
  fi

  log "申请: $COLAB_BIN new ${new_args[*]}"
  if ! new_out=$("$COLAB_BIN" new "${new_args[@]}" 2>&1); then
    reason="$(summarize_colab_error "$new_out")"
    log "申请失败: ${reason}"
    if [[ "$VERBOSE" == "1" ]]; then
      echo "$new_out" | sed 's/^/  /' >&2
    fi
    on_attempt_failed "$reason"
    continue
  fi
  # 成功时也只留关键行，去掉噪音
  printf '%s\n' "$new_out" | grep -E '^\[colab\]|session|runtime|Hardware|GPU|Assigned' | sed 's/^/  /' || true

  hw_name="CPU"
  vram_gb=0

  if [[ "$CPU_ONLY" -eq 1 ]]; then
    log "探测 CPU session…"
    probe_out=$(probe_cpu "$SESSION" || true)
    probe_line=$(echo "$probe_out" | grep -E '^PROBE\|' | tail -n1 || true)
    if [[ -z "$probe_line" ]]; then
      log "探测失败，输出："
      echo "$probe_out" | sed 's/^/  /' >&2
      cleanup_session "$SESSION"
      on_attempt_failed "CPU session 探测失败"
      continue
    fi
    hw_name=${probe_line#PROBE|}
    log "实际: ${hw_name}"
  else
    log "探测实际 GPU…"
    probe_out=$(probe_gpu "$SESSION" || true)
    probe_line=$(echo "$probe_out" | grep -E '^PROBE\|' | tail -n1 || true)

    if [[ -z "$probe_line" ]]; then
      log "探测失败（无 GPU 或不达就绪），输出："
      echo "$probe_out" | sed 's/^/  /' >&2
      log "判定为未抢到/降级 → 断连清理"
      cleanup_session "$SESSION"
      on_attempt_failed "GPU 探测失败/未就绪"
      continue
    fi

    raw=${probe_line#PROBE|}
    # "NVIDIA ..., 98304" 或 "name, 98304"
    hw_name=$(echo "$raw" | sed 's/,.*//' | xargs)
    vram_mib=$(echo "$raw" | sed 's/.*,//' | tr -d '[:space:]')
    vram_gb=$(awk -v m="$vram_mib" 'BEGIN { printf "%d", m/1024 }')

    log "实际: name=${hw_name}  vram=${vram_gb}GB (${vram_mib} MiB)"

    ok=1
    reason=""
    if ! gpu_name_matches "$hw_name"; then
      log "型号不匹配：期望 ${GPU}，实际 ${hw_name}"
      reason="型号不匹配：期望 ${GPU}，实际 ${hw_name}"
      ok=0
    fi
    if [[ "$vram_gb" -lt "$MIN_VRAM_GB" ]]; then
      log "显存不足：${vram_gb}GB < 最低 ${MIN_VRAM_GB}GB"
      reason="显存不足：${vram_gb}GB < ${MIN_VRAM_GB}GB（实际 ${hw_name}）"
      ok=0
    fi

    if [[ "$ok" -ne 1 ]]; then
      log "降级/不达标 → 断连清理后重抢"
      cleanup_session "$SESSION"
      on_attempt_failed "${reason:-降级/不达标}"
      continue
    fi
  fi

  log "抢到符合要求的运行时：${hw_name}"
  notify_gpu_acquired "$hw_name" "$vram_gb" "$attempt"
  # 已到手：后续 Ctrl+C 不再自动 stop，避免误杀
  trap - INT TERM

  # Session READY 后 kernel/websocket 偶发未稳，先 ping 再干重活
  if ! wait_kernel_ready "$SESSION"; then
    log "kernel 持续连不上，尝试 restart-kernel…"
    "$COLAB_BIN" restart-kernel -s "$SESSION" >/dev/null 2>&1 || true
    sleep 5
    if ! wait_kernel_ready "$SESSION"; then
      log "kernel 仍不可用；session 已保留，可稍后手动继续："
      log_command "  " "$COLAB_BIN" restart-kernel -s "$SESSION"
      log_command "  " "$COLAB_BIN" drivemount -s "$SESSION" "$DRIVE_MOUNT"
      log_serve_command
      notify_success "$hw_name" "$vram_gb" "$attempt" "kernel_unstable" "skipped"
      exit 0
    fi
  fi

  if [[ "$CPU_ONLY" -eq 0 ]]; then
    show_nvidia_smi "$SESSION" || true
  fi

  drive_ok="failed"
  copy_ok="skipped"
  copy_reason="no-copy"
  if mount_drive_and_prepare_models "$SESSION"; then
    drive_ok="ok"
    log "Drive 已挂载，模型目录就绪: ${MODELS_DIR}"
    if [[ "$DO_COPY" -eq 1 ]]; then
      if copy_model_to_local "$SESSION"; then
        copy_ok="ok"
        copy_reason="copied_or_reused"
        notify_sync_result "ok" "$copy_reason"
      else
        copy_ok="failed"
        copy_reason="copy_failed"
        notify_sync_result "failed" "$copy_reason"
      fi
    else
      log "已跳过模型复制（--no-copy）"
      notify_sync_result "skipped" "no-copy"
    fi
  else
    copy_ok="failed"
    copy_reason="${DRIVE_FAIL_REASON:-drive_mount_failed}"
    notify_sync_result "failed" "$copy_reason"
  fi

  notify_success "$hw_name" "$vram_gb" "$attempt" "$drive_ok" "$copy_ok"
  log "session=${SESSION}  hardware=${hw_name}  models=${MODELS_DIR}  copy=${copy_ok}"
  if [[ "$drive_ok" != "ok" ]]; then
    log "session 已保留，可在 WSL 终端重试挂载："
    log_command "  " "$COLAB_BIN" drivemount -s "$SESSION" "$DRIVE_MOUNT"
  else
    log_serve_command
    log "本地模型: ${LOCAL_MODELS}/${MODEL_FILE}"
  fi
  log_command "关闭: " ./scripts/serve.sh close "$SESSION"
  [[ "$drive_ok" == "ok" ]] && exit 0
  exit 1
done
