#!/usr/bin/env bash
# 一次性配置 Cloudflare 固定隧道，并生成 Colab 要读的 secrets.json 和本地的 .env
#
# 用法：
#   ./scripts/setup_tunnel.sh llm.example.com [Drive 里 models 文件夹的路径]
#
# 第二个参数省略时，自动查找 Google Drive 桌面版的 models 目录：
#   - macOS: ~/Library/CloudStorage/GoogleDrive-*/My Drive/models
#   - WSL / Linux 看 Windows 盘符: /mnt/<盘符>/{My Drive|我的云端硬盘}/models
# 没装 Drive 桌面版：传一个本地目录，之后手动把生成的 secrets.json 上传到 Drive 的 models/ 里。
#
# Windows + WSL 示例（Google Drive 常在 G:，且默认不会出现在 /mnt/g）：
#   sudo mkdir -p /mnt/g && sudo mount -t drvfs G: /mnt/g
#   ./scripts/setup_tunnel.sh llm.example.com "/mnt/g/我的云端硬盘/models"
set -euo pipefail

HOST="${1:?用法: $0 <子域名，如 llm.example.com> [Drive models 目录]}"
TUNNEL_NAME="${TUNNEL_NAME:-colab-llm}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# Google Drive 根目录在中英文系统下名字不同
DRIVE_ROOT_NAMES=("My Drive" "我的云端硬盘")

find_drive_models_dirs() {
  local -a found=()
  local d name root

  # macOS Google Drive 桌面版
  shopt -s nullglob
  for d in "$HOME"/Library/CloudStorage/GoogleDrive-*; do
    for name in "${DRIVE_ROOT_NAMES[@]}"; do
      root="$d/$name"
      [[ -d "$root" ]] && found+=("$root/models")
    done
  done

  # WSL：Google Drive 虚拟盘（常见 G:）默认不在 /mnt 里，尝试用 drvfs 挂上
  if grep -qi microsoft /proc/version 2>/dev/null; then
    local letter mount
    for letter in g h i d e f; do
      mount="/mnt/$letter"
      if [[ ! -d "$mount/My Drive" && ! -d "$mount/我的云端硬盘" ]]; then
        # 盘符在 Windows 上存在时再挂（不存在会失败，忽略）
        if command -v powershell.exe >/dev/null 2>&1 &&
           powershell.exe -NoProfile -Command "Test-Path '${letter^^}:\\'" 2>/dev/null | grep -qi True; then
          sudo mkdir -p "$mount" 2>/dev/null || mkdir -p "$mount" 2>/dev/null || true
          sudo mount -t drvfs "${letter^^}:" "$mount" 2>/dev/null || \
            mount -t drvfs "${letter^^}:" "$mount" 2>/dev/null || true
        fi
      fi
      for name in "${DRIVE_ROOT_NAMES[@]}"; do
        root="$mount/$name"
        [[ -d "$root" ]] && found+=("$root/models")
      done
    done
  fi

  # 去重
  local -A seen=()
  local -a uniq=()
  for d in "${found[@]+"${found[@]}"}"; do
    [[ -n "${seen[$d]:-}" ]] && continue
    seen[$d]=1
    uniq+=("$d")
  done
  printf '%s\n' "${uniq[@]+"${uniq[@]}"}"
}

# 1. 找到 Drive 里的 models 目录
if [[ $# -ge 2 ]]; then
  DRV="$2"
else
  mapfile -t drives < <(find_drive_models_dirs)
  if [[ ${#drives[@]} -ne 1 ]]; then
    echo "找到 ${#drives[@]} 个 Google Drive models 候选，请用第二个参数指定，例如：" >&2
    if grep -qi microsoft /proc/version 2>/dev/null; then
      echo "  （WSL 先挂载 Windows 盘符，中文 Drive 根目录常叫「我的云端硬盘」）" >&2
      echo "  sudo mkdir -p /mnt/g && sudo mount -t drvfs G: /mnt/g" >&2
      echo "  $0 $HOST \"/mnt/g/我的云端硬盘/models\"" >&2
      echo "  $0 $HOST \"/mnt/g/My Drive/models\"" >&2
    else
      echo "  $0 $HOST \"\$HOME/Library/CloudStorage/GoogleDrive-你的账号/My Drive/models\"" >&2
    fi
    for d in "${drives[@]+"${drives[@]}"}"; do echo "  已找到: $d" >&2; done
    exit 1
  fi
  DRV="${drives[0]}"
  echo "使用 Drive 目录: $DRV（必须和 Colab 是同一个 Google 账号）"
fi
mkdir -p "$DRV"

# 2. 安装并登录 cloudflared
command -v cloudflared >/dev/null || brew install cloudflared
if [[ ! -f "$HOME/.cloudflared/cert.pem" ]]; then
  echo "浏览器将打开 Cloudflare 授权页，请选中 ${HOST#*.} 并点 Authorize"
  cloudflared tunnel login
fi

# 3. 创建隧道（已存在则复用）并绑定 DNS
if ! cloudflared tunnel info "$TUNNEL_NAME" >/dev/null 2>&1; then
  cloudflared tunnel create "$TUNNEL_NAME" >/dev/null
  echo "已创建隧道 $TUNNEL_NAME"
fi
cloudflared tunnel route dns "$TUNNEL_NAME" "$HOST" 2>&1 | tail -1 || {
  echo "绑定 DNS 失败：$HOST 可能已有记录。去 Cloudflare 后台确认后再试。" >&2; exit 1; }

# 4. 生成 secrets.json（给 Colab）和 .env（给本地客户端），密钥不打印到屏幕
TOKEN="$(cloudflared tunnel token "$TUNNEL_NAME")"
KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
TOKEN="$TOKEN" KEY="$KEY" HOST="$HOST" python3 - "$DRV/secrets.json" <<'EOF'
import json, os, sys
json.dump({"CF_TUNNEL_TOKEN": os.environ["TOKEN"], "CF_HOSTNAME": os.environ["HOST"],
           "LLM_API_KEY": os.environ["KEY"]}, open(sys.argv[1], "w"), indent=1)
EOF
chmod 600 "$DRV/secrets.json"
printf 'COLAB_LLM_URL=https://%s/v1\nCOLAB_LLM_KEY=%s\nCOLAB_LLM_MODEL=qwen3.8-27b\n' "$HOST" "$KEY" > "$REPO_DIR/.env"
chmod 600 "$REPO_DIR/.env"

echo
echo "完成："
echo "  Colab 读取: $DRV/secrets.json"
echo "  本地客户端: $REPO_DIR/.env（API key 在这里）"
echo "  调用地址:   https://$HOST/v1"
