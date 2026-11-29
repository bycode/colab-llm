# 由 apply.sh 和 serve.sh 加载。配置文件只作为数据读取。
declare -A PROFILE=()
PROFILE_ARGS=()
PROFILE_FILE=""

load_profile() {
  local entries line
  while [[ $# -gt 0 ]]; do
    if [[ "$1" != "--profile" ]]; then
      PROFILE_ARGS+=("$1")
      shift
      continue
    fi
    if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
      echo "--profile 需要 JSON 文件路径" >&2
      return 1
    fi
    if [[ -n "$PROFILE_FILE" ]]; then
      echo "只能指定一次 --profile" >&2
      return 1
    fi
    PROFILE_FILE="$2"
    shift 2
  done
  [[ -n "$PROFILE_FILE" ]] || return 0

  entries=$(python3 - "$PROFILE_FILE" <<'PY'
import json
import sys
from pathlib import Path


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复的字段 {key!r}")
        result[key] = value
    return result


path = Path(sys.argv[1])
choices = {"mode": {"gpu", "cpu", "test-gpu"}, "gpu": {"T4", "L4", "G4", "A100", "H100"}}
paths = {"drive_mount", "models_dir", "local_models"}
strings = {*choices, *paths, "session", "model_dir", "model_file"}
integers = {"min_vram", "max_tries"}
booleans = {"high_mem", "no_copy", "chat", "no_monitor"}

try:
    config = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(config, dict):
        raise ValueError("顶层需要是 JSON 对象")
    unknown = config.keys() - strings - integers - booleans
    if unknown:
        raise ValueError(f"未知字段 {', '.join(sorted(unknown))}")
    for key, value in config.items():
        if key in strings:
            if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
                raise ValueError(f"{key} 需要非空的单行字符串")
            if key == "gpu":
                value = value.upper()
            if key in choices and value not in choices[key]:
                raise ValueError(f"{key} 可选值为 {', '.join(sorted(choices[key]))}")
            if key in paths and not value.startswith("/"):
                raise ValueError(f"{key} 需要 Colab VM 中的绝对路径")
            if key == "drive_mount" and ("'" in value or "\\" in value):
                raise ValueError("drive_mount 不能包含单引号或反斜杠")
            if key == "session" and (value.startswith("-") or value == "all"):
                raise ValueError("session 不能是选项或保留名称 all")
            if key == "model_dir":
                value = value.strip().rstrip("/")
                if any(part in ("", ".", "..") for part in value.split("/")):
                    raise ValueError("model_dir 需要 models_dir 下的目录名或 org/repo")
            if key == "model_file" and (not value.endswith(".gguf") or "/" in value or "\\" in value):
                raise ValueError("model_file 需要 GGUF 文件名")
        elif key in integers:
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError(f"{key} 需要非负整数")
        else:
            if type(value) is not bool:
                raise ValueError(f"{key} 需要 true 或 false")
            value = int(value)
        print(f"{key}={value}")
except (OSError, ValueError) as error:
    sys.exit(f"profile {path}: {error}")
PY
  ) || return 1

  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    PROFILE[${line%%=*}]=${line#*=}
  done <<< "$entries"
}

default_session_for_mode() {
  case "$1" in
    cpu) printf '%s' grab-cpu ;;
    test-gpu) printf '%s' grab-gpu-test ;;
    *) printf '%s' grab-gpu ;;
  esac
}
