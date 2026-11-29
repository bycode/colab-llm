#!/usr/bin/env python3
"""在 Colab 上启动服务（llama-server + Cloudflare 隧道）。

默认：Qwen3.8-27B Q8_0（GPU），对应 notebooks/02_serve.ipynb。
--test：Qwen2.5-0.5B Q4_K_M（CPU），验证 Drive → 服务 → CF 整条链路。
--test-gpu：同小模型 + CUDA 预编译 + -ngl 99（配 apply.sh --test-gpu / T4）。

假定 Drive 已挂载（apply.sh / colab drivemount 会做）。

在 WSL 里：
  ./scripts/serve.sh                          # GPU 正式服务
  ./scripts/serve.sh grab-cpu --test          # CPU 冒烟
  ./scripts/serve.sh grab-gpu-test --test-gpu # 最低档 GPU 冒烟
  ./scripts/serve.sh grab-cpu --test --chat

colab exec 不能转发 argv，serve.sh 会改成环境变量：
  SERVE_TEST=1 / SERVE_TEST_GPU=1 / SERVE_CHAT=1 / SERVE_NO_MONITOR=1

自有域名：先在本机跑一次 scripts/setup_tunnel.sh，
把 secrets.json 放到 Drive 的 MyDrive/models/。
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _flag(env_name: str, *argv_names: str) -> bool:
    """开关只认环境变量（colab exec 的 --env）；本地 python 时也认 argv 字面量。

    绝不能用 argparse：colab exec -f 不会改写 sys.argv，kernel 里仍是
    colab_kernel_launcher.py -f kernel-xxx.json，parse_args 必炸。
    """
    if _env_flag(env_name):
        return True
    return any(a in sys.argv for a in argv_names)

DEFAULT_DRIVE_MOUNT = Path("/content/drive")
DEFAULT_LOCAL_MODELS = Path("/content/models")
DRIVE_MODELS = DEFAULT_DRIVE_MOUNT / "MyDrive" / "models"
BIN_DIR = DRIVE_MODELS / "bin"
# GGML 从可执行文件所在目录查找后端插件；预编译程序和 .so 必须放在一起。
RUNTIME_LIB_DIR = Path("/content/llama-lib")
SERVER = RUNTIME_LIB_DIR / "llama-server"
SECRETS_PATH = DRIVE_MODELS / "secrets.json"
PORT = 8000

# 正式 GPU 配置
PROD_SUBDIR = "JonathanColetti__Qwen3.8-27B-Uncensored-GGUF"
PROD_FILE = "Qwen3.8-27B-Uncensored-Q8_0.gguf"
PROD_ALIAS = "qwen3.8-27b"

# --test：Drive 里已有的小模型，CPU 可跑
TEST_SUBDIR = "bartowski__Qwen2.5-0.5B-Instruct-GGUF"
TEST_FILE = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
TEST_ALIAS = "qwen2.5-0.5b"

# 运行时由 configure() 填充
DRIVE_DIR = DRIVE_MODELS / PROD_SUBDIR
FILE = PROD_FILE
MODEL_PATH = DEFAULT_LOCAL_MODELS / PROD_FILE
ALIAS = PROD_ALIAS
TEST_MODE = False       # 冒烟：用小模型（--test 或 --test-gpu）
USE_CPU_SERVER = False  # 仅 --test：CPU 预编译 + -ngl 0


def normalize_model_dir(name: str) -> str:
    """org/repo 与 org__repo 两种写法统一成 Drive 目录名 org__repo。"""
    return name.strip().strip("/").replace("/", "__")


def alias_from_file(filename: str) -> str:
    stem = Path(filename).stem
    return stem.lower().replace(" ", "-")


def configure(
    *,
    test: bool = False,
    test_gpu: bool = False,
    model_dir: str | None = None,
    model_file: str | None = None,
    drive_mount: str | None = None,
    models_dir: str | None = None,
    local_models: str | None = None,
) -> None:
    global DRIVE_DIR, FILE, MODEL_PATH, ALIAS, TEST_MODE, USE_CPU_SERVER
    global DRIVE_MODELS, BIN_DIR, SECRETS_PATH
    if test and test_gpu:
        raise SystemExit("不能同时使用 --test 与 --test-gpu")
    mount = Path(drive_mount) if drive_mount else DEFAULT_DRIVE_MOUNT
    mydrive = mount / "MyDrive"
    alternate = mount / "My Drive"
    DRIVE_MODELS = Path(models_dir) if models_dir else mydrive / "models"
    if DRIVE_MODELS.is_relative_to(mydrive) and not mydrive.is_dir() and alternate.is_dir():
        DRIVE_MODELS = alternate / DRIVE_MODELS.relative_to(mydrive)
    BIN_DIR = DRIVE_MODELS / "bin"
    SECRETS_PATH = DRIVE_MODELS / "secrets.json"

    TEST_MODE = test or test_gpu
    USE_CPU_SERVER = test  # --test-gpu 走 CUDA 预编译
    if TEST_MODE:
        DRIVE_DIR = DRIVE_MODELS / TEST_SUBDIR
        FILE = TEST_FILE
        ALIAS = TEST_ALIAS
    else:
        DRIVE_DIR = DRIVE_MODELS / PROD_SUBDIR
        FILE = PROD_FILE
        ALIAS = PROD_ALIAS

    # 显式指定覆盖默认（冒烟时也可换别的小模型）
    if model_dir:
        DRIVE_DIR = DRIVE_MODELS / normalize_model_dir(model_dir)
    if model_file:
        if not model_file.endswith(".gguf"):
            raise SystemExit(f"SERVE_MODEL_FILE 须是 .gguf 全名，收到: {model_file}")
        FILE = model_file
        ALIAS = alias_from_file(model_file)
    MODEL_PATH = (Path(local_models) if local_models else DEFAULT_LOCAL_MODELS) / FILE


def log(msg: str = "") -> None:
    print(msg, flush=True)


def run(cmd: list[str] | str, check: bool = True, **kw) -> subprocess.CompletedProcess:
    if isinstance(cmd, str):
        return subprocess.run(cmd, shell=True, check=check, **kw)
    return subprocess.run(cmd, check=check, **kw)


def get_secret(name: str) -> str | None:
    try:
        from google.colab import userdata  # type: ignore

        v = userdata.get(name)
        if v:
            return v
    except Exception:
        pass
    try:
        return json.loads(SECRETS_PATH.read_text()).get(name)
    except Exception:
        return None


def step_copy_model() -> None:
    """优先用 apply 已拷到 VM 的文件，缺失时从 Drive 补拷。"""
    if USE_CPU_SERVER:
        mode = "CPU 冒烟"
    elif TEST_MODE:
        mode = "GPU 冒烟"
    else:
        mode = "GPU 正式"
    log(f"=== 1. 模型（{mode}）===")
    if not USE_CPU_SERVER:
        run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv",
            ],
            check=False,
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # apply 已拷过：直接用，不再 rsync
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 1_000_000:
        log(f"本机已有模型（apply 已拷），跳过同步: {MODEL_PATH}")
        run(["ls", "-lh", str(MODEL_PATH)])
        return

    if not DRIVE_MODELS.is_dir():
        raise SystemExit(
            f"本机没有 {MODEL_PATH}，且找不到 {DRIVE_MODELS}。\n"
            "请先 ./scripts/apply.sh（会挂载 Drive 并复制模型）"
        )
    src = DRIVE_DIR / FILE
    if not src.is_file():
        raise SystemExit(
            f"本机没有 {MODEL_PATH}，Drive 上也没有 {src}\n"
            f"确认目录 {DRIVE_DIR}/ 与文件名 {FILE}（org/repo 与 org__repo 均可）"
        )
    log(f"本机缺失，从 Drive 补拷: {src} → {MODEL_PATH}")
    _copy_file_with_progress(src, MODEL_PATH)
    run(["ls", "-lh", str(MODEL_PATH)])


def _copy_file_with_progress(src: Path, dst: Path) -> None:
    """分块复制并按约 5% 打进度（适合经 colab exec 回传）。"""
    total = src.stat().st_size
    gb = 1024**3
    log(f"COPY_START|{src.name}  {total / gb:.2f} GB")
    tmp = dst.with_suffix(dst.suffix + ".partial")
    chunk = 16 * 1024 * 1024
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
                log(f"COPY_PROGRESS| {pct:5.1f}%  {copied / gb:.2f}/{total / gb:.2f} GB")
    tmp.replace(dst)
    if dst.stat().st_size != total:
        raise SystemExit(f"复制后尺寸不一致: dst={dst.stat().st_size} src={total}")
    log(f"COPY_OK|{dst}（{total / gb:.2f} GB）")


def _ensure_llama_cpp() -> None:
    if not Path("/content/llama.cpp").is_dir():
        log("克隆 llama.cpp（depth=1）...")
        run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp",
                "/content/llama.cpp",
            ]
        )


def _fetch_llama_releases(per_page: int = 10) -> list:
    req = urllib.request.Request(
        f"https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page={per_page}",
        headers={"User-Agent": "colab-llm", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def _reported_cuda_version(cmd: list[str], pattern: str) -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(pattern, out)
    return (int(match[1]), int(match[2])) if match else None


def _pick_prebuilt_asset(
    releases: list,
    *,
    kind: str,
    driver_cuda: tuple[int, int] | None = None,
    toolkit_cuda: tuple[int, int] | None = None,
) -> tuple[str, str, str | None, str | None]:
    """返回发布包 URL、文件名、CUDA 版本和可选的 CUDA runtime 包 URL。"""
    if kind == "cpu":
        for rel in releases:
            for asset in rel.get("assets") or []:
                n = asset.get("name") or ""
                if n.startswith("llama-") and n.endswith("-bin-ubuntu-x64.tar.gz"):
                    return asset["browser_download_url"], n, None, None
        raise RuntimeError("GitHub releases 里找不到 llama-*-bin-ubuntu-x64.tar.gz")

    if driver_cuda is None:
        raise RuntimeError("无法识别 NVIDIA 驱动支持的 CUDA 版本")
    for rel in releases:
        assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets") or []}
        candidates = []
        for name, url in assets.items():
            match = re.fullmatch(r"llama-.+-bin-ubuntu-cuda-(\d+)\.(\d+)-x64\.tar\.gz", name)
            if not match:
                continue
            version = (int(match[1]), int(match[2]))
            # 同一 CUDA 主版本也可能含有当前驱动无法 JIT 的新版 PTX。
            if version > driver_cuda:
                continue
            has_runtime = bool(
                toolkit_cuda and toolkit_cuda[0] == version[0] and toolkit_cuda >= version
            )
            runtime_url = None if has_runtime else assets.get(f"cudart-{name}")
            if has_runtime or runtime_url:
                tag = f"{match[1]}.{match[2]}"
                candidates.append(((has_runtime, version), (url, name, tag, runtime_url)))
        if candidates:
            return max(candidates, key=lambda candidate: candidate[0])[1]
    raise RuntimeError(f"找不到适用于当前驱动（CUDA {driver_cuda[0]}.{driver_cuda[1]}）的预编译包")


def _clear_dir_files(d: Path) -> None:
    if not d.is_dir():
        return
    for p in d.iterdir():
        if p.is_file() or p.is_symlink():
            p.unlink()


def _install_from_tgz(tgz: Path) -> None:
    """解压 llama-server 和同目录的 .so 到本地运行目录。"""
    _clear_dir_files(RUNTIME_LIB_DIR)
    with tempfile.TemporaryDirectory(prefix="llama-prebuilt-") as tmp:
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        found = None
        for p in Path(tmp).rglob("llama-server"):
            if p.is_file():
                found = p
                break
        if not found:
            raise RuntimeError("预编译包里没有 llama-server")
        for f in found.parent.iterdir():
            if not f.is_file():
                continue
            if f.name == "llama-server" or ".so" in f.name:
                shutil.copy2(f, RUNTIME_LIB_DIR / f.name)
    SERVER.chmod(0o755)


def _cache_runtime_libs(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    _clear_dir_files(cache_dir)
    for f in RUNTIME_LIB_DIR.iterdir():
        if f.is_file():
            shutil.copy2(f, cache_dir / f.name)


def _restore_prebuilt(cache_dir: Path, *, kind: str) -> bool:
    if not (cache_dir / SERVER.name).is_file():
        return False
    try:
        _clear_dir_files(RUNTIME_LIB_DIR)
        for f in cache_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, RUNTIME_LIB_DIR / f.name)
        SERVER.chmod(0o755)
    except OSError as error:
        log(f"无法恢复预编译缓存 {cache_dir}: {error}")
        return False
    if not _server_works(kind):
        return False
    log(f"复用 Drive 预编译 {kind.upper()}: {cache_dir}")
    return True


def _server_works(kind: str) -> bool:
    probe = "--list-devices" if kind == "cuda" else "--version"
    try:
        result = subprocess.run(
            [str(SERVER), probe],
            timeout=30,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=_server_env(),
        )
    except (OSError, subprocess.SubprocessError) as error:
        log(f"llama-server {probe} 失败: {error}")
        return False
    if result.returncode:
        log(f"llama-server {probe} 失败: {result.stdout.strip()[-1000:]}")
        return False
    if kind == "cuda":
        device = re.search(r"(?m)^[ \t]*(CUDA\d+:[^\n]+)", result.stdout)
        if not device:
            log(f"llama-server 未识别到 CUDA 设备: {result.stdout.strip()[-1000:]}")
            return False
        log(f"llama-server 已识别 {device[1]}")
    return True


def _server_env() -> dict[str, str]:
    env = os.environ.copy()
    if RUNTIME_LIB_DIR.is_dir() and any(RUNTIME_LIB_DIR.glob("*.so*")):
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = (
            f"{RUNTIME_LIB_DIR}:{prev}" if prev else str(RUNTIME_LIB_DIR)
        )
    return env


def _download_prebuilt(
    kind: str,
    *,
    driver_cuda: tuple[int, int] | None = None,
    toolkit_cuda: tuple[int, int] | None = None,
) -> str | None:
    """下载并安装官方预编译包。成功返回缓存标签（cpu / 12.8），失败返回 None。"""
    try:
        releases = _fetch_llama_releases()
        url, name, cuda_tag, runtime_url = _pick_prebuilt_asset(
            releases, kind=kind, driver_cuda=driver_cuda, toolkit_cuda=toolkit_cuda
        )
    except Exception as e:
        log(f"查找预编译包失败: {e}")
        return None

    if kind == "cpu":
        log(f"拉取官方预编译 CPU 包（约 20MB）: {name}")
        label = "cpu"
    else:
        log(f"拉取官方预编译 CUDA 包（约 200MB，CUDA {cuda_tag}）: {name}")
        label = cuda_tag or "cuda"

    try:
        with tempfile.TemporaryDirectory(prefix="llama-download-") as tmp:
            tgz = Path(tmp) / name
            urllib.request.urlretrieve(url, tgz)
            _install_from_tgz(tgz)
            if runtime_url:
                runtime_tgz = Path(tmp) / "cudart.tar.gz"
                runtime_dir = Path(tmp) / "cudart"
                log(f"拉取随包发布的 CUDA {cuda_tag} runtime 库…")
                urllib.request.urlretrieve(runtime_url, runtime_tgz)
                with tarfile.open(runtime_tgz, "r:gz") as tar:
                    tar.extractall(runtime_dir, filter="data")
                for lib in runtime_dir.rglob("*.so*"):
                    if lib.is_file():
                        shutil.copy2(lib, RUNTIME_LIB_DIR / lib.name)
        if not _server_works(kind):
            return None
        log(f"预编译 llama-server 已就绪: {SERVER} ({SERVER.stat().st_size // 1024}KB)")
        return label
    except Exception as e:
        log(f"下载/解压预编译包失败: {e}")
        return None


def _install_standalone(binary: Path) -> None:
    _clear_dir_files(RUNTIME_LIB_DIR)
    shutil.copy2(binary, SERVER)
    SERVER.chmod(0o755)


def _compile_cuda_server(arch: str) -> None:
    cmake_flags = (
        f"-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={arch} "
        f"-DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release"
    )
    build_dir = "/content/llama.cpp/build"
    log(f"本地编译 CUDA llama-server（arch=sm{arch}，约 5–15 分钟）...")
    _ensure_llama_cpp()
    log("cmake configure...")
    run(f"cmake -S /content/llama.cpp -B {build_dir} {cmake_flags}")
    log("cmake build llama-server...")
    run(f"cmake --build {build_dir} --target llama-server -j $(nproc)")
    _install_standalone(Path(f"{build_dir}/bin/llama-server"))


def step_build_llama() -> None:
    log("=== 2. 准备 llama-server ===")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    RUNTIME_LIB_DIR.mkdir(parents=True, exist_ok=True)

    if USE_CPU_SERVER:
        cache_dir = BIN_DIR / "llama-cpu"
        if _restore_prebuilt(cache_dir, kind="cpu"):
            return
        legacy = BIN_DIR / "llama-server-cpu"
        if legacy.is_file() and legacy.stat().st_size > 1_000_000:
            _install_standalone(legacy)
            if _server_works("cpu"):
                log(f"复用 Drive 里的 CPU 二进制: {legacy}")
                return
        if not _download_prebuilt("cpu"):
            raise SystemExit("CPU 预编译包不可用，无法在 --test 下继续（请检查网络/GitHub）")
        _cache_runtime_libs(cache_dir)
        log(f"已缓存到 Drive: {cache_dir}")
        return

    # —— GPU（正式 / --test-gpu）：优先官方 CUDA 预编译 → Drive 旧编译缓存 → 本地 cmake ——
    cap = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
        )
        .decode()
        .split()[0]
    )
    arch = cap.replace(".", "")
    compiled_cache = BIN_DIR / f"llama-server-sm{arch}"

    driver_cuda = _reported_cuda_version(["nvidia-smi"], r"CUDA Version:\s*(\d+)\.(\d+)")
    toolkit_cuda = _reported_cuda_version(
        ["nvcc", "--version"], r"release\s+(\d+)\.(\d+)"
    )
    prebuilt_dirs = []
    for cache_dir in BIN_DIR.glob("llama-cuda-*"):
        match = re.fullmatch(r"llama-cuda-(\d+)\.(\d+)", cache_dir.name)
        if match and driver_cuda:
            version = (int(match[1]), int(match[2]))
            if version <= driver_cuda:
                prebuilt_dirs.append((version, cache_dir))
    for _, cache_dir in sorted(prebuilt_dirs, reverse=True):
        if _restore_prebuilt(cache_dir, kind="cuda"):
            return

    label = _download_prebuilt("cuda", driver_cuda=driver_cuda, toolkit_cuda=toolkit_cuda)
    if label:
        cache_dir = BIN_DIR / f"llama-cuda-{label}"
        _cache_runtime_libs(cache_dir)
        log(f"已缓存到 Drive: {cache_dir}")
        return

    if compiled_cache.is_file() and compiled_cache.stat().st_size > 1_000_000:
        _install_standalone(compiled_cache)
        if _server_works("cuda"):
            log(f"复用 Drive 本地编译结果: {compiled_cache}")
            return

    _compile_cuda_server(arch)
    if not _server_works("cuda"):
        raise SystemExit("本地编译的 llama-server 无法初始化 CUDA")
    shutil.copy2(SERVER, compiled_cache)
    log(f"编译完成并已存到 Drive: {compiled_cache}")


def step_start_server() -> tuple[subprocess.Popen, str]:
    log("=== 3. 启动 llama-server ===")
    if not MODEL_PATH.is_file():
        raise SystemExit(f"找不到 {MODEL_PATH}，请先完成复制步骤")

    subprocess.run(["pkill", "-f", "llama-server"], check=False)
    time.sleep(2)

    fixed_key = get_secret("LLM_API_KEY")
    api_key = fixed_key or secrets.token_urlsafe(24)
    log("API key: " + ("固定（来自 secrets）" if fixed_key else "本次随机生成"))

    if USE_CPU_SERVER:
        ctx, kv, ngl = 4096, [], "0"
        log(f"CPU 冒烟模式 -> 上下文 {ctx}，-ngl {ngl}")
        extra: list[str] = []
    elif TEST_MODE:
        # GPU 冒烟：小模型 + 全层上 GPU，上下文收紧适配 T4 等低端卡
        ctx, kv, ngl = 4096, [], "99"
        log(f"GPU 冒烟模式 -> 上下文 {ctx}，-ngl {ngl}")
        extra = []
        run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv",
            ],
            check=False,
        )
    else:
        vram_mib = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
            )
            .decode()
            .split()[0]
        )
        vram_gb = vram_mib / 1024
        if vram_gb >= 70:
            ctx, kv = 262144, []
        else:
            ctx, kv = 65536, ["-ctk", "q8_0", "-ctv", "q8_0"]
        ngl = "99"
        log(f"显存 {vram_gb:.0f}GB -> 上下文 {ctx}")
        extra = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]

    cmd = [
        str(SERVER),
        "-m",
        str(MODEL_PATH),
        "--alias",
        ALIAS,
        "--api-key",
        api_key,
        "-ngl",
        ngl,
        "-c",
        str(ctx),
        *kv,
        "-np",
        "1",
        *extra,
        "--jinja",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    log_f = open("/content/llama-server.log", "w")
    proc = subprocess.Popen(
        cmd, stdout=log_f, stderr=subprocess.STDOUT, env=_server_env()
    )

    started = time.monotonic()
    for i in range(180):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                log(f"服务已就绪（{time.monotonic() - started:.0f}s）")
                break
        except Exception:
            pass
        if proc.poll() is not None:
            log("启动失败，日志：")
            print(Path("/content/llama-server.log").read_text()[-3000:])
            raise SystemExit(1)
        if i and i % 15 == 0:
            log(f"等待 llama-server 加载模型和预热（{time.monotonic() - started:.0f}s）…")
        time.sleep(2)
    else:
        log("等待超时，最近日志：")
        print(Path("/content/llama-server.log").read_text()[-3000:])
        raise SystemExit(1)

    run("tail -n 15 /content/llama-server.log", check=False)
    if not USE_CPU_SERVER:
        run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv",
            ],
            check=False,
        )
    return proc, api_key


def step_chat(api_key: str) -> None:
    log("=== 4. 本地对话测速 ===")
    run([sys.executable, "-m", "pip", "install", "-q", "openai"], check=False)
    from openai import OpenAI

    client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key=api_key)
    t0, first, n = time.time(), None, 0
    stream = client.chat.completions.create(
        model=ALIAS,
        stream=True,
        max_tokens=256,
        messages=[{"role": "user", "content": "用三句话介绍一下你自己。"}],
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.usage:
            n = chunk.usage.completion_tokens
        if not chunk.choices:
            continue
        d = chunk.choices[0].delta
        text = getattr(d, "reasoning_content", None) or d.content or ""
        if text and first is None:
            first = time.time()
        print(text, end="", flush=True)
    dt = time.time() - (first or t0)
    log(f"\n--- 首字 {(first or t0) - t0:.2f}s | {n} tokens | {n / dt if dt else 0:.1f} tok/s ---")


def ensure_cloudflared() -> Path:
    bin_path = Path("/content/cloudflared")
    if not bin_path.is_file():
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            bin_path,
        )
        bin_path.chmod(0o755)
    return bin_path


def step_tunnel(api_key: str) -> tuple[subprocess.Popen, list[str], str]:
    log("=== 5. Cloudflare 隧道 ===")
    subprocess.run(["pkill", "-f", "cloudflared"], check=False)
    time.sleep(1)
    cf = ensure_cloudflared()
    tlog_path = Path("/content/cloudflared.log")
    tlog = open(tlog_path, "w")

    cf_token, cf_host = get_secret("CF_TUNNEL_TOKEN"), get_secret("CF_HOSTNAME")
    if cf_token and cf_host:
        tunnel_cmd = [
            str(cf),
            "tunnel",
            "--no-autoupdate",
            "--url",
            f"http://127.0.0.1:{PORT}",
            "run",
            "--token",
            cf_token,
        ]
        tunnel = subprocess.Popen(tunnel_cmd, stdout=tlog, stderr=subprocess.STDOUT)
        public_url = f"https://{cf_host}"
        for _ in range(30):
            if "Registered tunnel connection" in tlog_path.read_text(errors="ignore"):
                break
            time.sleep(1)
        else:
            log("固定隧道可能没连上，日志：")
            run("tail -n 20 /content/cloudflared.log", check=False)
            public_url = ""
    else:
        log("⚠️ 没读到 secrets.json（CF_TUNNEL_TOKEN / CF_HOSTNAME），使用临时 trycloudflare 地址")
        tunnel_cmd = [
            str(cf),
            "tunnel",
            "--no-autoupdate",
            "--url",
            f"http://127.0.0.1:{PORT}",
        ]
        tunnel = subprocess.Popen(tunnel_cmd, stdout=tlog, stderr=subprocess.STDOUT)
        public_url = ""
        for _ in range(60):
            m = re.search(
                r"https://[a-z0-9-]+\.trycloudflare\.com",
                tlog_path.read_text(errors="ignore"),
            )
            if m:
                public_url = m.group(0)
                break
            time.sleep(1)
        if not public_url:
            log("隧道没起来，日志：")
            run("tail -n 20 /content/cloudflared.log", check=False)

    if public_url:
        fixed = bool(cf_token and cf_host and get_secret("LLM_API_KEY"))
        log("✅ 固定地址 + 固定 key，本地 .env 不用改\n" if fixed else "把下面写入本地 .env：\n")
        log(f"COLAB_LLM_URL={public_url}/v1")
        if not fixed:
            log(f"COLAB_LLM_KEY={api_key}")
        log(f"COLAB_LLM_MODEL={ALIAS}")
        time.sleep(5)
        try:
            req = urllib.request.Request(
                public_url + "/v1/models",
                headers={
                    "Authorization": "Bearer " + api_key,
                    "User-Agent": "colab-llm/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read())
                log(f"公网自检: {r.status} {data['data'][0]['id']}")
        except Exception as e:
            log(f"公网自检失败（可再等几十秒）: {e}")
    return tunnel, tunnel_cmd, public_url or ""


def step_monitor(server: subprocess.Popen, tunnel: subprocess.Popen, tunnel_cmd: list[str]) -> None:
    log("=== 6. 保活监控（Ctrl+C / 停掉 exec 才会结束）===")
    tlog = Path("/content/cloudflared.log")
    while True:
        msgs = []
        if server.poll() is not None:
            msgs.append("llama-server 退出")
        if tunnel.poll() is not None:
            msgs.append("隧道退出，尝试重启")
            tunnel = subprocess.Popen(
                tunnel_cmd,
                stdout=open(tlog, "a"),
                stderr=subprocess.STDOUT,
            )
        stamp = time.strftime("%H:%M")
        if msgs:
            log(f"{stamp} ⚠️ {'；'.join(msgs)}")
        else:
            log(f"{stamp} llama-server + 隧道正常")
        time.sleep(300)


def main() -> None:
    # 只认 SERVE_* 环境变量（由 serve.sh → colab exec --env 注入）
    test = _flag("SERVE_TEST", "--test")
    test_gpu = _flag("SERVE_TEST_GPU", "--test-gpu")
    chat = _flag("SERVE_CHAT", "--chat")
    no_monitor = _flag("SERVE_NO_MONITOR", "--no-monitor")
    model_dir = os.environ.get("SERVE_MODEL_DIR", "").strip() or None
    model_file = os.environ.get("SERVE_MODEL_FILE") or None

    log(
        f"[serve] flags test={test} test_gpu={test_gpu} chat={chat} "
        f"no_monitor={no_monitor} model_dir={model_dir!r} model_file={model_file!r}"
    )
    configure(
        test=test,
        test_gpu=test_gpu,
        model_dir=model_dir,
        model_file=model_file,
        drive_mount=os.environ.get("SERVE_DRIVE_MOUNT"),
        models_dir=os.environ.get("SERVE_MODELS_DIR"),
        local_models=os.environ.get("SERVE_LOCAL_MODELS"),
    )
    log(f"[serve] 使用模型 Drive={DRIVE_DIR.name}/{FILE}  alias={ALIAS}")
    if USE_CPU_SERVER:
        log("🧪 test：CPU 模式（预编译 llama-server，-ngl 0）")
    elif TEST_MODE:
        log("🧪 test-gpu：CUDA 预编译 llama-server，-ngl 99，小模型")

    step_copy_model()
    step_build_llama()
    server, api_key = step_start_server()
    if chat or TEST_MODE:
        step_chat(api_key)
    tunnel, tunnel_cmd, _url = step_tunnel(api_key)
    if no_monitor:
        log("已跳过监控。用完请 colab stop，或手动 pkill llama-server/cloudflared")
        return
    try:
        step_monitor(server, tunnel, tunnel_cmd)
    except KeyboardInterrupt:
        log("监控结束（进程仍在后台跑；要释放资源请 colab stop）")


# colab exec -f 把本文件整段塞进 kernel 执行，不保证 __name__=="__main__"
# （只有 colab run 会显式设置）。所以无条件调用。
main()
