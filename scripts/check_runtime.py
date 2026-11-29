"""Colab 运行时可用性预检：在复制/下载大模型之前判断 GPU/内存/磁盘是否够用。

用法（notebook 里挂载 Drive 之后）::

    import sys
    sys.path.insert(0, "/content/drive/MyDrive/models")
    from check_runtime import require

    info = require(
        model_name="Qwen3.8-27B Q8_0",
        model_path="/content/drive/MyDrive/models/.../xxx.gguf",  # 有本地文件时按体积估算
        # 或直接给下限：
        # min_vram_gb=92, min_ram_gb=140, need_disk_gb=100,
        hint="请换成 G4 / A100 / H100",
    )

不够会 raise RuntimeError，不会开始下载。
也可命令行：python check_runtime.py --min-vram 40 --model-name demo
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass


@dataclass
class RuntimeInfo:
    gpu_name: str
    vram_gb: float
    ram_gb: float
    free_disk_gb: float


def _ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    except (ValueError, OSError, AttributeError):
        # Windows / 非 POSIX：尽量读；Colab 是 Linux，一般走不到这里
        return 0.0


def probe(disk_path: str = "/content") -> RuntimeInfo:
    """读取当前 GPU 名、显存、系统内存、磁盘剩余。无 GPU 时抛 RuntimeError。"""
    try:
        line = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ]
            )
            .decode()
            .strip()
            .split("\n")[0]
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError(
            "❌ 没检测到 GPU。请「代码执行程序 → 更改运行时类型」选 GPU 运行时"
        ) from e

    gpu_name, vram_mib = [x.strip() for x in line.rsplit(",", 1)]
    path = disk_path if os.path.isdir(disk_path) else "/"
    return RuntimeInfo(
        gpu_name=gpu_name,
        vram_gb=int(vram_mib) / 1024,
        ram_gb=_ram_gb(),
        free_disk_gb=shutil.disk_usage(path).free / (1024**3),
    )


def require(
    *,
    model_name: str,
    min_vram_gb: float | None = None,
    min_ram_gb: float | None = None,
    need_disk_gb: float | None = None,
    model_path: str | None = None,
    vram_overhead_gb: float = 4.0,
    disk_path: str = "/content",
    hint: str = "请更换运行时类型后再跑。（未开始下载/复制。）",
    ok_message: str = "✅ GPU / 资源够用，可以继续下载或复制模型",
) -> RuntimeInfo:
    """打印当前资源；不满足下限则 raise，满足则返回 RuntimeInfo。

    显存下限：
      - 显式传 ``min_vram_gb``，或
      - 传 ``model_path``（已有 GGUF）→ 文件大小 GB + ``vram_overhead_gb``
    """
    if model_path:
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"找不到模型文件: {model_path}\n"
                "请先用对应的下载步骤把模型放到 Drive / 本机"
            )
        model_gb = os.path.getsize(model_path) / (1024**3)
        if min_vram_gb is None:
            min_vram_gb = model_gb + vram_overhead_gb
        if need_disk_gb is None:
            need_disk_gb = model_gb + 2
        size_note = f"{model_gb:.1f}GB"
    else:
        size_note = "（按配置下限）"
        if min_vram_gb is None:
            raise ValueError("必须提供 min_vram_gb 或 model_path")

    info = probe(disk_path=disk_path)

    # 顺便打一份 nvidia-smi 摘要，方便对照
    try:
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv",
            ],
            check=False,
        )
    except FileNotFoundError:
        pass

    print(f"GPU: {info.gpu_name}  显存 {info.vram_gb:.0f}GB")
    if min_ram_gb is not None:
        print(f"系统内存: {info.ram_gb:.0f}GB  （需要约 ≥{min_ram_gb:.0f}GB）")
    print(
        f"模型: {model_name}  {size_note}  → 至少需要约 {min_vram_gb:.0f}GB 显存"
    )
    if need_disk_gb is not None:
        print(f"本机剩余磁盘: {info.free_disk_gb:.0f}GB  （需要约 ≥{need_disk_gb:.0f}GB）")

    problems: list[str] = []
    if info.vram_gb < min_vram_gb:
        problems.append(
            f"显存不足：需要约 ≥{min_vram_gb:.0f}GB，当前 {info.vram_gb:.0f}GB"
        )
    if min_ram_gb is not None and info.ram_gb < min_ram_gb:
        problems.append(
            f"内存不足：需要约 ≥{min_ram_gb:.0f}GB，当前 {info.ram_gb:.0f}GB"
        )
    if need_disk_gb is not None and info.free_disk_gb < need_disk_gb:
        problems.append(
            f"磁盘不足：需要约 ≥{need_disk_gb:.0f}GB，当前剩余 {info.free_disk_gb:.0f}GB"
        )

    if problems:
        detail = "\n".join(f"   - {p}" for p in problems)
        raise RuntimeError(
            f"❌ 当前运行时跑不了「{model_name}」：\n{detail}\n   {hint}"
        )

    if ok_message:
        print(ok_message)
    return info


def ensure_on_path(
    drive_dir: str = "/content/drive/MyDrive/models",
    raw_url: str = (
        "https://raw.githubusercontent.com/bycode/colab-llm/main/scripts/check_runtime.py"
    ),
) -> str:
    """确保本模块在 ``drive_dir``，并把该目录加入 ``sys.path``。返回文件路径。

    Drive 里已有则直接用；否则尝试从 GitHub raw 拉一份（需已 push）。
    """
    os.makedirs(drive_dir, exist_ok=True)
    path = os.path.join(drive_dir, "check_runtime.py")
    if not os.path.isfile(path):
        import urllib.request

        try:
            urllib.request.urlretrieve(raw_url, path)
            print(f"已从 GitHub 拉取 check_runtime.py → {path}")
        except Exception as e:
            raise RuntimeError(
                "Drive 里没有 check_runtime.py，且无法从 GitHub 下载。\n"
                "请把仓库 scripts/check_runtime.py 复制到 "
                f"{drive_dir}/ 后再跑。\n"
                f"原因: {e}"
            ) from e
    if drive_dir not in sys.path:
        sys.path.insert(0, drive_dir)
    return path


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="检查当前机器能否跑指定显存需求的模型")
    p.add_argument("--model-name", default="(cli)")
    p.add_argument("--min-vram", type=float, required=True)
    p.add_argument("--min-ram", type=float, default=None)
    p.add_argument("--need-disk", type=float, default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--hint", default="请更换 GPU 运行时")
    args = p.parse_args(argv)
    try:
        require(
            model_name=args.model_name,
            min_vram_gb=args.min_vram,
            min_ram_gb=args.min_ram,
            need_disk_gb=args.need_disk,
            model_path=args.model_path,
            hint=args.hint,
        )
    except (RuntimeError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
