#!/usr/bin/env python3
"""在本地电脑从 Hugging Face 下载模型（不经过 Colab）。

用法（仓库根目录、已建 .venv）:
  .\\.venv\\Scripts\\python.exe scripts\\download_models.py --list
  .\\.venv\\Scripts\\python.exe scripts\\download_models.py 03
  .\\.venv\\Scripts\\python.exe scripts\\download_models.py 03 --only mtp
  .\\.venv\\Scripts\\python.exe scripts\\download_models.py 02 03

默认下到仓库 models/（已 gitignore）。要进 Google Drive：
  1) 装 rclone 后:  rclone copy models\\SC117__... drive:models/SC117__... --progress
  2) 或装 Google Drive 桌面版，把下载目录改到「我的云端硬盘\\models」同步文件夹
     .\\.venv\\Scripts\\python.exe scripts\\download_models.py 03 --out "G:\\我的云端硬盘\\models"

需要 .env 里的 HF_TOKEN（减少限流）。Drive 配额要够（03 约 84GB）。
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "models"

# 与 notebooks/01_download_to_drive.ipynb 对齐
PACKS = {
    "02": {
        "title": "Qwen3.8-27B-Uncensored Q8_0 (~29GB)",
        "jobs": [
            {
                "repo": "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF",
                "files": [
                    "Qwen3.8-27B-Uncensored-Q8_0.gguf",
                    "README.md",
                ],
            }
        ],
    },
    "03": {
        "title": "Qwen3.8-Flash-Next IQ3_S + MTP (~84GB)",
        "jobs": [
            {
                "repo": "SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF",
                "files": [
                    "mtp-Qwen3.8-Flash-Next-Q8_0.gguf",
                    "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf",
                    "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf",
                    "README.md",
                ],
            }
        ],
    },
    "04": {
        "title": "GLM-5.3-Flash Maya + LoRA (~96GB)",
        "jobs": [
            {
                "repo": "peasantsmith/GLM-5.3-Flash-Maya-GGUF",
                "files": [
                    "Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf",
                    "Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00002-of-00003.gguf",
                    "Maya-S-v2-IQ2_XXS/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00003-of-00003.gguf",
                    "README.md",
                ],
            },
            {
                "repo": "GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF",
                "files": ["GLM-5.3-Flash-Ablitered2-LoRA-v2.gguf"],
            },
        ],
    },
}

ONLY_ALIASES = {
    "mtp": ["mtp-Qwen3.8-Flash-Next-Q8_0.gguf"],
    "shard1": ["IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf"],
    "shard2": ["IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf"],
}


def load_env():
    env = ROOT / ".env"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip("'\"")
        os.environ.setdefault(k, v)


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def download_one(repo: str, rel: str, dest_root: Path, token: str | None):
    from huggingface_hub import hf_hub_download

    out_dir = dest_root / repo.replace("/", "__")
    out_file = out_dir / rel
    if out_file.is_file() and out_file.stat().st_size > 0:
        print(f"跳过（已存在） {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")
        return out_file

    print(f"\n=== {repo} :: {rel} ===")
    print(f"目标盘剩余 {free_gb(dest_root):.1f} GB → {out_dir}")
    t0 = time.time()
    path = Path(
        hf_hub_download(
            repo,
            rel,
            local_dir=str(out_dir),
            token=token,
        )
    )
    # hub 可能在 local_dir 留下 .cache；成品在 path
    junk = out_dir / ".cache"
    if junk.exists():
        shutil.rmtree(junk, ignore_errors=True)
    print(f"OK {path} ({path.stat().st_size / 1e9:.2f} GB, {time.time() - t0:.0f}s)")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="本机从 HF 下载模型到本地目录（可再同步到 Google Drive）")
    ap.add_argument("packs", nargs="*", help="02 / 03 / 04（可多个）")
    ap.add_argument("--list", action="store_true", help="列出可下载包")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"输出根目录（默认 {DEFAULT_OUT}）")
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        help="只下部分文件：文件名片段，或别名 mtp/shard1/shard2（可多次）",
    )
    args = ap.parse_args(argv)

    if args.list or not args.packs:
        print("可下载：")
        for k, v in PACKS.items():
            print(f"  {k}  {v['title']}")
        if not args.packs:
            print("\n示例: python scripts/download_models.py 03")
            return 0

    bad = [p for p in args.packs if p not in PACKS]
    if bad:
        ap.error(f"未知包 {bad}，可选: {', '.join(PACKS)}")

    load_env()
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        print(f"HF_TOKEN: 已启用（{token[:4]}…{token[-4:] if len(token) > 8 else '***'}）")
    else:
        print("警告: 未找到 HF_TOKEN，匿名下载可能更易限流。请写入仓库 .env")

    try:
        from huggingface_hub import hf_hub_download  # noqa: F401
    except ImportError:
        print("请先: .\\.venv\\Scripts\\pip.exe install -U \"huggingface_hub[hf_transfer]\"", file=sys.stderr)
        return 1

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    out: Path = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {out}  剩余 {free_gb(out):.1f} GB")

    only_needles: list[str] = []
    for item in args.only:
        only_needles.extend(ONLY_ALIASES.get(item, [item]))

    for pack_id in args.packs:
        pack = PACKS[pack_id]
        print(f"\n######## {pack_id} · {pack['title']} ########")
        for job in pack["jobs"]:
            files = job["files"]
            if only_needles:
                files = [f for f in files if any(n in f for n in only_needles)]
                if not files:
                    print(f"（--only 未匹配 {job['repo']}，跳过）")
                    continue
            for rel in files:
                download_one(job["repo"], rel, out, token)

    print("\n完成。目录结构与 Colab 的 MyDrive/models/<owner>__<repo>/ 一致。")
    print("上传 Google Drive 示例（需先 rclone config 配好 drive）:")
    print(f'  rclone copy "{out}" drive:models --progress --transfers 1')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
