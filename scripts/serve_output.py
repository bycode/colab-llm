"""Append account compute units to the service heartbeat in the WSL terminal."""

import os
import re
import subprocess
import sys
from decimal import Decimal


HEARTBEAT = "00:00 llama-server + 隧道正常".encode()
TIME_DIGITS = (0, 1, 3, 4)


def read_balance(colab: str) -> Decimal | None:
    try:
        result = subprocess.run(
            [colab, "usage"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "NO_COLOR": "1"},
            timeout=8,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(rb"^Current balance: *(\d+(?:\.\d+)?) compute units\r?$", result.stdout, re.M)
    return Decimal(match[1].decode()) if match else None


def is_heartbeat_prefix(fragment: bytes) -> bool:
    return len(fragment) <= len(HEARTBEAT) and all(
        48 <= actual <= 57 if index in TIME_DIGITS else actual == expected
        for index, (actual, expected) in enumerate(zip(fragment, HEARTBEAT))
    )


def stream_output(colab: str) -> None:
    starting_balance = read_balance(colab)
    pending = b""
    passthrough = False
    output = sys.stdout.buffer

    # Only buffer a possible heartbeat. Forward chat and other output even before a newline.
    for chunk in iter(lambda: os.read(sys.stdin.fileno(), 65536), b""):
        for part in chunk.splitlines(keepends=True):
            complete = part.endswith(b"\n")
            if passthrough:
                output.write(part)
                passthrough = not complete
            else:
                pending += part
                line = pending.rstrip(b"\r\n")
                candidate = is_heartbeat_prefix(line)
                if complete and candidate and len(line) == len(HEARTBEAT):
                    balance = read_balance(colab)
                    if balance is None:
                        suffix = " | CU 暂不可用"
                    elif starting_balance is None:
                        starting_balance = balance
                        suffix = f" | 剩余 CU {balance:.2f} | 已用 CU 暂不可用"
                    else:
                        used = starting_balance - balance
                        suffix = f" | 剩余 CU {balance:.2f} | 已用 CU {used:.2f}（账号净扣）"
                    pending = line + suffix.encode() + pending[len(line):]
                if complete or not candidate:
                    output.write(pending)
                    pending = b""
                    passthrough = not complete
            output.flush()
    output.write(pending)
    output.flush()


if __name__ == "__main__":
    try:
        stream_output(sys.argv[1])
    except KeyboardInterrupt:
        sys.exit(130)
