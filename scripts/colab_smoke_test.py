"""Smoke-Test für lokale Umgebung und Google-Colab-Runtimes.

Gibt System-, Python-, RAM- und (falls vorhanden) GPU-Informationen als JSON aus.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


def get_ram_gb() -> float | None:
    """Liest den physischen Arbeitsspeicher in GiB aus (Linux & macOS)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    if platform.system() == "Darwin":
        res = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return round(int(res.stdout.strip()) / (1024**3), 2)
    return None


def get_gpu_info() -> list[dict[str, str]]:
    """Fragt nvidia-smi ab, falls eine NVIDIA-GPU verfügbar ist."""
    if not shutil.which("nvidia-smi"):
        return []
    res = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return []
    gpus: list[dict[str, str]] = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "vram": parts[1], "driver": parts[2]})
    return gpus


def main() -> None:
    info = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gib": get_ram_gb(),
        "gpus": get_gpu_info(),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
