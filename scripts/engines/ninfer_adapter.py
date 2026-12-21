"""Adapter für iamwavecut/ninfer-all (2026-12-21.1) inkl. .tar.zst.001 Split-Archiv-Auswahl."""

from __future__ import annotations

import re
from typing import Any

from .base import EngineAdapter, EngineSpec


def select_ninfer_archive_parts(
    assets: list[dict[str, Any]],
    prefer_cuda: str = "12.9",
) -> list[dict[str, Any]]:
    """Wählt passende Linux-x64-sm75 .tar.zst.* Split-Archive (oder .tar.gz Fallback) in Sortierreihenfolge.

    Upstream (2026-12-21.1) liefert u. a.:
      ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89-...tar.zst.001
      ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-...tar.zst.001
    """
    candidates: list[dict[str, Any]] = []
    for a in assets:
        name = str(a.get("name", ""))
        low = name.lower()
        if "linux" not in low or ("x64" not in low and "x86_64" not in low):
            continue
        if "sm75" not in low and "75" not in low:
            continue
        if not (re.search(r"\.tar\.zst\.\d+$", low) or low.endswith(".tar.zst") or low.endswith(".tar.gz")):
            continue
        candidates.append(a)
    if not candidates:
        return []

    def group_key(name: str) -> str:
        return re.sub(r"\.tar\.zst\.\d+$", ".tar.zst", name)

    groups: dict[str, list[dict[str, Any]]] = {}
    for a in candidates:
        groups.setdefault(group_key(str(a["name"])), []).append(a)

    def score_group(gk: str) -> tuple[int, int, str]:
        low = gk.lower()
        cuda_match = 2 if f"cuda{prefer_cuda}" in low else (1 if "cuda12" in low else 0)
        zst_pref = 1 if ".tar.zst" in low else 0
        return (cuda_match, zst_pref, gk)

    best_key = max(groups.keys(), key=score_group)
    return sorted(groups[best_key], key=lambda x: str(x.get("name", "")))


def build_extract_shell_cmd(part_paths: list[str], dest_dir: str) -> str:
    """Erzeugt den Shell-Befehl zum Entpacken mehrteiliger .tar.zst.* oder .tar.gz Archive."""
    joined = " ".join(f'"{p}"' for p in part_paths)
    if any(re.search(r"\.tar\.zst\.\d+$", p) for p in part_paths):
        return f'mkdir -p "{dest_dir}" && cat {joined} | tar --zstd -xf - -C "{dest_dir}"'
    if part_paths and part_paths[0].endswith(".tar.zst"):
        return f'mkdir -p "{dest_dir}" && tar --zstd -xf {joined} -C "{dest_dir}"'
    return f'mkdir -p "{dest_dir}" && tar -xzf {joined} -C "{dest_dir}"'


class NinferAdapter(EngineAdapter):
    name = "ninfer"
    default_version = "2026-12-21.1"

    def build_command(self, spec: EngineSpec) -> tuple[list[str], dict[str, str], str]:
        exe = str(self.bin_dir / "ninfer-serve")
        expert_res = spec.extra_env.get("NINFER_EXPERT_RESIDENCY", "host")
        ngram_res = spec.extra_env.get("NINFER_NGRAM_RESIDENCY", "disk")
        ngram_io = spec.extra_env.get("NINFER_NGRAM_IO", "buffered")
        cmd = [
            exe,
            spec.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(spec.port),
            "--max-context",
            str(spec.context_size),
            "--expert-residency",
            expert_res,
            "--ngram-residency",
            ngram_res,
            "--ngram-io",
            ngram_io,
            "--kv-resident",
            "auto",
        ]
        if spec.ngram_table:
            cmd.extend(["--ngram-table", spec.ngram_table])
        if spec.loop_adapter:
            cmd.extend(["--loop-adapter", spec.loop_adapter])
        cmd.extend(spec.extra_args)
        flags = (
            f"--expert-residency {expert_res} --ngram-residency {ngram_res} "
            f"--ngram-io {ngram_io} --kv-resident auto --max-context {spec.context_size}"
        )
        return cmd, {}, flags
