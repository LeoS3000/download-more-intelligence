"""Adapter für turboderp-org/exllamav3 (v1.7.0) + TabbyAPI (EXL3 Trellis-Quants auf sm_75)."""

from __future__ import annotations

from pathlib import Path

from .base import EngineAdapter, EngineSpec


class ExLlamaV3Adapter(EngineAdapter):
    name = "exllamav3"
    default_version = "v1.7.0"

    def validate_spec(self, spec: EngineSpec) -> tuple[bool, str]:
        if spec.model_path.lower().endswith(".gguf"):
            return False, "ExLlamaV3 benötigt EXL3-Modellordner (keine .gguf-Datei)."
        return True, ""

    def build_command(self, spec: EngineSpec) -> tuple[list[str], dict[str, str], str]:
        cache_mode = spec.extra_env.get("EXL3_CACHE_MODE", "Q8")
        tabby_dir = self.bin_dir / "tabbyAPI"
        mp = Path(spec.model_path).resolve()
        cmd = [
            "python3",
            str(tabby_dir / "main.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(spec.port),
            "--disable-auth",
            "true",
            "--model-dir",
            str(mp.parent),
            "--model-name",
            mp.name,
            "--max-seq-len",
            str(spec.context_size),
            "--cache-mode",
            cache_mode,
        ]
        cmd.extend(spec.extra_args)
        flags = f"EXL3 cache_mode={cache_mode} max_seq_len={spec.context_size}"
        return cmd, {}, flags
