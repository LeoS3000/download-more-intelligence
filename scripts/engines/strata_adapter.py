"""Adapter für Niko1221/Strata (v0.2.36) auf Tesla T4 (sm_75).

STRATA_SM75_PERF=1 ist ab v0.2.23 auf sm_75 per Default aktiv (=0 für A/B-Ablation).
Unterstützt .strata-Packs sowie GGUF mit optionalem --ple-gguf (Shard 2).
"""

from __future__ import annotations

from pathlib import Path

from .base import EngineAdapter, EngineSpec


class StrataAdapter(EngineAdapter):
    name = "strata"
    default_version = "v0.2.36"

    def validate_spec(self, spec: EngineSpec) -> tuple[bool, str]:
        if spec.lane == "legacy_2k":
            return False, "Strata unterstützt keine historischen 2021-2023 Dense-Modelle."
        return True, ""

    def build_command(self, spec: EngineSpec) -> tuple[list[str], dict[str, str], str]:
        exe = str(self.bin_dir / "strata")
        sm75_perf = spec.extra_env.get("STRATA_SM75_PERF", "1")
        env = {"STRATA_SM75_PERF": sm75_perf}
        cmd = [
            exe,
            "launch",
            "--no-tui",
            "--yes",
            "--model",
            spec.model_path,
            "--port",
            str(spec.port),
            "--context",
            str(spec.context_size),
            "--kv",
            "int8",
            "--vision",
            "off",
        ]
        if spec.ple_gguf:
            cmd.extend(["--ple-gguf", spec.ple_gguf])
        cmd.extend(spec.extra_args)
        flags = f"STRATA_SM75_PERF={sm75_perf} --kv int8 --vision off --context {spec.context_size}"
        return cmd, env, flags

    @staticmethod
    def split_qwen4_gguf_commands(
        scripts_dir: Path,
        src_gguf: Path,
        out_dir: Path,
    ) -> list[list[str]]:
        """Hilfsfunktion für qwen4_split_gguf.py + iq_pack.py bei nicht-.strata Qwen4-GGUFs."""
        return [
            ["python3", str(scripts_dir / "qwen4_split_gguf.py"), str(src_gguf), "--out", str(out_dir)],
            ["python3", str(scripts_dir / "iq_pack.py"), str(out_dir)],
        ]
