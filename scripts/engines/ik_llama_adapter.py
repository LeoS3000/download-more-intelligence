"""Adapter für ikawrakow/ik_llama.cpp (sm_75 / AVX2 Hybrid-MoE & IQK-Quants).

Wichtig gemäß Upstream-README:
- Kein -rtr bei Hybrid-CPU-Offload (--n-cpu-moe / -ot).
- Keine Unsloth _XL Dateien mit f16-Tensoren verwenden.
"""

from __future__ import annotations

from .base import EngineAdapter, EngineSpec


class IkLlamaAdapter(EngineAdapter):
    name = "ik_llama"
    default_version = "main"

    def validate_spec(self, spec: EngineSpec) -> tuple[bool, str]:
        if "-rtr" in spec.extra_args:
            return False, "ik_llama.cpp: -rtr ist bei Hybrid-CPU-Offload nicht zulässig."
        if "_xl" in spec.model_path.lower() and "unsloth" in spec.model_path.lower():
            return False, "ik_llama.cpp: Unsloth _XL f16-Dateien vermeiden (siehe Upstream-README)."
        return True, ""

    def build_command(self, spec: EngineSpec) -> tuple[list[str], dict[str, str], str]:
        exe = str(self.bin_dir / "ik-llama-server")
        n_cpu_moe = spec.extra_env.get("IK_N_CPU_MOE", "0")
        cmd = [
            exe,
            "-m",
            spec.model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(spec.port),
            "-c",
            str(spec.context_size),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
        ]
        if int(n_cpu_moe) > 0:
            cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
        cmd.extend(spec.extra_args)
        flags = f"-ngl 99 -fa on -ctk q8_0 -ctv q8_0 --n-cpu-moe {n_cpu_moe} -c {spec.context_size}"
        return cmd, {}, flags
