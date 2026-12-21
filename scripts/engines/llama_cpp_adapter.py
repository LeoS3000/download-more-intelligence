"""Referenz-Anker-Adapter für ggml-org/llama.cpp (>= b13171)."""

from __future__ import annotations

from .base import EngineAdapter, EngineSpec


class LlamaCppAdapter(EngineAdapter):
    name = "llama_cpp"
    default_version = ">=b13171"

    def build_command(self, spec: EngineSpec) -> tuple[list[str], dict[str, str], str]:
        exe = str(self.bin_dir / "llama-server")
        n_cpu_moe = spec.extra_env.get("LLAMA_N_CPU_MOE", "0")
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
