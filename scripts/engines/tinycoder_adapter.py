"""Adapter für mgorshkov/tinycoder-inference + mgorshkov/tinycoder-openai.

WICHTIG:
- tinycoder-inference besitzt keine eingebaute HTTP-API; genutzt wird der separate Go-Server
  tinycoder-openai (Build benötigt GCC >= 13, CMake >= 3.26, Go >= 1.22, in Drive gecacht).
- qwen4exp ist aktuell auf 2048 Tokens QSA limitiert -> wird bewusst NICHT in die
  Legacy-2K-Lane gesteckt, sondern nur als Full-Context-Skip ausgewiesen.
"""

from __future__ import annotations

from .base import EngineAdapter, EngineSpec


class TinyCoderAdapter(EngineAdapter):
    name = "tinycoder"
    default_version = "main"

    def validate_spec(self, spec: EngineSpec) -> tuple[bool, str]:
        mid = spec.model_id.lower()
        if "qwen4" in mid and spec.lane == "legacy_2k":
            return False, "qwen4exp wird nicht in der Legacy-2K-Lane getestet (nur 2021-2023 Modelle)."
        if "qwen4" in mid and spec.context_size > 2048:
            return False, "Engine-QSA-Limit 2048 Tokens für qwen4exp — Full-Context übersprungen."
        return True, ""

    def build_command(self, spec: EngineSpec) -> tuple[list[str], dict[str, str], str]:
        exe = str(self.bin_dir / "tinycoder-openai")
        env = {
            "TINYCODER_NGL": spec.extra_env.get("TINYCODER_NGL", "99"),
            "TINYCODER_MOE_CACHE": spec.extra_env.get("TINYCODER_MOE_CACHE", "1"),
            "TINYCODER_KV8": spec.extra_env.get("TINYCODER_KV8", "1"),
        }
        if "inkling" in spec.model_id.lower():
            env["TINYCODER_INKLING_GPU"] = "1"
        cmd = [
            exe,
            "--model",
            spec.model_path,
            "--addr",
            f"127.0.0.1:{spec.port}",
            "--ctx",
            str(spec.context_size),
        ]
        cmd.extend(spec.extra_args)
        flags = " ".join(f"{k}={v}" for k, v in env.items()) + f" --ctx {spec.context_size}"
        return cmd, env, flags
