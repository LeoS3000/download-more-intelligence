"""Gemeinsame Basis für alle lokalen T4-Inference-Engine-Adapter."""

from __future__ import annotations

import os
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass
class EngineSpec:
    """Konfiguration für einen einzelnen Engine-x-Modell-Lauf."""

    engine: str
    model_id: str
    model_path: str
    port: int = 8080
    context_size: int = 32768
    lane: str = "lane1_single_turn"
    arm: str = "default"
    ple_gguf: str | None = None
    ngram_table: str | None = None
    loop_adapter: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)


@dataclass
class ServerHandle:
    """Laufender lokaler OpenAI-kompatibler Server-Prozess."""

    engine: str
    version: str
    base_url: str
    api_model: str
    flags: str
    process: subprocess.Popen[Any] | None
    log_path: Path | None = None
    stop_cmd: list[str] | None = None

    @property
    def pid(self) -> int:
        return self.process.pid if self.process is not None else 0

    def stop(self, timeout_s: float = 15.0) -> None:
        if self.stop_cmd:
            try:
                subprocess.run(self.stop_cmd, check=False, timeout=timeout_s)
            except Exception:
                pass
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5.0)


def wait_for_openai_health(
    base_url: str,
    timeout_s: float = 300.0,
    proc: subprocess.Popen[Any] | None = None,
    log_path: Path | None = None,
    allow_zero_exit: bool = False,
) -> list[str]:
    """Wartet bis /v1/models antwortet und gibt die gemeldeten Model-IDs zurück."""
    url = base_url.rstrip("/") + "/models"
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            if not (allow_zero_exit and proc.returncode == 0):
                tail = ""
                if log_path and log_path.exists():
                    tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:])
                raise RuntimeError(f"Server vorzeitig beendet (rc={proc.returncode}). Log:\n{tail}")
        try:
            resp = httpx.get(url, timeout=5.0)
            if resp.status_code == 200:
                data = resp.json().get("data", [])
                return [str(m.get("id", "")) for m in data if isinstance(m, dict)]
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise TimeoutError(f"Server nicht erreichbar unter {url} nach {timeout_s}s ({last_err})")


class EngineAdapter(ABC):
    """Abstrakter Adapter für Start/Kommando-Erzeugung einer lokalen Engine."""

    name: str = "base"
    default_version: str = "unknown"

    def __init__(self, bin_dir: Path | None = None, log_dir: Path | None = None) -> None:
        nvme_bin = Path("/tmp/engine_runtime/bin")
        drive_bin = Path("/content/drive/MyDrive/forschungsmethoden_engines/bin")
        if nvme_bin.exists() and any(nvme_bin.iterdir()):
            self.bin_dir = nvme_bin
        else:
            self.bin_dir = bin_dir or drive_bin
        self.log_dir = log_dir or Path("/content/drive/MyDrive/forschungsmethoden_engines/logs")

    def validate_spec(self, spec: EngineSpec) -> tuple[bool, str]:
        """Gibt (ok, grund) zurück. Ermöglicht sauberes Überspringen nicht unterstützter Kombis."""
        return True, ""

    @abstractmethod
    def build_command(self, spec: EngineSpec) -> tuple[list[str], dict[str, str], str]:
        """Erzeugt (cmd_list, env_overrides, flags_summary)."""

    def start(self, spec: EngineSpec, wait_timeout_s: float = 900.0) -> ServerHandle:
        ok, reason = self.validate_spec(spec)
        if not ok:
            raise ValueError(f"[{self.name}] Übersprungen: {reason}")
        cmd, env_ovr, flags = self.build_command(spec)
        env = dict(os.environ)
        env.update(env_ovr)
        env.update(spec.extra_env)
        # Automatisch .so-Verzeichnisse aufgelöster Binaries (z. B. ninfer / llama.cpp auf Drive) einbinden
        exe_path = Path(cmd[0])
        if exe_path.exists():
            resolved_dir = exe_path.resolve().parent
            lib_dirs = [str(resolved_dir)]
            if (resolved_dir / "lib").exists():
                lib_dirs.append(str(resolved_dir / "lib"))
            # Sibling cudart-Verzeichnisse (z. B. llama.cpp Release-Archiv) einbinden, sonst stiller CPU-Fallback
            if resolved_dir.parent.exists():
                for sib in sorted(resolved_dir.parent.glob("cudart*")):
                    if sib.is_dir():
                        lib_dirs.append(str(sib))
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev_ld] if prev_ld else []))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        safe_arm = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{self.name}_{spec.model_id}_{spec.arm}")
        log_path = self.log_dir / f"{safe_arm}.log"
        log_fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{spec.port}/v1"
        allow_zero = bool(getattr(self, "detached_launcher", False))
        stop_cmd = self.build_stop_command(spec) if hasattr(self, "build_stop_command") else None
        try:
            models = wait_for_openai_health(
                base_url,
                timeout_s=wait_timeout_s,
                proc=proc,
                log_path=log_path,
                allow_zero_exit=allow_zero,
            )
        except BaseException:
            if stop_cmd:
                try:
                    subprocess.run(stop_cmd, check=False, timeout=15.0)
                except Exception:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise
        api_model = models[0] if models else spec.model_id
        return ServerHandle(
            engine=self.name,
            version=self.default_version,
            base_url=base_url,
            api_model=api_model,
            flags=flags,
            process=proc,
            log_path=log_path,
            stop_cmd=stop_cmd,
        )


def get_adapter(name: str, bin_dir: Path | None = None, log_dir: Path | None = None) -> EngineAdapter:
    from .exllamav3_adapter import ExLlamaV3Adapter
    from .ik_llama_adapter import IkLlamaAdapter
    from .llama_cpp_adapter import LlamaCppAdapter
    from .ninfer_adapter import NinferAdapter
    from .strata_adapter import StrataAdapter
    from .tinycoder_adapter import TinyCoderAdapter

    registry: dict[str, type[EngineAdapter]] = {
        "strata": StrataAdapter,
        "ninfer": NinferAdapter,
        "ninfer-all": NinferAdapter,
        "tinycoder": TinyCoderAdapter,
        "ik_llama": IkLlamaAdapter,
        "ik_llama.cpp": IkLlamaAdapter,
        "exllamav3": ExLlamaV3Adapter,
        "llama_cpp": LlamaCppAdapter,
        "llama.cpp": LlamaCppAdapter,
    }
    key = name.strip().lower()
    if key not in registry:
        raise ValueError(f"Unbekannte Engine: {name}. Erlaubt: {sorted(registry)}")
    return registry[key](bin_dir=bin_dir, log_dir=log_dir)
