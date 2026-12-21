"""Automatischer Download, NVMe-Runtime-Entpackung & Drive-Archiv-Cache für Google Colab.

Wichtig (Google Drive FUSE):
- /content/drive/MyDrive/... unterstützt oft weder UNIX-Symlinks noch das Execute-Bit (+x) zuverlässig.
- Deshalb werden alle Binaries auf der schnellen lokalen NVMe-SSD (/tmp/engine_runtime/) entpackt/gebaut
  und als kompakte Archive in Google Drive (/content/drive/MyDrive/forschungsmethoden_engines/archives/)
  gecacht. Beim nächsten Colab-Start werden sie in wenigen Sekunden wiederhergestellt.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from engines.ninfer_adapter import build_extract_shell_cmd, select_ninfer_archive_parts

DEFAULT_CACHE_DIR = Path("/content/drive/MyDrive/forschungsmethoden_engines")
DEFAULT_RUNTIME_DIR = Path("/tmp/engine_runtime")
DEFAULT_OLD_MODELS_DIR = Path("/content/drive/MyDrive/forschungsmethoden_models")

# Kuratierte, verifizierte Modell-Repos für Phase A (Engine-Battle)
RECOMMENDED_MODELS: dict[str, dict[str, Any]] = {
    "Qwen4-35B-A3B-GSQ-RCO": {
        "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        "note": "Phase A Hauptmodell für Strata / ninfer-all / ik_llama / llama.cpp (Standard: Q4_K / IQ4_XS)",
        "allow_patterns": ["*IQ4_XS*.gguf", "*Q4_K_M*.gguf", "*ple*.gguf", "*PLE*.gguf", "*.json", "*.txt"],
    },
    "Bonsai-2.5-Looped": {
        "repo": "WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3",
        "adapter_repo": "WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3",
        "note": "Phase A Looped-Ternär-Anker für ninfer-all",
        "allow_patterns": None,
    },
    "Inkling-2-Mini": {
        "repo": "bartowski/Inkling-2-Mini-GGUF",
        "note": "Phase A für llama.cpp / ik_llama / optional tinycoder (liegt evtl. schon in forschungsmethoden_models/inkling2-mini_q4)",
        "allow_patterns": ["*Q4_K_M*.gguf"],
    },
    "Qwen3.5-9B": {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "note": "Kompakter Dense-Anker (T4 15 GB VRAM)",
        "allow_patterns": ["*Q4_K_M*.gguf"],
    },
}


def _runtime_bin_dir(runtime_dir: Path = DEFAULT_RUNTIME_DIR) -> Path:
    d = runtime_dir / "bin"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _run_checked(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    """Führt einen Subprozess aus und gibt bei Fehlern stdout/stderr sichtbar in Colab aus."""
    res = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        out_tail = "\n".join((res.stdout or "").splitlines()[-40:])
        err_tail = "\n".join((res.stderr or "").splitlines()[-40:])
        raise RuntimeError(
            f"Befehl fehlgeschlagen (rc={res.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{out_tail}\n--- STDERR ---\n{err_tail}"
        )


def _archive_path(cache_dir: Path, name: str) -> Path:
    arch_dir = cache_dir / "archives"
    arch_dir.mkdir(parents=True, exist_ok=True)
    return arch_dir / f"{name}.tar.gz"


def _pack_to_drive(src_dir: Path, arch_file: Path) -> None:
    tmp_arch = Path(f"/tmp/{arch_file.name}")
    with tarfile.open(tmp_arch, "w:gz") as tar:
        tar.add(src_dir, arcname=src_dir.name)
    shutil.copy2(tmp_arch, arch_file)
    tmp_arch.unlink(missing_ok=True)


def _restore_from_drive(arch_file: Path, dest_parent: Path) -> bool:
    if not arch_file.exists():
        return False
    dest_parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(arch_file, "r:gz") as tar:
        tar.extractall(dest_parent)
    return True


def scan_drive_status(
    cache_dir: Path,
    extra_model_dirs: list[Path] | None = None,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
) -> dict[str, Any]:
    """Prüft lokal ausführbare Binaries (/tmp/engine_runtime/bin) sowie Drive-Archive & Modelle."""
    bin_dir = runtime_dir / "bin"
    arch_dir = cache_dir / "archives"
    checks = {
        "strata": (bin_dir / "strata", arch_dir / "strata.tar.gz"),
        "ninfer": (bin_dir / "ninfer-serve", arch_dir / "ninfer.tar.gz"),
        "ik_llama": (bin_dir / "ik-llama-server", arch_dir / "ik_llama.tar.gz"),
        "exllamav3": (bin_dir / "tabbyAPI", arch_dir / "tabbyAPI.tar.gz"),
        "llama_cpp": (bin_dir / "llama-server", arch_dir / "llama_cpp.tar.gz"),
    }
    engines = {
        name: ("ready" if local.exists() else ("cached_on_drive" if arch.exists() else False))
        for name, (local, arch) in checks.items()
    }
    search_dirs = [cache_dir / "models", DEFAULT_OLD_MODELS_DIR, *(extra_model_dirs or [])]
    found_models: dict[str, str] = {}
    for d in search_dirs:
        if not d.exists():
            continue
        for entry in sorted(d.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir() or entry.suffix in (".gguf", ".strata"):
                found_models.setdefault(entry.name, str(entry))
    return {"engines": engines, "models": found_models, "runtime_bin_dir": str(bin_dir)}


def _download_stream(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)


def install_strata(cache_dir: Path, runtime_dir: Path = DEFAULT_RUNTIME_DIR) -> Path:
    bin_dir = _runtime_bin_dir(runtime_dir)
    strata_root = runtime_dir / "strata_data"
    target = bin_dir / "strata"
    arch = _archive_path(cache_dir, "strata")
    if target.exists():
        print(f"  [OK] strata bereit: {target}")
        return target
    if _restore_from_drive(arch, runtime_dir):
        found = list(strata_root.rglob("bin/strata"))
        if found:
            found[0].chmod(0o755)
            if target.is_symlink() or target.exists():
                target.unlink()
            target.symlink_to(found[0])
            print(f"  [OK] strata aus Drive-Archiv wiederhergestellt -> {target}")
            return target
    strata_root.mkdir(parents=True, exist_ok=True)
    installer = Path("/tmp/strata_install.sh")
    print("Lade Strata install.sh von Niko1221/Strata...")
    _download_stream("https://github.com/Niko1221/Strata/releases/latest/download/install.sh", installer)
    env = dict(os.environ)
    env["STRATA_DATA_DIR"] = str(strata_root)
    env["STRATA_BIN_DIR"] = str(bin_dir)
    _run_checked(["sh", str(installer)], env=env)
    _pack_to_drive(strata_root, arch)
    print(f"  [DONE] strata installiert & auf Drive archiviert -> {target}")
    return target


def install_ninfer(
    cache_dir: Path,
    prefer_cuda: str = "12.9",
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
) -> Path:
    bin_dir = _runtime_bin_dir(runtime_dir)
    unpack_dir = runtime_dir / "ninfer"
    target = bin_dir / "ninfer-serve"
    arch = _archive_path(cache_dir, "ninfer")
    if target.exists():
        print(f"  [OK] ninfer-serve bereit: {target}")
        return target
    if _restore_from_drive(arch, runtime_dir):
        found = list(unpack_dir.rglob("ninfer-serve"))
        if found:
            found[0].chmod(0o755)
            if target.is_symlink() or target.exists():
                target.unlink()
            target.symlink_to(found[0])
            print(f"  [OK] ninfer-serve aus Drive-Archiv wiederhergestellt -> {target}")
            return target
    print("Frage neuestes iamwavecut/ninfer-all Release ab...")
    resp = httpx.get(
        "https://api.github.com/repos/iamwavecut/ninfer-all/releases/latest",
        headers={"Accept": "application/vnd.github+json"},
        timeout=30.0,
    )
    resp.raise_for_status()
    rel = resp.json()
    parts = select_ninfer_archive_parts(rel.get("assets", []), prefer_cuda=prefer_cuda)
    if not parts:
        raise RuntimeError(f"Kein passendes Linux-sm75-Archiv in Release {rel.get('tag_name')} gefunden.")
    dl_dir = Path("/tmp/ninfer_dl")
    shutil.rmtree(dl_dir, ignore_errors=True)
    dl_dir.mkdir(parents=True, exist_ok=True)
    local_parts: list[str] = []
    for a in parts:
        dest = dl_dir / a["name"]
        print(f"  Lade {a['name']} ({round(a.get('size', 0) / 1e6, 1)} MB)...")
        _download_stream(a["browser_download_url"], dest)
        local_parts.append(str(dest))
    shutil.rmtree(unpack_dir, ignore_errors=True)
    cmd = build_extract_shell_cmd(local_parts, str(unpack_dir))
    print("  Entpacke .tar.zst Split-Archiv auf lokale NVMe...")
    _run_checked(["bash", "-lc", cmd])
    found = list(unpack_dir.rglob("ninfer-serve"))
    if not found:
        raise FileNotFoundError(f"ninfer-serve nicht in {unpack_dir} gefunden.")
    found[0].chmod(0o755)
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(found[0])
    shutil.rmtree(dl_dir, ignore_errors=True)
    print("  Archiviere ninfer auf Google Drive für zukünftige Sessions...")
    _pack_to_drive(unpack_dir, arch)
    print(f"  [DONE] ninfer-serve ({rel.get('tag_name')}) -> {target}")
    return target


def install_llama_cpp(cache_dir: Path, runtime_dir: Path = DEFAULT_RUNTIME_DIR) -> Path:
    bin_dir = _runtime_bin_dir(runtime_dir)
    unpack_dir = runtime_dir / "llama_cpp"
    target = bin_dir / "llama-server"
    arch = _archive_path(cache_dir, "llama_cpp")
    if target.exists():
        print(f"  [OK] llama-server bereit: {target}")
        return target
    if _restore_from_drive(arch, runtime_dir):
        found = list(unpack_dir.rglob("llama-server"))
        if found:
            found[0].chmod(0o755)
            if target.is_symlink() or target.exists():
                target.unlink()
            target.symlink_to(found[0])
            print(f"  [OK] llama-server aus Drive-Archiv wiederhergestellt -> {target}")
            return target
    print("Frage neuestes b*-Release von ggml-org/llama.cpp ab...")
    resp = httpx.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
        headers={"Accept": "application/vnd.github+json"},
        timeout=30.0,
    )
    resp.raise_for_status()
    chosen_rel = None
    chosen_assets: list[dict[str, Any]] = []
    for rel in resp.json():
        tag = str(rel.get("tag_name", ""))
        if not tag.startswith("b"):
            continue
        assets = rel.get("assets", [])
        main_bin = [a for a in assets if "bin-ubuntu-cuda-12.8-x64.tar.gz" in a["name"] and a["name"].startswith("llama-")]
        cudart = [a for a in assets if "bin-ubuntu-cuda-12.8-x64.tar.gz" in a["name"] and a["name"].startswith("cudart-")]
        if main_bin:
            chosen_rel = rel
            chosen_assets = main_bin[:1] + cudart[:1]
            break
    if not chosen_rel:
        raise RuntimeError("Kein aktuelles llama-*-bin-ubuntu-cuda-12.8-x64.tar.gz Release gefunden.")
    shutil.rmtree(unpack_dir, ignore_errors=True)
    unpack_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = Path("/tmp/llama_dl")
    shutil.rmtree(dl_dir, ignore_errors=True)
    dl_dir.mkdir(parents=True, exist_ok=True)
    for a in chosen_assets:
        dest = dl_dir / a["name"]
        print(f"  Lade {a['name']} ({round(a.get('size', 0) / 1e6, 1)} MB)...")
        _download_stream(a["browser_download_url"], dest)
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(unpack_dir)
    found = list(unpack_dir.rglob("llama-server"))
    if not found:
        raise FileNotFoundError(f"llama-server nicht in {unpack_dir} gefunden.")
    found[0].chmod(0o755)
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(found[0])
    shutil.rmtree(dl_dir, ignore_errors=True)
    print("  Archiviere llama.cpp auf Google Drive für zukünftige Sessions...")
    _pack_to_drive(unpack_dir, arch)
    print(f"  [DONE] llama-server ({chosen_rel.get('tag_name')}) -> {target}")
    return target


def build_ik_llama(cache_dir: Path, runtime_dir: Path = DEFAULT_RUNTIME_DIR) -> Path:
    bin_dir = _runtime_bin_dir(runtime_dir)
    target = bin_dir / "ik-llama-server"
    arch = _archive_path(cache_dir, "ik_llama")
    if target.exists():
        print(f"  [OK] ik-llama-server bereit: {target}")
        return target
    unpack_dir = runtime_dir / "ik_llama"
    if _restore_from_drive(arch, runtime_dir):
        built = unpack_dir / "ik-llama-server"
        if built.exists():
            built.chmod(0o755)
            shutil.copy2(built, target)
            for so_file in unpack_dir.glob("*.so*"):
                shutil.copy2(so_file, bin_dir / so_file.name)
            print(f"  [OK] ik-llama-server aus Drive-Archiv wiederhergestellt -> {target}")
            return target
    src_dir = Path("/tmp/ik_llama_src")
    build_dir = Path("/tmp/ik_llama_build")
    shutil.rmtree(src_dir, ignore_errors=True)
    print("Klone & kompiliere ikawrakow/ik_llama.cpp (CUDA sm_75, ~4-8 min einmalig)...")
    _run_checked(["git", "clone", "--depth", "1", "https://github.com/ikawrakow/ik_llama.cpp.git", str(src_dir)])
    _run_checked([
        "cmake", "-S", str(src_dir), "-B", str(build_dir), "-G", "Ninja",
        "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release",
    ])
    _run_checked(["cmake", "--build", str(build_dir), "--target", "llama-server", "-j"])
    built = build_dir / "bin" / "llama-server"
    if not built.exists():
        found = list(build_dir.rglob("llama-server"))
        if not found:
            raise FileNotFoundError("Gebautes ik_llama llama-server nicht gefunden.")
        built = found[0]
    unpack_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, unpack_dir / "ik-llama-server")
    # Gemeinsame Bibliotheken (z. B. src/libllama.so, examples/mtmd/libmtmd.so, ggml/src/libggml*.so) mitkopieren & archivieren
    for so_file in build_dir.rglob("*.so*"):
        if so_file.is_file():
            shutil.copy2(so_file, unpack_dir / so_file.name)
            shutil.copy2(so_file, bin_dir / so_file.name)
    shutil.copy2(built, target)
    target.chmod(0o755)
    _pack_to_drive(unpack_dir, arch)
    print(f"  [DONE] ik-llama-server gebaut & auf Drive archiviert -> {target}")
    return target


def install_exllamav3(cache_dir: Path, runtime_dir: Path = DEFAULT_RUNTIME_DIR) -> Path:
    bin_dir = _runtime_bin_dir(runtime_dir)
    tabby_dir = bin_dir / "tabbyAPI"
    arch = _archive_path(cache_dir, "tabbyAPI")
    print("Installiere ExLlamaV3 Python-Paket...")
    _run_checked(["pip", "install", "-q", "exllamav3"])
    if not tabby_dir.exists():
        if _restore_from_drive(arch, bin_dir):
            print(f"  [OK] tabbyAPI aus Drive-Archiv wiederhergestellt: {tabby_dir}")
        else:
            print("Klone theroyallab/tabbyAPI...")
            _run_checked(["git", "clone", "--depth", "1", "https://github.com/theroyallab/tabbyAPI.git", str(tabby_dir)])
            _pack_to_drive(tabby_dir, arch)
    _run_checked([
        "pip", "install", "-q", "--no-deps",
        "fastapi-slim>=0.115", "ruamel.yaml", "uvicorn>=0.28.1", "loguru",
        "sse-starlette>=2.2.0", "aiofiles", "aiohttp", "async_lru",
        "httptools>=0.5.0", "uvloop", "psutil",
    ])
    # Kompiliertes exllamav3_ext aus Drive-Cache wiederherstellen, damit kein langer JIT-Rebuild nötig ist
    ext_arch = _archive_path(cache_dir, "exllamav3_ext_cache")
    torch_ext_dir = Path.home() / ".cache" / "torch_extensions"
    if ext_arch.exists():
        _restore_from_drive(ext_arch, torch_ext_dir.parent)
        print(f"  [OK] exllamav3_ext Cache aus Drive wiederhergestellt: {torch_ext_dir}")
    return tabby_dir


def download_hf_model(model_key: str, cache_dir: Path) -> Path:
    # Xet-Backend crasht bei großen Dateien auf Google Drive FUSE ("Background writer channel closed")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    if model_key not in RECOMMENDED_MODELS:
        raise ValueError(f"Unbekanntes Modell: {model_key}. Erlaubt: {sorted(RECOMMENDED_MODELS)}")
    spec = RECOMMENDED_MODELS[model_key]
    dest = cache_dir / "models" / model_key
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Lade {model_key} ({spec['repo']}) -> {dest} ...")
    kwargs: dict[str, Any] = {
        "repo_id": spec["repo"],
        "local_dir": str(dest),
        "token": os.environ.get("HF_TOKEN") or None,
    }
    if spec.get("allow_patterns"):
        kwargs["allow_patterns"] = spec["allow_patterns"]
    snapshot_download(**kwargs)
    if spec.get("adapter_repo"):
        ad_dest = dest / "adapter"
        ad_dest.mkdir(parents=True, exist_ok=True)
        print(f"  Lade Adapter {spec['adapter_repo']} -> {ad_dest} ...")
        snapshot_download(repo_id=spec["adapter_repo"], local_dir=str(ad_dest), token=os.environ.get("HF_TOKEN") or None)
    print(f"  [DONE] {model_key} bereit unter {dest}")
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description="Lädt/prüft Engine-Binaries (NVMe + Drive-Archiv) & Modelle.")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--scan-only", action="store_true")
    p.add_argument("--engines", type=str, default="")
    p.add_argument("--models", type=str, default="")
    args = p.parse_args()

    if args.scan_only:
        import json
        print(json.dumps(scan_drive_status(args.cache_dir), indent=2, ensure_ascii=False))
        return

    installers = {
        "strata": lambda: install_strata(args.cache_dir),
        "ninfer": lambda: install_ninfer(args.cache_dir),
        "llama_cpp": lambda: install_llama_cpp(args.cache_dir),
        "ik_llama": lambda: build_ik_llama(args.cache_dir),
        "exllamav3": lambda: install_exllamav3(args.cache_dir),
    }
    for e in [x.strip().lower() for x in args.engines.split(",") if x.strip()]:
        if e not in installers:
            print(f"  [HINWEIS] Engine '{e}' wird übersprungen.")
            continue
        installers[e]()
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        download_hf_model(m, args.cache_dir)


if __name__ == "__main__":
    main()
