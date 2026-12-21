"""Automatischer Download & Drive-Cache für Engine-Binaries und Testmodelle in Google Colab.

Wird direkt aus full_run_colab.ipynb (Zelle 2b) aufgerufen:
- Zeigt zuerst an, welche Binaries & Modelle bereits auf Google Drive liegen.
- Lädt/baut nur die ausgewählten Engines und speichert sie persistent in:
    /content/drive/MyDrive/forschungsmethoden_engines/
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
DEFAULT_OLD_MODELS_DIR = Path("/content/drive/MyDrive/forschungsmethoden_models")

# Kuratierte, verifizierte Modell-Repos für Phase A (Engine-Battle)
RECOMMENDED_MODELS: dict[str, dict[str, Any]] = {
    "Qwen4-35B-A3B-GSQ-RCO": {
        "repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        "note": "Phase A Hauptmodell für Strata / ninfer-all / ik_llama / llama.cpp",
        "allow_patterns": ["*.gguf", "*.json", "*.txt"],
    },
    "Bonsai-2.5-Looped": {
        "repo": "WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3",
        "adapter_repo": "WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3",
        "note": "Phase A Looped-Ternär-Anker für ninfer-all",
        "allow_patterns": None,
    },
    "Inkling-2-Mini": {
        "repo": "bartowski/Inkling-2-Mini-GGUF",
        "note": "Phase A für tinycoder (TINYCODER_INKLING_GPU=1) / llama.cpp / ik_llama",
        "allow_patterns": ["*Q4_K_M*.gguf", "*Q4_K*.gguf"],
    },
    "Qwen3.5-9B": {
        "repo": "unsloth/Qwen3.5-9B-GGUF",
        "note": "Kompakter Dense-Anker (T4 15 GB VRAM)",
        "allow_patterns": ["*Q4_K_M*.gguf"],
    },
}


def scan_drive_status(cache_dir: Path, extra_model_dirs: list[Path] | None = None) -> dict[str, Any]:
    """Prüft, welche Binaries und Modelle bereits auf Google Drive vorhanden sind."""
    bin_dir = cache_dir / "bin"
    engines = {
        "strata": (bin_dir / "strata").exists(),
        "ninfer": (bin_dir / "ninfer-serve").exists(),
        "tinycoder": (bin_dir / "tinycoder-openai").exists(),
        "ik_llama": (bin_dir / "ik-llama-server").exists(),
        "exllamav3": (bin_dir / "tabbyAPI").exists(),
        "llama_cpp": (bin_dir / "llama-server").exists(),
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
    return {"engines": engines, "models": found_models}


def _download_stream(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)


def install_strata(cache_dir: Path) -> Path:
    bin_dir = cache_dir / "bin"
    data_dir = cache_dir / "strata_data"
    bin_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / "strata"
    if target.exists():
        print(f"  [OK] strata bereits gecacht: {target}")
        return target
    installer = Path("/tmp/strata_install.sh")
    print("Lade Strata install.sh von Niko1221/Strata...")
    _download_stream("https://github.com/Niko1221/Strata/releases/latest/download/install.sh", installer)
    env = dict(os.environ)
    env["STRATA_DATA_DIR"] = str(data_dir)
    env["STRATA_BIN_DIR"] = str(bin_dir)
    subprocess.run(["sh", str(installer)], env=env, check=True)
    print(f"  [DONE] strata installiert -> {target}")
    return target


def install_ninfer(cache_dir: Path, prefer_cuda: str = "12.9") -> Path:
    bin_dir = cache_dir / "bin"
    unpack_dir = cache_dir / "builds" / "ninfer"
    target = bin_dir / "ninfer-serve"
    if target.exists():
        print(f"  [OK] ninfer-serve bereits gecacht: {target}")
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
    dl_dir.mkdir(parents=True, exist_ok=True)
    local_parts: list[str] = []
    for a in parts:
        dest = dl_dir / a["name"]
        print(f"  Lade {a['name']} ({round(a.get('size', 0) / 1e6, 1)} MB)...")
        _download_stream(a["browser_download_url"], dest)
        local_parts.append(str(dest))
    shutil.rmtree(unpack_dir, ignore_errors=True)
    cmd = build_extract_shell_cmd(local_parts, str(unpack_dir))
    print("  Entpacke .tar.zst Split-Archiv nach Drive...")
    subprocess.run(["bash", "-lc", cmd], check=True)
    found = list(unpack_dir.rglob("ninfer-serve"))
    if not found:
        raise FileNotFoundError(f"ninfer-serve nicht in {unpack_dir} gefunden.")
    found[0].chmod(0o755)
    bin_dir.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(found[0])
    shutil.rmtree(dl_dir, ignore_errors=True)
    print(f"  [DONE] ninfer-serve ({rel.get('tag_name')}) -> {target}")
    return target


def install_llama_cpp(cache_dir: Path) -> Path:
    bin_dir = cache_dir / "bin"
    unpack_dir = cache_dir / "builds" / "llama_cpp"
    target = bin_dir / "llama-server"
    if target.exists():
        print(f"  [OK] llama-server bereits gecacht: {target}")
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
    bin_dir.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        target.unlink()
    target.symlink_to(found[0])
    shutil.rmtree(dl_dir, ignore_errors=True)
    print(f"  [DONE] llama-server ({chosen_rel.get('tag_name')}) -> {target}")
    return target


def build_ik_llama(cache_dir: Path) -> Path:
    bin_dir = cache_dir / "bin"
    target = bin_dir / "ik-llama-server"
    if target.exists():
        print(f"  [OK] ik-llama-server bereits gecacht: {target}")
        return target
    src_dir = Path("/tmp/ik_llama_src")
    build_dir = Path("/tmp/ik_llama_build")
    shutil.rmtree(src_dir, ignore_errors=True)
    print("Klone & kompiliere ikawrakow/ik_llama.cpp (CUDA sm_75, ~4-8 min einmalig)...")
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ikawrakow/ik_llama.cpp.git", str(src_dir)], check=True)
    subprocess.run(
        [
            "cmake", "-S", str(src_dir), "-B", str(build_dir), "-G", "Ninja",
            "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "--target", "llama-server", "-j"], check=True)
    built = build_dir / "bin" / "llama-server"
    if not built.exists():
        found = list(build_dir.rglob("llama-server"))
        if not found:
            raise FileNotFoundError("Gebautes ik_llama llama-server nicht gefunden.")
        built = found[0]
    bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, target)
    target.chmod(0o755)
    print(f"  [DONE] ik-llama-server -> {target}")
    return target


def install_exllamav3(cache_dir: Path) -> Path:
    tabby_dir = cache_dir / "bin" / "tabbyAPI"
    print("Installiere ExLlamaV3 Python-Paket...")
    subprocess.run(["pip", "install", "-q", "exllamav3"], check=True)
    if not tabby_dir.exists():
        print("Klone theroyallab/tabbyAPI nach Drive...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/theroyallab/tabbyAPI.git", str(tabby_dir)], check=True)
    else:
        print(f"  [OK] tabbyAPI bereits gecacht: {tabby_dir}")
    return tabby_dir


def download_hf_model(model_key: str, cache_dir: Path) -> Path:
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
    p = argparse.ArgumentParser(description="Lädt/prüft Engine-Binaries & Modelle auf Google Drive.")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--scan-only", action="store_true")
    p.add_argument("--engines", type=str, default="", help="Komma-getrennt: strata,ninfer,llama_cpp,ik_llama,exllamav3")
    p.add_argument("--models", type=str, default="", help="Komma-getrennte Keys aus RECOMMENDED_MODELS")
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
            print(f"  [HINWEIS] Engine '{e}' muss manuell gebaut werden (tinycoder: GCC>=13, CMake>=3.26, Go>=1.22).")
            continue
        installers[e]()
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        download_hf_model(m, args.cache_dir)


if __name__ == "__main__":
    main()
