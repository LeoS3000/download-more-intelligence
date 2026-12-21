"""Lädt kuratierte GGUF-Modelle über Hugging Face direkt in Google Drive
(/content/drive/MyDrive/forschungsmethoden_models/) und löscht Cache-Kopien sofort,
um die Colab-VM-Platte frei zu halten.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Konfiguration eines GGUF-Modells für lokales / Colab-Benchmarking."""

    key: str
    tier: str
    architecture: str
    repos: tuple[str, ...]
    patterns: tuple[str, ...]
    description: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="qwen3.5-4b_q4",
        tier="T4 (16 GB)",
        architecture="Dense 4B",
        repos=("unsloth/Qwen3.5-4B-GGUF",),
        patterns=("*Q4_K_M*.gguf",),
        description="Qwen 3.5 4B Q4_K_M (Klasse S)",
    ),
    ModelSpec(
        key="gemma4-e4b_q4",
        tier="T4 (16 GB)",
        architecture="Dense E4B (QAT)",
        repos=("unsloth/gemma-4-E4B-it-GGUF", "ggml-org/gemma-4-E4B-it-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        description="Gemma 4 E4B Instruct Q4_K_M (Klasse S)",
    ),
    ModelSpec(
        key="qwen3.5-9b_q4",
        tier="T4 (16 GB)",
        architecture="Dense 9B",
        repos=("unsloth/Qwen3.5-9B-GGUF",),
        patterns=("*Q4_K_M*.gguf",),
        description="Qwen 3.5 9B Q4_K_M (Klasse M)",
    ),
    ModelSpec(
        key="qwen3.5-9b_q8",
        tier="T4 (16 GB)",
        architecture="Dense 9B (Q8)",
        repos=("unsloth/Qwen3.5-9B-GGUF",),
        patterns=("*Q8_0*.gguf",),
        description="Qwen 3.5 9B Q8_0 (Quantisierungs-Kontrast H2)",
    ),
    ModelSpec(
        key="gemma4-12b_q4",
        tier="T4 (16 GB)",
        architecture="Dense 12B",
        repos=("unsloth/gemma-4-12b-it-GGUF", "ggml-org/gemma-4-12B-it-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        description="Gemma 4 12B Instruct Q4_K_M (Klasse M)",
    ),
    ModelSpec(
        key="phi4-14b_q4",
        tier="T4 (16 GB)",
        architecture="Dense 14B",
        repos=("unsloth/phi-4-GGUF", "bartowski/phi-4-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        description="Microsoft Phi-4 14B Q4_K_M (Reasoning & Finanzen)",
    ),
    ModelSpec(
        key="granite4-h-small_q4",
        tier="T4 / L4",
        architecture="Hybrid Mamba-2",
        repos=("ibm-granite/granite-4.0-h-small-GGUF", "ibm-granite/granite-4.0-h-tiny-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        description="IBM Granite 4.0 Hybrid Mamba-2 Q4_K_M (Enterprise-RAG)",
    ),
    ModelSpec(
        key="bonsai2.5-27b_q2",
        tier="T4 (16 GB)",
        architecture="Ternary 27B (~1.76-bit)",
        repos=("prism-ml/Ternary-Bonsai-2.5-27B-GGUF",),
        patterns=("*-Q2_0.gguf",),
        description="Ternary Bonsai 2.5 27B Q2_0 (Stock llama.cpp kompatibel)",
    ),
    ModelSpec(
        key="inkling2-mini_q4",
        tier="L4 (24 GB)",
        architecture="Looped MoE 26B",
        repos=("bartowski/Inkling-2-Mini-GGUF", "unsloth/Inkling-2-Mini-GGUF"),
        patterns=("*Q4_K_M*.gguf", "Mainline_Support/*Q4_K*.gguf", "*Q4_K*.gguf"),
        description="Inkling 2 Mini Q4_K_M (Looped MoE 26B)",
    ),
    ModelSpec(
        key="gemma4-26b-a4b_q4",
        tier="L4 (24 GB)",
        architecture="MoE 26B / 3.8B aktiv",
        repos=("unsloth/gemma-4-26B-A4B-it-GGUF", "ggml-org/gemma-4-26B-A4B-it-GGUF"),
        patterns=("*Q4_K_M*.gguf",),
        description="Gemma 4 26B-A4B Instruct Q4_K_M (MoE-Kontrast)",
    ),
)


def default_output_dir() -> Path:
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        return drive_root / "forschungsmethoden_models"
    return Path("data/models_staging")


def load_env_safely(env_file: Path | None) -> str | None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return None
    candidates: list[Path] = []
    if env_file is not None:
        candidates.append(env_file)
    candidates.extend([Path(".env"), Path("/tmp/.bench.env")])
    for path in candidates:
        if path.exists():
            load_dotenv(path, override=False)
            return str(path)
    return None


def select_gguf_files(repo_files: list[str], patterns: tuple[str, ...]) -> list[str]:
    """Wählt GGUF-Dateien anhand der Quant-Patterns aus (ohne mmproj, unterstützt Shards)."""
    ggufs = [
        f
        for f in repo_files
        if f.lower().endswith(".gguf") and "mmproj" not in f.lower() and "imatrix" not in f.lower()
    ]
    for pat in patterns:
        pat_low = pat.lower()
        matches = [
            f
            for f in ggufs
            if fnmatch.fnmatch(f.lower(), pat_low) or fnmatch.fnmatch(Path(f).name.lower(), pat_low)
        ]
        if matches:
            # Wenn sowohl einzelne Dateien als auch Unterordner matchen, bevorzuge kleinste Pfadtiefe
            min_depth = min(len(Path(m).parts) for m in matches)
            shallow = [m for m in matches if len(Path(m).parts) == min_depth]
            return sorted(shallow)
    return []


def sync_single_model(
    spec: ModelSpec,
    out_dir: Path,
    overwrite: bool,
    hf_token: str | None,
) -> dict[str, Any]:
    """Löst GGUF-Dateien dynamisch auf, lädt sie in /tmp und verschiebt sie auf Drive."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=hf_token)
    model_dir = out_dir / spec.key
    errors: list[str] = []

    for repo_id in spec.repos:
        try:
            repo_files = api.list_repo_files(repo_id=repo_id, repo_type="model", token=hf_token)
            selected = select_gguf_files(repo_files, spec.patterns)
            if not selected:
                errors.append(f"{repo_id}: Keine GGUF passend zu {spec.patterns}")
                continue

            model_dir.mkdir(parents=True, exist_ok=True)
            file_infos: list[dict[str, Any]] = []
            # Prüfe Dateigrößen vorab über tree/repo_info falls verfügbar
            size_map: dict[str, int] = {}
            try:
                info = api.model_info(repo_id=repo_id, files_metadata=True, token=hf_token)
                for sib in info.siblings or []:
                    if sib.rfilename and sib.size is not None:
                        size_map[sib.rfilename] = int(sib.size)
            except Exception:
                pass

            for rel_path in selected:
                dest_file = model_dir / Path(rel_path).name
                expected_size = size_map.get(rel_path)
                if (
                    dest_file.exists()
                    and not overwrite
                    and (expected_size is None or dest_file.stat().st_size == expected_size)
                ):
                    file_infos.append({
                        "filename": dest_file.name,
                        "path": str(dest_file),
                        "status": "skipped_existing",
                        "size_gb": round(dest_file.stat().st_size / (1024**3), 3),
                    })
                    continue

                tmp_cache = Path("/tmp/hf_model_cache")
                tmp_cache.mkdir(parents=True, exist_ok=True)
                local_path = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=rel_path,
                        repo_type="model",
                        token=hf_token,
                        cache_dir=str(tmp_cache),
                    )
                )
                shutil.copyfile(local_path, dest_file)
                # Cache sofort leeren, damit die Colab-VM-Platte nicht voll läuft
                shutil.rmtree(tmp_cache, ignore_errors=True)
                file_infos.append({
                    "filename": dest_file.name,
                    "path": str(dest_file),
                    "status": "ok",
                    "size_gb": round(dest_file.stat().st_size / (1024**3), 3),
                })

            total_gb = round(sum(f["size_gb"] for f in file_infos), 3)
            status = (
                "skipped_existing"
                if all(f["status"] == "skipped_existing" for f in file_infos)
                else "ok"
            )
            return {
                "tier": spec.tier,
                "architecture": spec.architecture,
                "description": spec.description,
                "repo": repo_id,
                "status": status,
                "files": file_infos,
                "total_size_gb": total_gb,
            }
        except Exception as exc:
            errors.append(f"{repo_id}: {exc}")

    return {
        "tier": spec.tier,
        "architecture": spec.architecture,
        "description": spec.description,
        "repo": spec.repos[0],
        "status": "error",
        "error": " || ".join(errors),
        "files": [],
        "total_size_gb": 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lädt kuratierte GGUF-Modelle in Google Drive oder ein lokales Verzeichnis."
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--only", type=str, default="", help="Kommagetrennte Model-Keys")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    if len(sys.argv) >= 3 and sys.argv[1] == "-f" and sys.argv[2].endswith(".json"):
        return parser.parse_args([])
    return parser.parse_args()


def print_summary(manifest: dict[str, Any]) -> None:
    print(f"\nModell-Zielverzeichnis: {manifest['output_dir']}")
    print(f"Modus: {'DRY-RUN' if manifest['dry_run'] else 'EXECUTION'}")
    print("-" * 96)
    print(f"{'Model-Key':<22} {'Tier':<12} {'Status':<18} {'Repo':<30} {'Größe (GB)':>10}")
    print("-" * 96)
    for key, info in manifest["models"].items():
        print(
            f"{key:<22} {info['tier']:<12} {info['status']:<18} "
            f"{info.get('repo', '-')[:30]:<30} {info.get('total_size_gb', 0.0):>10.3f}"
        )
    print("-" * 96)
    print(f"Gesamtgröße: {manifest['total_size_gb']:.3f} GB\n")


def main() -> None:
    args = parse_args()
    load_env_safely(args.env_file)
    only_filter = {x.strip() for x in args.only.split(",") if x.strip()}
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(args.output_dir),
        "dry_run": args.dry_run,
        "models": {},
        "total_size_gb": 0.0,
    }

    for spec in MODEL_SPECS:
        if only_filter and spec.key not in only_filter:
            continue
        if args.dry_run:
            manifest["models"][spec.key] = {
                "tier": spec.tier,
                "architecture": spec.architecture,
                "description": spec.description,
                "repo": spec.repos[0],
                "status": "planned",
                "total_size_gb": 0.0,
            }
            continue

        print(f"[{spec.key}] Prüfe & lade {spec.description} ...")
        res = sync_single_model(spec, args.output_dir, args.overwrite, hf_token)
        manifest["models"][spec.key] = res
        manifest["total_size_gb"] = round(
            sum(m.get("total_size_gb", 0.0) for m in manifest["models"].values()), 3
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "models_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "models_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Modell-Manifest gespeichert unter: {manifest_path}")

    print_summary(manifest)


if __name__ == "__main__":
    main()
