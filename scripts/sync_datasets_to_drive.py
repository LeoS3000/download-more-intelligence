"""Lädt ausgewählte Benchmark-Datasets direkt als kompakte Parquet-/Tar.gz-Dateien
in ein Zielverzeichnis (z. B. Google Drive unter /content/drive/MyDrive/...).

Gedacht für den Server-zu-Server-Download auf Google Colab nach `colab drivemount`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SourceCandidate:
    """Ein konkreter Hugging-Face-Quellkandidat für einen Dataset-Split."""

    repo: str
    config: str | None
    split: str
    target_name: str
    data_files: str | None = None


@dataclass(frozen=True)
class GitRepoSpec:
    """Konfiguration für ein als .tar.gz zu sicherndes Git-Repository."""

    key: str
    category: str
    description: str
    repo_url: str


@dataclass(frozen=True)
class DatasetSpec:
    """Konfiguration eines Benchmark-Datasets oder einer Policy-Ausnahme."""

    key: str
    category: str
    description: str
    sources: tuple[SourceCandidate, ...] = ()
    gated: bool = False
    policy_skip_reason: str | None = None


DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        key="cuad_ragbench",
        category="1. Informationsextraktion (EN)",
        description="CUAD-Teilmenge aus RAGBench (Verträge, native Parquet)",
        sources=(
            SourceCandidate("galileo-ai/ragbench", "cuad", "test", "test"),
            SourceCandidate("galileo-ai/ragbench", "cuad", "validation", "validation"),
        ),
    ),
    DatasetSpec(
        key="ragbench_business",
        category="3. Enterprise-RAG (EN)",
        description="RAGBench Business-/Tech-Teilmengen (emanual, finqa, tatqa, techqa)",
        sources=(
            SourceCandidate("galileo-ai/ragbench", "emanual", "test", "emanual_test"),
            SourceCandidate("galileo-ai/ragbench", "finqa", "test", "finqa_test"),
            SourceCandidate("galileo-ai/ragbench", "tatqa", "test", "tatqa_test"),
            SourceCandidate("galileo-ai/ragbench", "techqa", "test", "techqa_test"),
        ),
    ),
    DatasetSpec(
        key="kleister_nda",
        category="1. Informationsextraktion (EN)",
        description="Kleister NDA (Geheimhaltungsverträge, Dev- & Test-Parquet)",
        sources=(
            SourceCandidate("orgrctera/kleister_nda_dev", None, "train", "dev"),
            SourceCandidate("orgrctera/kleister_nda_test", None, "train", "test"),
        ),
    ),
    DatasetSpec(
        key="qmsum",
        category="2. Dokumenten-Zusammenfassung (EN)",
        description="QMSum Meeting-Transkripte (Fallback über LongBench / SCROLLS / mirror)",
        sources=(
            SourceCandidate("zai-org/LongBench", "qmsum", "test", "test"),
        ),
    ),
    DatasetSpec(
        key="financebench",
        category="3. Enterprise-RAG (EN)",
        description="FinanceBench Open Sample (SEC-Filings Q&A)",
        sources=(
            SourceCandidate("virattt/financebench", None, "train", "open_sample"),
        ),
    ),
    DatasetSpec(
        key="germanquad",
        category="4. Deutschsprachiges QA (DE)",
        description="GermanQuAD Test-Split (Wikipedia-Extractive-QA)",
        sources=(
            SourceCandidate("deepset/germanquad", None, "test", "test"),
        ),
    ),
    DatasetSpec(
        key="germandpr",
        category="4. Deutschsprachiges RAG (DE)",
        description="GermanDPR Test-Split (1 Positive + 3 Hard Negatives)",
        sources=(
            SourceCandidate("deepset/germandpr", None, "test", "test"),
        ),
    ),
    DatasetSpec(
        key="avemio_german_rag_easy",
        category="4. Deutschsprachiges RAG (DE)",
        description="Avemio German RAG Easy Benchmark (MIT)",
        sources=(
            SourceCandidate("avemio/German-RAG-LLM-EASY-BENCHMARK", None, "train", "all"),
        ),
    ),
    DatasetSpec(
        key="avemio_german_rag_hard",
        category="4. Deutschsprachiges RAG (DE)",
        description="Avemio German RAG Hard Benchmark (MIT)",
        sources=(
            SourceCandidate("avemio/German-RAG-LLM-HARD-BENCHMARK", None, "train", "all"),
        ),
    ),
    DatasetSpec(
        key="mlsum_de",
        category="4. Deutschsprachige Zusammenfassung (DE)",
        description="MLSUM Deutsch (nur Test-Split über refs/convert/parquet)",
        sources=(
            SourceCandidate("reciTAL/mlsum", "de", "test", "test"),
        ),
    ),
    DatasetSpec(
        key="officeqa",
        category="3. Enterprise-RAG (EN)",
        description="Databricks OfficeQA CSVs/Parquet (gated; automatisch wenn HF_TOKEN gesetzt)",
        gated=True,
    ),
    DatasetSpec(
        key="docile",
        category="1. Informationsextraktion (EN)",
        description="DocILE Business-Dokumente",
        policy_skip_reason=(
            "Übersprungen: Roh-PDFs/Bilder über rossumai/docile umfassen ~10-50+ GB "
            "(bei Bedarf später selektiv nachziehbar)."
        ),
    ),
)

GIT_REPO_SPECS: tuple[GitRepoSpec, ...] = (
    GitRepoSpec(
        key="officebench",
        category="5. Office-Workflows (EN)",
        description="OfficeBench (zlwang-cs/OfficeBench: 300 Tasks, input_files & ground_truth)",
        repo_url="https://github.com/zlwang-cs/OfficeBench.git",
    ),
    GitRepoSpec(
        key="moeve_lmbench",
        category="4. Deutschsprachige Verwaltung (DE)",
        description="MÖVE (Bundesdruckerei-GmbH/moeve-lmbench: Harness & offene Sample-Daten)",
        repo_url="https://github.com/Bundesdruckerei-GmbH/moeve-lmbench.git",
    ),
)

FALLBACK_CANDIDATES: dict[tuple[str, str], tuple[SourceCandidate, ...]] = {
    ("qmsum", "test"): (
        SourceCandidate("tau/scrolls", "qmsum", "validation", "test"),
        SourceCandidate("mattercalm/qmsum", None, "test", "test"),
    ),
    ("mlsum_de", "test"): (
        SourceCandidate("reciTAL/mlsum", "de", "test", "test"),
    ),
    ("avemio_german_rag_easy", "all"): (
        SourceCandidate("avemio/German-RAG-LLM-EASY-BENCHMARK", None, "test", "all"),
    ),
    ("avemio_german_rag_hard", "all"): (
        SourceCandidate("avemio/German-RAG-LLM-HARD-BENCHMARK", None, "test", "all"),
    ),
    ("kleister_nda", "dev"): (
        SourceCandidate("orgrctera/kleister_nda_dev", None, "validation", "dev"),
    ),
}

OFFICEQA_REPOS: tuple[str, ...] = ("databricks/officeqa", "databricks/officeqa-pro-v2")


def default_output_dir() -> Path:
    """Wählt Google Drive auf Colab, sonst lokales Staging-Verzeichnis."""
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        return drive_root / "forschungsmethoden_datasets"
    return Path("data/drive_staging")


def load_env_safely(env_file: Path | None) -> str | None:
    """Lädt Umgebungsvariablen ohne Secrets auszugeben."""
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


def load_hf_split(candidate: SourceCandidate, hf_token: str | None) -> tuple[Any, str]:
    """Lädt einen Split mit automatischem Parquet-Revision-Fallback für datasets>=4."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": candidate.split}
    if hf_token:
        kwargs["token"] = hf_token
    if candidate.data_files:
        kwargs["data_files"] = candidate.data_files

    args = (candidate.repo, candidate.config) if candidate.config else (candidate.repo,)
    try:
        ds = load_dataset(*args, **kwargs)
        return ds, f"{candidate.repo} (config={candidate.config}, split={candidate.split})"
    except Exception as primary_err:
        try:
            ds = load_dataset(*args, revision="refs/convert/parquet", **kwargs)
            return (
                ds,
                f"{candidate.repo} [refs/convert/parquet] "
                f"(config={candidate.config}, split={candidate.split})",
            )
        except Exception as parquet_err:
            raise RuntimeError(
                f"Primärfehler: {primary_err} | Parquet-Fallback: {parquet_err}"
            ) from parquet_err


def sync_source(
    spec: DatasetSpec,
    candidate: SourceCandidate,
    out_dir: Path,
    max_rows: int,
    overwrite: bool,
    hf_token: str | None,
) -> dict[str, Any]:
    """Lädt einen einzelnen Split (ggf. über Fallbacks) und speichert ihn als Parquet."""
    out_file = out_dir / spec.key / f"{candidate.target_name}.parquet"
    if out_file.exists() and not overwrite:
        size_mb = round(out_file.stat().st_size / (1024 * 1024), 3)
        return {
            "target": candidate.target_name,
            "path": str(out_file),
            "status": "skipped_existing",
            "size_mb": size_mb,
        }

    candidates = (candidate,) + FALLBACK_CANDIDATES.get(
        (spec.key, candidate.target_name), ()
    )
    errors: list[str] = []
    if spec.key == "mlsum_de":
        from datasets import load_dataset
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        for repo_id in ("reciTAL/mlsum", "GEM/mlsum"):
            try:
                files = api.list_repo_files(
                    repo_id=repo_id, repo_type="dataset", revision="refs/convert/parquet"
                )
                parquets = [
                    f
                    for f in files
                    if f.lower().endswith(".parquet")
                    and "test" in f.lower()
                    and ("/de/" in f.lower() or "de_" in f.lower() or f.lower().startswith("de/"))
                ]
                if not parquets:
                    parquets = [
                        f for f in files if f.lower().endswith(".parquet") and "test" in f.lower()
                    ]
                if not parquets:
                    errors.append(f"{repo_id}: Keine Test-Parquets unter refs/convert/parquet")
                    continue
                urls = [
                    f"hf://datasets/{repo_id}@refs/convert/parquet/{p}" for p in parquets
                ]
                ds = load_dataset("parquet", data_files=urls, split="train", token=hf_token)
                if "gem_id" in ds.column_names and not any("/de/" in p.lower() for p in parquets):
                    ds = ds.filter(lambda r: "-de-" in str(r.get("gem_id", "")))
                if max_rows > 0 and len(ds) > max_rows:
                    ds = ds.select(range(max_rows))
                out_file.parent.mkdir(parents=True, exist_ok=True)
                ds.to_parquet(str(out_file))
                size_mb = round(out_file.stat().st_size / (1024 * 1024), 3)
                return {
                    "target": candidate.target_name,
                    "path": str(out_file),
                    "status": "ok",
                    "source": f"{repo_id}@refs/convert/parquet ({len(parquets)} Dateien)",
                    "rows": len(ds),
                    "columns": list(ds.column_names),
                    "size_mb": size_mb,
                }
            except Exception as exc:
                errors.append(f"{repo_id}: {exc}")

    for cand in candidates:
        try:
            ds, resolved_source = load_hf_split(cand, hf_token)
            if max_rows > 0 and len(ds) > max_rows:
                ds = ds.select(range(max_rows))
            out_file.parent.mkdir(parents=True, exist_ok=True)
            ds.to_parquet(str(out_file))
            size_mb = round(out_file.stat().st_size / (1024 * 1024), 3)
            return {
                "target": candidate.target_name,
                "path": str(out_file),
                "status": "ok",
                "source": resolved_source,
                "rows": len(ds),
                "columns": list(ds.column_names),
                "size_mb": size_mb,
            }
        except Exception as exc:
            errors.append(f"{cand.repo}: {exc}")

    return {
        "target": candidate.target_name,
        "path": str(out_file),
        "status": "error",
        "error": " || ".join(errors),
        "size_mb": 0.0,
    }


def sync_officeqa(
    out_dir: Path,
    overwrite: bool,
    hf_token: str,
) -> dict[str, Any]:
    """Lädt kompakte CSV/Parquet-Dateien aus databricks/officeqa (ohne riesige Roh-PDFs)."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=hf_token)
    target_dir = out_dir / "officeqa"
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[dict[str, Any]] = []
    errors: list[str] = []

    for repo_id in OFFICEQA_REPOS:
        repo_short = repo_id.split("/")[-1]
        try:
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", token=hf_token)
            tab_files = [
                f for f in files if f.lower().endswith((".csv", ".parquet"))
            ]
            if not tab_files:
                errors.append(f"{repo_id}: Keine CSV/Parquet-Dateien gefunden.")
                continue
            for rel_path in tab_files:
                dest_file = target_dir / repo_short / Path(rel_path).name
                if dest_file.exists() and not overwrite:
                    downloaded.append({
                        "target": f"{repo_short}/{Path(rel_path).name}",
                        "path": str(dest_file),
                        "status": "skipped_existing",
                        "size_mb": round(dest_file.stat().st_size / (1024 * 1024), 3),
                    })
                    continue
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                cached = hf_hub_download(
                    repo_id=repo_id,
                    filename=rel_path,
                    repo_type="dataset",
                    token=hf_token,
                )
                shutil.copy2(cached, dest_file)
                downloaded.append({
                    "target": f"{repo_short}/{Path(rel_path).name}",
                    "path": str(dest_file),
                    "status": "ok",
                    "source": f"{repo_id}:{rel_path}",
                    "size_mb": round(dest_file.stat().st_size / (1024 * 1024), 3),
                })

            if repo_id == "databricks/officeqa-pro-v2":
                corpus_files = [
                    f
                    for f in files
                    if f.startswith("parsed_corpus/") and not f.lower().endswith(".pdf")
                ]
                corpus_tar = target_dir / repo_short / "parsed_corpus.tar.gz"
                if corpus_files and len(corpus_files) <= 2000:
                    if corpus_tar.exists() and not overwrite:
                        downloaded.append({
                            "target": f"{repo_short}/parsed_corpus.tar.gz",
                            "path": str(corpus_tar),
                            "status": "skipped_existing",
                            "size_mb": round(corpus_tar.stat().st_size / (1024 * 1024), 3),
                        })
                    else:
                        from huggingface_hub import snapshot_download

                        with tempfile.TemporaryDirectory(prefix="officeqa_corpus_") as tmp_dir:
                            snap = Path(
                                snapshot_download(
                                    repo_id=repo_id,
                                    repo_type="dataset",
                                    allow_patterns="parsed_corpus/*",
                                    ignore_patterns="*.pdf",
                                    local_dir=tmp_dir,
                                    token=hf_token,
                                )
                            )
                            corpus_tar.parent.mkdir(parents=True, exist_ok=True)
                            with tarfile.open(corpus_tar, "w:gz") as tar:
                                tar.add(snap / "parsed_corpus", arcname="parsed_corpus")
                        downloaded.append({
                            "target": f"{repo_short}/parsed_corpus.tar.gz",
                            "path": str(corpus_tar),
                            "status": "ok",
                            "source": f"{repo_id}:parsed_corpus ({len(corpus_files)} Dateien)",
                            "size_mb": round(corpus_tar.stat().st_size / (1024 * 1024), 3),
                        })
        except Exception as exc:
            errors.append(f"{repo_id}: {exc}")

    total_mb = round(sum(item.get("size_mb", 0.0) for item in downloaded), 3)
    if downloaded and not errors:
        status = "skipped_existing" if all(d["status"] == "skipped_existing" for d in downloaded) else "ok"
    elif downloaded and errors:
        status = "partial_error"
    else:
        status = "error"

    result: dict[str, Any] = {
        "category": "3. Enterprise-RAG (EN)",
        "description": "Databricks OfficeQA CSVs/Parquet (ohne Roh-PDF-Archive)",
        "status": status,
        "splits": downloaded,
        "total_size_mb": total_mb,
    }
    if errors:
        result["error"] = " || ".join(errors)
    return result


def sync_git_repo(
    spec: GitRepoSpec,
    out_dir: Path,
    overwrite: bool,
) -> dict[str, Any]:
    """Klont ein Git-Repo in /tmp und speichert es als einzelnes .tar.gz-Archiv auf Drive."""
    out_file = out_dir / spec.key / f"{spec.key}.tar.gz"
    if out_file.exists() and not overwrite:
        size_mb = round(out_file.stat().st_size / (1024 * 1024), 3)
        return {
            "category": spec.category,
            "description": spec.description,
            "status": "skipped_existing",
            "path": str(out_file),
            "total_size_mb": size_mb,
        }

    with tempfile.TemporaryDirectory(prefix=f"{spec.key}_") as tmp_dir:
        clone_dir = Path(tmp_dir) / spec.key
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", spec.repo_url, str(clone_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "category": spec.category,
                "description": spec.description,
                "status": "error",
                "error": proc.stderr.strip() or proc.stdout.strip(),
                "total_size_mb": 0.0,
            }

        file_count = sum(1 for p in clone_dir.rglob("*") if p.is_file() and ".git" not in p.parts)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_file, "w:gz") as tar:
            tar.add(
                clone_dir,
                arcname=spec.key,
                filter=lambda ti: None if "/.git" in ti.name or ti.name.endswith("/.git") else ti,
            )

    size_mb = round(out_file.stat().st_size / (1024 * 1024), 3)
    return {
        "category": spec.category,
        "description": spec.description,
        "status": "ok",
        "source": spec.repo_url,
        "path": str(out_file),
        "files_archived": file_count,
        "total_size_mb": size_mb,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Lädt Benchmark-Datasets als kompakte Parquet-/Tar.gz-Dateien in Google Drive "
            "oder ein lokales Verzeichnis."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir(),
        help="Zielverzeichnis (Default auf Colab: /content/drive/MyDrive/forschungsmethoden_datasets)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optionaler Pfad zu einer .env-Datei (Fallback: ./.env und /tmp/.bench.env).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Kommagetrennte Liste von Dataset-Keys (z. B. cuad_ragbench,officebench,officeqa)",
    )
    parser.add_argument(
        "--include-gated",
        action="store_true",
        help="Erzwingt Gated-Datasets wie officeqa (wird automatisch aktiv, wenn HF_TOKEN gesetzt ist).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optionales Zeilenlimit je Split (0 = gesamter Split).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Überschreibt bereits existierende Ausgabedateien.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Zeigt den geplanten Sync-Plan ohne Download oder Schreibzugriff.",
    )
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "-f" and sys.argv[2].endswith(".json"):
        return parser.parse_args([])
    return parser.parse_args()


def print_summary(manifest: dict[str, Any]) -> None:
    print(f"\nZielverzeichnis: {manifest['output_dir']}")
    print(f"Modus: {'DRY-RUN' if manifest['dry_run'] else 'EXECUTION'}")
    print("-" * 92)
    print(f"{'Dataset':<24} {'Status':<18} {'Umfang / Hinweis':<34} {'Größe (MB)':>10}")
    print("-" * 92)
    for key, info in manifest["datasets"].items():
        status = info["status"]
        size_mb = info.get("total_size_mb", 0.0)
        if "splits" in info:
            rows = sum(s.get("rows", 0) for s in info["splits"])
            if rows:
                detail = f"{len(info['splits'])} Split(s), {rows} Zeilen"
            else:
                detail = f"{len(info['splits'])} Datei(en)"
        elif "files_archived" in info:
            detail = f"Git-Archiv ({info['files_archived']} Dateien)"
        elif "source" in info:
            detail = info["source"][:34]
        else:
            detail = info.get("reason", "-")[:34]
        print(f"{key:<24} {status:<18} {detail:<34} {size_mb:>10.3f}")
    print("-" * 92)
    print(f"Gesamtgröße: {manifest['total_size_mb']:.3f} MB\n")


def main() -> None:
    args = parse_args()
    load_env_safely(args.env_file)
    only_filter = {x.strip() for x in args.only.split(",") if x.strip()}
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    enable_gated = args.include_gated or bool(hf_token)

    manifest: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(args.output_dir),
        "dry_run": args.dry_run,
        "include_gated": enable_gated,
        "max_rows": args.max_rows,
        "datasets": {},
        "total_size_mb": 0.0,
    }

    for spec in DATASET_SPECS:
        if only_filter and spec.key not in only_filter:
            continue

        if spec.policy_skip_reason:
            manifest["datasets"][spec.key] = {
                "category": spec.category,
                "description": spec.description,
                "status": "skipped_policy",
                "reason": spec.policy_skip_reason,
                "total_size_mb": 0.0,
            }
            continue

        if spec.gated:
            if not enable_gated or not hf_token:
                manifest["datasets"][spec.key] = {
                    "category": spec.category,
                    "description": spec.description,
                    "status": "skipped_gated",
                    "reason": "Gated Dataset: HF_TOKEN erforderlich.",
                    "total_size_mb": 0.0,
                }
                continue
            if args.dry_run:
                manifest["datasets"][spec.key] = {
                    "category": spec.category,
                    "description": spec.description,
                    "status": "planned",
                    "splits": [{"target": r} for r in OFFICEQA_REPOS],
                    "total_size_mb": 0.0,
                }
                continue
            print(f"[{spec.key}] Lade Gated-CSVs/Parquet mit HF_TOKEN ...")
            res = sync_officeqa(args.output_dir, args.overwrite, hf_token)
            manifest["datasets"][spec.key] = res
            manifest["total_size_mb"] = round(
                manifest["total_size_mb"] + res.get("total_size_mb", 0.0), 3
            )
            continue

        if args.dry_run:
            planned_splits = [
                {
                    "target": s.target_name,
                    "repo": s.repo,
                    "config": s.config,
                    "split": s.split,
                    "path": str(args.output_dir / spec.key / f"{s.target_name}.parquet"),
                    "status": "planned",
                }
                for s in spec.sources
            ]
            manifest["datasets"][spec.key] = {
                "category": spec.category,
                "description": spec.description,
                "status": "planned",
                "splits": planned_splits,
                "total_size_mb": 0.0,
            }
            continue

        split_results: list[dict[str, Any]] = []
        for cand in spec.sources:
            print(f"[{spec.key}] Lade {cand.target_name} ({cand.repo}) ...")
            res = sync_source(
                spec=spec,
                candidate=cand,
                out_dir=args.output_dir,
                max_rows=args.max_rows,
                overwrite=args.overwrite,
                hf_token=hf_token,
            )
            split_results.append(res)

        statuses = {r["status"] for r in split_results}
        if "error" in statuses and statuses == {"error"}:
            agg_status = "error"
        elif "error" in statuses:
            agg_status = "partial_error"
        elif statuses == {"skipped_existing"}:
            agg_status = "skipped_existing"
        else:
            agg_status = "ok"

        total_mb = round(sum(r.get("size_mb", 0.0) for r in split_results), 3)
        manifest["datasets"][spec.key] = {
            "category": spec.category,
            "description": spec.description,
            "status": agg_status,
            "splits": split_results,
            "total_size_mb": total_mb,
        }
        manifest["total_size_mb"] = round(manifest["total_size_mb"] + total_mb, 3)

    for repo_spec in GIT_REPO_SPECS:
        if only_filter and repo_spec.key not in only_filter:
            continue
        if args.dry_run:
            manifest["datasets"][repo_spec.key] = {
                "category": repo_spec.category,
                "description": repo_spec.description,
                "status": "planned",
                "source": repo_spec.repo_url,
                "total_size_mb": 0.0,
            }
            continue
        print(f"[{repo_spec.key}] Klone und archiviere {repo_spec.repo_url} ...")
        res = sync_git_repo(repo_spec, args.output_dir, args.overwrite)
        manifest["datasets"][repo_spec.key] = res
        manifest["total_size_mb"] = round(
            manifest["total_size_mb"] + res.get("total_size_mb", 0.0), 3
        )

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Manifest gespeichert unter: {manifest_path}")

    print_summary(manifest)


if __name__ == "__main__":
    main()
