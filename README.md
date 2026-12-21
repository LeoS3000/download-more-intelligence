# Download More Intelligence

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LeoS3000/download-more-intelligence/blob/main/full_run_colab.ipynb)

Forschungsprojekt (Leuphana Universität): **Unter welchen Bedingungen stellen lokal ausführbare Sprachmodelle auf ressourcenbeschränkter Hardware eine praktikable Alternative zu frontier LLMs für dokumentengestützte Büroaufgaben dar?** — erweitert um eine historische Intelligence-Density- & Engine-Matrix (`2021–2026`, `Tesla T4 High-RAM`).

## Schnellstart in der Google-Colab-Weboberfläche
1. Auf den **Open In Colab**-Button oben klicken (keine CLI, kein SSH nötig).
2. In Colab **`Laufzeit → Laufzeittyp ändern → T4 GPU + Hoher Arbeitsspeicher (High-RAM, ~51 GB)`** wählen.
3. Optional `HF_TOKEN` und `SAIA_API_KEY` in den **Colab Secrets** hinterlegen.
4. Zellen 1–7 der Reihe nach starten — Code wird automatisch per `git pull` synchronisiert, während Daten, Binaries & Checkpoints auf **Google Drive** liegen.

## Aufbau
- `full_run_colab.ipynb` — Interaktives Haupt-Notebook (`# @param`-Formulare, Hardware-Guard, Checkpointing, Plots)
- `scripts/build_hard_qa_suite.py` — Deterministische QA-Suite (`0 % Coding`) + Offline-Wikimedia-Korpus für `FRAMES`
- `scripts/engines/` — Adapter für `Strata`, `ninfer-all` (`.tar.zst.001`), `tinycoder-inference` (`tinycoder-openai`), `ik_llama.cpp`, `ExLlamaV3/TabbyAPI`, `llama.cpp` und `hf_openai_bridge.py` (`2021–2022`)
- `scripts/micro_qa_harness.py` — Optionales Offline-`pi`-Style Read-Only-QA-Harness (Lane 2: `search_docs`, `read_chunk`, AST-`calc`)
- `scripts/run_full_engine_benchmark.py` — Orchestrator für Phase A, Phase B und Lane 2
- `scripts/evaluate_hard_qa.py` — Exakte MCQ-Auswertung (`LongBench-v2`, `MMLU-Pro`) + Integration des SAIA-Judges

## Lokale Tests
```bash
pytest tests/
```

## Datenschutz & Daten
Dieses Repository enthält **ausschließlich Code, Notebook und Konfigurationen**. `.env`, API-Keys, Rohdatensätze, Modellgewichte und Run-Checkpoints sind per `.gitignore` ausgeschlossen und liegen lokal bzw. auf Google Drive.
