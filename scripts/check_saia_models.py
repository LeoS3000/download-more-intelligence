"""Listet verfügbare Modelle am GWDG Academic Cloud SAIA-Endpunkt auf."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv


def main() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    api_key = os.environ.get("SAIA_API_KEY", "").strip()
    base_url = os.environ.get("SAIA_BASE_URL", "https://chat-ai.academiccloud.de/v1").strip().rstrip("/")
    if not api_key:
        raise SystemExit("Fehler: SAIA_API_KEY ist nicht gesetzt (.env prüfen).")

    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    resp = httpx.get(f"{base_url}/models", headers=headers, timeout=30.0)
    resp.raise_for_status()
    payload = resp.json()
    models = sorted(
        (m.get("id", "") for m in payload.get("data", []) if m.get("id")),
        key=str.lower,
    )
    print(f"SAIA-Endpunkt: {base_url}")
    print(f"Verfügbare Modelle ({len(models)}):")
    for model_id in models:
        print(f"  - {model_id}")


if __name__ == "__main__":
    main()
