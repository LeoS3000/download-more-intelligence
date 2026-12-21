#!/usr/bin/env bash
# Automatischer Bootstrap für Google Colab Tesla T4 High-RAM (aufgerufen aus full_run_colab.ipynb Zelle 2).
# Installiert benötigte Systempakete und stellt gecachte Engine-Binaries aus Google Drive wieder her.
set -euo pipefail

CACHE_DIR="${1:-/content/drive/MyDrive/forschungsmethoden_engines}"
LOG_FILE="${CACHE_DIR}/logs/bootstrap_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${CACHE_DIR}/bin" "${CACHE_DIR}/logs" "${CACHE_DIR}/builds"

echo "Bootstrap startet -> Log: ${LOG_FILE}"

{
  apt-get update -qq
  apt-get install -y -qq zstd ninja-build libcurl4-openssl-dev jq unzip git curl build-essential
} >> "${LOG_FILE}" 2>&1

# Optional: neuere Toolchain für tinycoder-inference (GCC >= 13, CMake >= 3.26, Go >= 1.22)
INSTALL_TINYCODER_DEPS="${INSTALL_TINYCODER_DEPS:-0}"
if [[ "${INSTALL_TINYCODER_DEPS}" == "1" ]]; then
  echo "Installiere tinycoder Build-Abhängigkeiten (cmake/go)..."
  {
    apt-get install -y -qq software-properties-common golang-go
    pip install -q "cmake>=3.26"
  } >> "${LOG_FILE}" 2>&1
fi

# Statusübersicht gecachter Binaries
for bin_name in strata ninfer-serve tinycoder-openai ik-llama-server llama-server; do
  if [[ -x "${CACHE_DIR}/bin/${bin_name}" ]]; then
    echo "  [OK] ${bin_name} (aus Drive-Cache)"
  else
    echo "  [FEHLT] ${bin_name} (wird bei Bedarf heruntergeladen/gebaut)"
  fi
done
if [[ -d "${CACHE_DIR}/bin/tabbyAPI" ]]; then
  echo "  [OK] tabbyAPI (aus Drive-Cache)"
else
  echo "  [FEHLT] tabbyAPI (ExLlamaV3)"
fi

echo "Bootstrap abgeschlossen."
