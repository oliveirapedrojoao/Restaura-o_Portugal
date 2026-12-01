#!/usr/bin/env bash
# Descomprime o corpus versionado (data/corpus/*.zip) para work/raw/ — um .txt por Diário.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/raw
for z in data/corpus/dan_leg*.zip; do unzip -oq "$z" -d work/raw; done
echo "$(ls work/raw | wc -l) diários em work/raw"
