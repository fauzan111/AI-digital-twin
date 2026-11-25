#!/usr/bin/env bash
# Download + unzip the RouteNet-Fermi "all mixed" dataset (BNN-UPC) into data/raw/.
# The server labels the zip text/html and omits its size in HEAD responses, so we resume and size-check.
set -euo pipefail
cd "$(dirname "$0")/.."
URL="https://bnn.upc.edu/download/dataset-v6-all-mixed/"
ZIP="data/raw/all_mixed.zip"
EXPECTED=1652101843
mkdir -p data/raw
if [ ! -f "$ZIP" ] || [ "$(stat -f%z "$ZIP" 2>/dev/null || stat -c%s "$ZIP")" -ne "$EXPECTED" ]; then
  curl -L -C - --retry 5 -o "$ZIP" "$URL"
fi
SIZE=$(stat -f%z "$ZIP" 2>/dev/null || stat -c%s "$ZIP")
[ "$SIZE" -eq "$EXPECTED" ] || { echo "size mismatch: $SIZE != $EXPECTED"; exit 1; }
[ -d data/raw/all_mixed ] || unzip -q "$ZIP" -d data/raw/
echo "dataset ready: data/raw/all_mixed ($(du -sh data/raw/all_mixed | cut -f1))"
