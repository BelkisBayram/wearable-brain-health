#!/usr/bin/env bash
# Official source (Turkish Ministry of Health): https://acikveri.saglik.gov.tr/Home/DataSetDetail/1
# This script fetches the same PNG slices from a public GitHub mirror, at a fixed commit.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=a945145218251f7ababd7f0d23a6f2ef00f92e8f
[ -d data/teknofest/Normal/PNG ] && { echo "data/ already there"; exit 0; }
rm -rf data/_mirror && mkdir -p data
git clone -q --filter=blob:none --no-checkout https://github.com/fragan7dsouza/Inspirante-brainstroke data/_mirror
git -C data/_mirror sparse-checkout set --no-cone '/data/teknofest/'
git -C data/_mirror checkout -q "$COMMIT"
mv data/_mirror/data/teknofest data/teknofest
rm -rf data/_mirror
for c in Normal Ischemia Bleeding; do echo "$c: $(ls data/teknofest/$c/PNG | wc -l)"; done
