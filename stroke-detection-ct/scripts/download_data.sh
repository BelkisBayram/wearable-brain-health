#!/usr/bin/env bash
# Official source (Turkish Ministry of Health): https://acikveri.saglik.gov.tr/Home/DataSetDetail/1
# This script fetches the same files (DICOM, PNG, radiologist overlays; about 1.5 GB)
# from a public third-party GitHub mirror, at a fixed commit.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=e16576f90e53fb89319024e6873b3330a0e68f0e
IN=data/raw/Brain_Stroke_CT_Dataset
[ -d data/teknofest/Normal/DICOM ] && { echo "data/ already there"; exit 0; }
rm -rf data/_mirror data/teknofest && mkdir -p data
git clone -q --filter=blob:none --no-checkout https://github.com/echo14670/brain-stroke-ct-segmentation data/_mirror
git -C data/_mirror sparse-checkout set --no-cone "/$IN/Normal/" "/$IN/Ischemia/" "/$IN/Bleeding/"
git -C data/_mirror checkout -q "$COMMIT"
mv "data/_mirror/$IN" data/teknofest
rm -rf data/_mirror
for c in Normal Ischemia Bleeding; do echo "$c: $(ls data/teknofest/$c/DICOM | wc -l)"; done
