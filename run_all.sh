#!/usr/bin/env bash
# Reproduce the paper from the raw files, stage by stage.
#
#   ./run_all.sh MANIFEST.csv DATA_ROOT [WORK_DIR] [TRANSFORMS.csv]
#
# TRANSFORMS: pinned MSI -> H&E affines (cohort/transforms.csv for the study's cohort);
# without it every slide is registered with VALIS.
# CLASSES=file.csv ./run_all.sh ...  maps other annotation region names onto NTL / CCA / HCC
# (see cohort/classes.example.csv); without it the study's region names apply.
#
# Every stage caches its output in WORK_DIR (default ./work) and skips finished work,
# so the script can be re-run after an interruption. Needs a CUDA GPU (about 10 GB),
# ~60 GB of disk per 50 slides, and Hugging Face access to MahmoodLab/CONCH,
# MahmoodLab/UNI2-h and paige-ai/Virchow2 (accept their terms, then `huggingface-cli login`).
set -euo pipefail
MANIFEST=${1:?manifest CSV}
DATA_ROOT=${2:?folder the manifest paths are relative to}
WORK=${3:-work}
TRANSFORMS=${4:-}
CLASSES=${CLASSES:-}
PY=${PYTHON:-python}
run() { echo "== $*"; $PY -u -m msi_words --work "$WORK" "$@"; }
mkdir -p "$WORK/logs"
{
  run manifest --from "$MANIFEST" --data-root "$DATA_ROOT" ${CLASSES:+--classes "$CLASSES"}
  run msi                         # imzML -> 2,902 nominal masses       (~1-5 min per slide)
  run register ${TRANSFORMS:+--transforms "$TRANSFORMS"}   # .mis + VALIS (or pinned) + annotations + QC
  for model in conch virchow2 uni2_h plip; do
    run encode "$model"           # H&E tiles under every MSI pixel     (GPU, the longest step)
  done
  run preprocess                  # pixel table, features, training sample
  run part-a                      # agreement, MSI -> features, MSI -> clusters (GPU, a few hours)
  run part-b --space conch        # Part B with CONCH, CIs, centring check
  run loco --space conch          # leave one campaign out (needs the campaign column)
  run maps --space conch
  run part-b --space plip         # the same with PLIP as anchor
  run report                      # -> $WORK/results/paper/report.md
} 2>&1 | tee -a "$WORK/logs/run_all.log"
