#!/usr/bin/env bash
set -euo pipefail

echo "========================================================================"
echo " AVIC-Monitor: Full Reproducibility Pipeline"
echo "========================================================================"

echo "[1/5] Running quick offline integrity & scalar replay audit..."
python3 scripts/verify_all.py

echo "[2/5] Re-running Tier-2 mechanism, comparator, specificity, threshold, ablation & delay suites (198,000 streams)..."
python3 analysis/run_revision_experiments.py

echo "[3/5] Re-running Tier-3 paired human-AI replay study on CIFAR-10H + ResNet-110 (8,000 streams)..."
python3 analysis/real_data_cifar10h_study.py

echo "[4/5] Re-running double-dissociation controls (C5b, C7b) and regenerating publication vector PDF figures..."
python3 analysis/make_revision_addons_and_figures.py

echo "[5/5] Final post-run verification of all generated CSVs and 3,000-row event traces..."
python3 scripts/verify_all.py

echo "========================================================================"
echo " Reproduction complete. All tables, traces, and figures are up to date."
echo "========================================================================"
