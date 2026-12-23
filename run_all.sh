#!/usr/bin/env bash
# Full pipeline, one model per process so a single crash cannot lose the run.
# Every step is resumable: finished models are skipped on the next start.
set -u
cd "$(dirname "$0")"
PY=${PY:-python3}

MODELS=("Logistic Regression" "Naive Bayes" "SVM" "Decision Tree" "K-Nearest Neighbours" \
        "Random Forest" "ExtraTrees" "Gradient Boosting" "HistGradientBoosting" \
        "LightGBM" "Neural Network")

echo "=== TRAIN $(date)"
for m in "${MODELS[@]}"; do
  echo "--- $m"
  $PY -m src.train --models "$m" || echo "!! train failed: $m"
done

echo "=== TUNE $(date)"
for m in "${MODELS[@]}"; do
  echo "--- $m"
  $PY -m src.tune --models "$m" || echo "!! tune failed: $m"
done

echo "=== FINALIZE $(date)"
$PY -m src.finalize || echo "!! finalize failed"
$PY -m src.learning_curve || echo "!! learning_curve failed"
$PY -m src.figures || echo "!! figures failed"
echo "=== DONE $(date)"
 -m src.finalize || echo "!! finalize failed"
$PY -m src.learning_curve || echo "!! learning_curve failed"
$PY -m src.figures || echo "!! figures failed"
echo "=== DONE $(date)"
