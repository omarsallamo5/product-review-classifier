#!/usr/bin/env bash
# Everything that needs the finished model: imbalance experiment, the Arabic
# explainer PDF, the README results block, the executed notebook, and the zip.
set -u
cd "$(dirname "$0")"
exec 9>/tmp/run_extra.lock
flock -n 9 || { echo "run_extra already running"; exit 0; }
PY=${PY:-python3}

[ -f reports/final_model.json ] || { echo "no final_model.json yet - run run_all.sh first"; exit 1; }

echo "=== IMBALANCE $(date)";  $PY -m src.imbalance_experiment || echo "!! imbalance failed"
echo "=== ARABIC PDF $(date)"; $PY -m src.report_ar || echo "!! report_ar failed"
echo "=== README $(date)";     $PY -m src.build_readme || echo "!! build_readme failed"
echo "=== NOTEBOOK $(date)";   $PY -m src.build_notebook || echo "!! notebook failed"
echo "=== PACKAGE $(date)";    $PY -m src.package || echo "!! package failed"
echo "=== EXTRA DONE $(date)"
