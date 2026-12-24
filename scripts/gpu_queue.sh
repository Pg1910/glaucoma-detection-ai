#!/usr/bin/env bash
# Runs GPU jobs one after another: two at once spill out of a 4 GB card.
# A failed job is reported and the rest still run.
# usage: scripts/gpu_queue.sh "name|command" "name|command" ...
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
mkdir -p artifacts/logs
for job in "$@"; do
  name="${job%%|*}"; cmd="${job#*|}"
  echo "START $name $(date +%T)"
  if .venv/Scripts/python $cmd > "artifacts/logs/$name.log" 2>&1; then echo "DONE  $name $(date +%T)"; else echo "FAIL  $name $(date +%T)"; tail -n 15 "artifacts/logs/$name.log"; failed=1; fi
done
exit ${failed:-0}
