#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$HERE/src:${PYTHONPATH:-}"
python -m vldata run --config "${1:-$HERE/configs/pipeline.yaml}" \
    --report "${2:-runs/last_report.json}"
