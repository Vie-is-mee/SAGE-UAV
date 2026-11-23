#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
python -m pytest -q
python -m sage_uav.tv2_cli refine --input demo/tv2/label_cases.json --out experiments/B1/demo_run --mode all
python -m sage_uav.tv2_cli mix --input demo/tv2/mix_manifest.json --out experiments/B2/demo_run --mode all --epochs 6 --steps 10 --batch-size 4 --seed 42 --demo
