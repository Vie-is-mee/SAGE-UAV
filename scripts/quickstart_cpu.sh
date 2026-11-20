#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q tests/
python scripts/demo_cpu.py --n-scenes 30 --budget 4 --seed 2026 --out results/cpu_pilot
