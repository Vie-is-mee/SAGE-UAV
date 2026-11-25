#!/usr/bin/env bash
set -euo pipefail
python -m pytest -q tests
python -m scripts.build_synthetic_cpu_case
python scripts/compare_regions_v2.py --coco data/synthetic_unit_case/coco_train_synthetic.json --max-images 40 --budget 3 --size 256 --out results/member1_cpu_synthetic_regions
python scripts/split_train_fit_monitor.py --coco-train data/synthetic_unit_case/coco_train_synthetic.json --out data/synthetic_unit_case/split --monitor-fraction .2
python scripts/mine_train_monitor.py --coco data/synthetic_unit_case/split/instances_train_monitor.json --predictions data/synthetic_unit_case/predictions_synthetic.json --monitor-ids data/synthetic_unit_case/split/monitor_ids.txt --source-split train-monitor --synthetic-predictions --budget 5 --out results/member1_cpu_split_monitor_hardmine
