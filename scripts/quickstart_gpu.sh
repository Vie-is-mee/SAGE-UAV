#!/usr/bin/env bash
set -euo pipefail
# Run on an NVIDIA CUDA notebook/VM with a CUDA-compatible PyTorch version.
# Do NOT use this environment installation blindly with a pre-existing OpenMMLab stack.
python - <<'PY'
import torch
print('Torch:',torch.__version__,'CUDA:',torch.cuda.is_available())
if not torch.cuda.is_available():raise RuntimeError('GPU CUDA not found – use a GPU-enabled runtime')
PY
python -m pip install -U openmim
mim install mmengine
mim install 'mmcv>=2.0.0,<2.2.0'
if [ ! -d mmdetection ]; then git clone https://github.com/open-mmlab/mmdetection.git; fi
python -m pip install -e ./mmdetection
python - <<'PY'
import mmdet,mmcv,mmengine
print('MMDetection',mmdet.__version__,'MMCV',mmcv.__version__,'MMEngine',mmengine.__version__)
PY
# Following lines require the user's VisDrone train/val data to be present.
# python src/visdrone.py --input /path/VisDrone2019-DET-train --output-root ./data/VisDroneCOCO --split train
# python src/visdrone.py --input /path/VisDrone2019-DET-val --output-root ./data/VisDroneCOCO --split val
# python scripts/make_gfl_config.py --mmdet ./mmdetection --dataset-root ./data/VisDroneCOCO --batch-size 2
# cd mmdetection && python tools/train.py configs/custom/gfl_r50_visdrone.py --work-dir work_dirs/uavgen_e1
