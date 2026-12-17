"""Lightweight weight-only milestone checkpoint hook for CS331 V3 Stage 3 (9,708 iters).

Saves rank-0 model state_dict ONLY (no optimizer state, ~130-150 MB each) at specified
1-indexed iterations (default: 4854, 6472, 8899) into `milestone_iter_{step}.pth` so:
  1. `kaggle/runner.py` cleanup (`iter_*.pth` / `epoch_*.pth`) never deletes milestone files.
  2. Training RNG, optimizer, LR schedule, and primary `iter_9708.pth` are 100% untouched.
  3. Overfitting curve across 4854 -> 6472 -> 8899 -> 9708 can be audited directly on VAL.
"""
import os
from pathlib import Path
from typing import Sequence

import torch
from mmdet.registry import HOOKS
from mmengine.dist import is_main_process
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper


@HOOKS.register_module(force=True)
class MilestoneCheckpointHook(Hook):
    priority = 'VERY_LOW'

    def __init__(self, milestones: Sequence[int] = (4854, 6472, 8899)) -> None:
        self.milestones = {int(m) for m in milestones}

    def after_train_iter(self, runner, batch_idx: int, data_batch=None, outputs=None) -> None:
        # In mmengine IterBasedTrainLoop.run_iter, `after_train_iter` runs BEFORE `self._iter += 1`,
        # so 1-indexed completed iteration count is `runner.iter + 1`.
        step = int(runner.iter) + 1
        if step not in self.milestones or not is_main_process():
            return
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        out_dir = Path(runner.work_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f'milestone_iter_{step}.pth'
        tmp = out_dir / f'.milestone_iter_{step}.pth.tmp'
        meta = {'iter': step}
        if hasattr(runner, 'train_dataloader') and hasattr(runner.train_dataloader.dataset, 'metainfo'):
            meta['dataset_meta'] = dict(runner.train_dataloader.dataset.metainfo)
        torch.save({'state_dict': state, 'meta': meta}, str(tmp))
        os.replace(tmp, target)
        runner.logger.info(f'[MilestoneCheckpointHook] Saved weight-only checkpoint: {target}')
