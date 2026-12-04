"""Optional MMEngine registration for B2 exact-batch sampling.

Requires torch + MMEngine only when imported by an actual GFL training
configuration; CPU checks import tv2_sampler_core instead.
"""
import json
from pathlib import Path
from torch.utils.data import Sampler
from mmengine.dist import get_dist_info
from mmengine.registry import DATA_SAMPLERS
from .tv2_sampler_core import planned_indices


@DATA_SAMPLERS.register_module()
class TV2ScheduleSampler(Sampler):
    def __init__(self, dataset, schedule_path, local_batch_size, seed=None):
        rank, world_size = get_dist_info()
        schedule = json.loads(Path(schedule_path).read_text(encoding='utf-8'))
        self.indices = planned_indices(schedule, dataset, local_batch_size,
                                       rank=rank, world_size=world_size)

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return iter(self.indices)

    def set_epoch(self, epoch):
        # IterBasedTrainLoop uses the full schedule once. Nothing to reshuffle.
        return None
