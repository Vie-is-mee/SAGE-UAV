"""TV2 B2 schedule -> exact MMEngine dataset indices (CPU-testable).

The training dataset must be ConcatDataset([TRAIN-FIT CocoDataset,
SYNTHETIC CocoDataset]), in that exact order. We map against the data
actually retained after MMDetection filtering, not raw COCO file offsets.
"""
def dataset_index_map(dataset):
    if not hasattr(dataset, 'datasets') or len(dataset.datasets) != 2:
        raise ValueError('TV2 schedule requires ConcatDataset([real, synthetic])')
    lookup = {}
    offset = 0
    for kind, child in zip(('real', 'synthetic'), dataset.datasets):
        if hasattr(child, 'full_init'):
            child.full_init()
        for i in range(len(child)):
            meta = child.get_data_info(i)
            if 'img_id' not in meta:
                raise ValueError('CocoDataset item must contain img_id')
            key = (kind, str(meta['img_id']))
            if key in lookup:
                raise ValueError('duplicate image ID within one source')
            lookup[key] = offset + i
        offset += len(child)
    return lookup


def planned_indices(schedule, dataset, local_batch_size, rank=0, world_size=1):
    if type(local_batch_size) is not int or local_batch_size <= 0:
        raise ValueError('local_batch_size must be positive')
    if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
        raise ValueError('invalid distributed rank/world_size')
    if schedule['batch_size'] != local_batch_size * world_size:
        raise ValueError('schedule global batch differs from distributed batch')
    steps = schedule['schedule']
    if len(steps) != schedule['total_optimizer_steps']:
        raise ValueError('schedule step count differs from training configuration')
    lookup = dataset_index_map(dataset)
    result = []
    synthetic_count = 0
    for step_no, step in enumerate(steps):
        rows = step['samples']
        if len(rows) != local_batch_size * world_size:
            raise ValueError('incorrect batch length at step %d' % step_no)
        local = rows[rank * local_batch_size:(rank + 1) * local_batch_size]
        for row in local:
            key = (row['kind'], str(row['image_id']))
            if key not in lookup:
                raise ValueError('image missing after COCO filtering: %r' % (key,))
            result.append(lookup[key])
            synthetic_count += key[0] == 'synthetic'
    if len(result) != len(steps) * local_batch_size:
        raise ValueError('unexpected sampler length')
    if world_size == 1 and synthetic_count != schedule['synthetic_sample_budget']:
        raise ValueError('synthetic quota mismatch')
    return result
