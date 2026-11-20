"""SAGE-UAV research proposal ①: adaptive focal-region selection.

NOT UAVGen official code. Uses training annotations only and is not an AP benchmark.
Units: COCO [x, y, w, h] pixels; fully-contained boxes with 1px guard.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from math import sqrt
from random import Random
from .region_sampler import Box, Region, candidates, contained_ids, coverage_metrics

METHODS = ('random', 'density', 'scale_only', 'scale_context')


def _context_fraction(box: Box, region: Region) -> float:
    """Minimum border spacing as a fraction of max object side (0..1)."""
    margins=(box.x-region.x, box.y-region.y,
             region.x+region.size-box.x-box.w,
             region.y+region.size-box.y-box.h)
    return max(0., min(1., min(margins)/max(1., box.max_side)))


def select_regions_v2(boxes: list[Box], width:int, height:int, *, budget:int=4,
                      size:int=256, stride:int=128, method:str='scale_context',
                      seed:int=2026, tiny_px:int=12,
                      tiny_bonus:float=2.0, context_bonus:float=.20,
                      diversity_bonus:float=.35, overlap_penalty:float=.2) -> list[Region]:
    if method not in METHODS: raise ValueError(f'method must be {METHODS}')
    if budget < 0: raise ValueError('budget must be >=0')
    if tiny_px <= 0: raise ValueError('tiny_px must be >0')
    if any(x < 0 for x in (tiny_bonus, context_bonus, diversity_bonus, overlap_penalty)):
        raise ValueError('bonus/penalty values must be nonnegative')
    pool=candidates(width,height,boxes,size=size,stride=stride)
    budget=min(budget,len(pool))
    if budget==0: return []
    if method=='random': return Random(seed).sample(pool,budget)
    memberships=[contained_ids(r, boxes) for r in pool]
    selected=[];covered=set();selected_indices=set();seen_classes=set()
    for _ in range(budget):
        best_idx=None;best_score=-float('inf')
        for j,region in enumerate(pool):
            if j in selected_indices:continue
            fresh=memberships[j] - covered
            score=0.
            for i in fresh:
                b=boxes[i]
                value=1.
                if method in ('scale_only','scale_context') and b.max_side <= tiny_px:
                    value += tiny_bonus
                if method=='scale_context':
                    value += context_bonus*_context_fraction(b, region)
                score += value
            if method=='scale_context':
                new_classes={boxes[i].category for i in fresh}-seen_classes
                score+=diversity_bonus*len(new_classes)
                score-=overlap_penalty*max((region.overlap_ratio(s) for s in selected),default=0.)
            # deterministic tie-breaking: fixed sorted pool order
            if score > best_score+1e-12:
                best_idx=j;best_score=score
        if best_idx is None:break
        selected_indices.add(best_idx)
        reg=pool[best_idx];selected.append(reg)
        new_ids=memberships[best_idx];covered |= new_ids
        seen_classes.update(boxes[i].category for i in new_ids)
    return selected


def metrics_v2(boxes:list[Box], regions:list[Region], tiny_px:int=12)->dict:
    base=coverage_metrics(boxes,regions,tiny_limit=tiny_px)
    overlaps=[regions[i].overlap_ratio(regions[j])
              for i in range(len(regions)) for j in range(i+1,len(regions))]
    unique=set().union(*(contained_ids(r,boxes) for r in regions)) if regions else set()
    margins=[]
    for i in unique:
        margins.append(max((_context_fraction(boxes[i],r) for r in regions
                            if r.contains(boxes[i])),default=0))
    base.update(mean_pairwise_iou=sum(overlaps)/len(overlaps) if overlaps else 0.,
                context_rate=sum(v>=.5 for v in margins)/len(margins) if margins else 0.,
                region_count=len(regions))
    return base
