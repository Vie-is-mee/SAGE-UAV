"""Selecting focal regions for small-object detection research.

Research prototype, not an implementation of the original UAVGen focal region algorithm.
The implementation never reads validation or test labels for selecting training patches.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from math import sqrt
from random import Random

@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    category: int
    def __post_init__(self):
        if self.w <= 0 or self.h <= 0:
            raise ValueError('Box width and height must be > 0')
    @property
    def max_side(self):
        return max(self.w, self.h)
    @property
    def cx(self):
        return self.x + self.w / 2
    @property
    def cy(self):
        return self.y + self.h / 2

@dataclass(frozen=True)
class Region:
    x: int
    y: int
    size: int
    def contains(self, box: Box, margin: int = 1) -> bool:
        return (box.x >= self.x + margin and box.y >= self.y + margin and
                box.x + box.w <= self.x + self.size - margin and
                box.y + box.h <= self.y + self.size - margin)
    def overlap_ratio(self, other:'Region') -> float:
        x1=max(self.x,other.x); y1=max(self.y,other.y)
        x2=min(self.x+self.size,other.x+other.size)
        y2=min(self.y+self.size,other.y+other.size)
        inter=max(0,x2-x1)*max(0,y2-y1)
        return inter / (2*self.size*self.size - inter) if inter>0 else 0.

def candidates(width:int,height:int,boxes:list[Box],size:int=256,stride:int=128)->list[Region]:
    if width<size or height<size:
        raise ValueError('Image dimensions must be >= crop size')
    if stride<=0:raise ValueError('stride must be positive')
    max_x=width-size; max_y=height-size
    xs=list(range(0,max_x+1,stride));ys=list(range(0,max_y+1,stride))
    if xs[-1]!=max_x:xs.append(max_x)
    if ys[-1]!=max_y:ys.append(max_y)
    origins={(x,y) for x in xs for y in ys}
    for b in boxes:
        x=max(0,min(max_x,round(b.cx-size/2)))
        y=max(0,min(max_y,round(b.cy-size/2)))
        origins.add((x,y))
    return [Region(x,y,size) for x,y in sorted(origins)]

def contained_ids(region:Region, boxes:list[Box])->set[int]:
    return {i for i,b in enumerate(boxes) if region.contains(b)}

def select_regions(boxes:list[Box],width:int,height:int,budget:int=4,
                   size:int=256,method:str='adaptive',seed:int=42)->list[Region]:
    """Methods: random; density (greedy count); adaptive (small/rare aware).

    Adaptive is our testable proposal; it should not be labeled 'official UAVGen'.
    """
    if method not in ('random','density','adaptive'):
        raise ValueError('method must be random, density or adaptive')
    if budget<0:raise ValueError('budget must be >=0')
    pool=candidates(width,height,boxes,size)
    if not pool or budget==0:return []
    rng=Random(seed)
    if method=='random':
        return rng.sample(pool,min(budget,len(pool)))
    counts=Counter(b.category for b in boxes)
    # The weights are research HYPOTHESES, not fitted values or paper claims.
    def weight(b):
        if method=='density':return 1.0
        tiny_factor=1.0 + 2.0*min(1.0,12.0/b.max_side)
        rare_factor=1.0 + 0.40/sqrt(counts[b.category])
        return tiny_factor*rare_factor
    weights=[weight(b) for b in boxes]
    pool_coverage=[contained_ids(r,boxes) for r in pool]
    selected=[];covered=set()
    for _ in range(min(budget,len(pool))):
        best_idx=None;best_score=-1
        for i,r in enumerate(pool):
            if r in selected:continue
            fresh=pool_coverage[i]-covered
            score=sum(weights[j] for j in fresh)
            # Equal crop size and budget for both greedy algorithms.
            # Bias against redundant crop overlap only if adaptive.
            if method=='adaptive' and selected:
                penalty=max(r.overlap_ratio(q) for q in selected)
                score *= max(0.5,1.0-0.25*penalty)
            if score > best_score+1e-12:
                best_score=score;best_idx=i
        if best_idx is None: break
        selected.append(pool[best_idx]);covered |= pool_coverage[best_idx]
    return selected

def coverage_metrics(boxes:list[Box], regions:list[Region], tiny_limit:int=12)->dict:
    all_ids=set(range(len(boxes)))
    found=set().union(*(contained_ids(r,boxes) for r in regions)) if regions else set()
    tiny={i for i,b in enumerate(boxes) if b.max_side<=tiny_limit}
    classes=set(b.category for b in boxes)
    class_covered={boxes[i].category for i in found}
    return dict(total=len(all_ids),covered=len(found),coverage=len(found)/max(1,len(all_ids)),
                tiny_total=len(tiny),tiny_covered=len(found & tiny),
                tiny_coverage=len(found & tiny)/max(1,len(tiny)),
                class_coverage=len(class_covered)/max(1,len(classes)))

def transform_boxes(boxes:list[Box], region:Region)->list[Box]:
    """Only fully contained boxes survive. COCO-XYWH coordinates remain valid."""
    return [Box(b.x-region.x,b.y-region.y,b.w,b.h,b.category)
            for b in boxes if region.contains(b)]
