"""APs / mAP (VAL, @100) of A1-1 versus the inference zoom factor: full image (~1x), 2x2 slices (~1.8x), 3x3 (~2.6x).

Zoom = scale applied to a slice by the 1333x800 test resize, relative to the full image (1360x765 VisDrone frame).
Sources: K21 (full, 2x2) and K24 (3x3) metrics written by src.eval_maxdets. Optional --sf adds a fine-tuned model.
Usage: python scripts/plot_zoom_curve.py --root I:/cs331_kaggle_out --out reports/tv1/figs/zoom_curve.png
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def zoom(grid, w=1360, h=765, overlap=0.2):
    s = lambda ww, hh: min(1333 / ww, 800 / hh)
    if grid == 1:
        return 1.0
    ws, hs = math.ceil(w / (grid - (grid - 1) * overlap)), math.ceil(h / (grid - (grid - 1) * overlap))
    return s(ws, hs) / s(w, h)


ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--sf', default='', help='label=job/model, e.g. "SF (train trên lát)=k25/SF_T"; 1x and 2x2 only')
ap.add_argument('--sf-ctrl', default='', help='optional control model label=job/model, e.g. "SF_C (đối chứng)=k25/SF_C"')
a = ap.parse_args()
m = lambda *p: json.load(open(os.path.join(a.root, *p)))['@100']
series = {}
styles = {}
for name, lab, col, fmt in (
    ('A1_1', 'A1-1 seed 2026', '#2a78d6', '-o'),
    ('A1_1_s2027', 'A1-1 seed 2027', '#7fb2ea', '-o'),
):
    series[lab] = [(zoom(1), m('k21', 'infer', name, 'val', 'full.metrics.json')),
                   (zoom(2), m('k21', 'infer', name, 'val', 'sliced.metrics.json')),
                   (zoom(3), m('k24', 'infer', name, 'val', 'sliced.metrics.json'))]
    styles[lab] = (col, fmt)
if a.sf_ctrl:
    lab, path = a.sf_ctrl.split('=')
    job, name = path.split('/')
    series[lab] = [(zoom(1), m(job, 'infer', name, 'val', 'full.metrics.json')),
                   (zoom(2), m(job, 'infer', name, 'val', 'sliced.metrics.json'))]
    styles[lab] = ('#6b7280', '--s')
if a.sf:
    lab, path = a.sf.split('=')
    job, name = path.split('/')
    series[lab] = [(zoom(1), m(job, 'infer', name, 'val', 'full.metrics.json')),
                   (zoom(2), m(job, 'infer', name, 'val', 'sliced.metrics.json'))]
    styles[lab] = ('#eb6834', '-o')
INK, MUTED, SURF = '#0b0b0b', '#52514e', '#fcfcfb'
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), facecolor=SURF)
for ax, key, title in zip(axes, ['APs', 'mAP'], ['APs (vật < 32×32 px)', 'mAP@[.5:.95]']):
    ax.set_facecolor(SURF)
    by_x = {}
    for lab, pts in series.items():
        col, fmt = styles[lab]
        xs, ys = [p[0] for p in pts], [p[1][key] for p in pts]
        ax.plot(xs, ys, fmt, color=col, lw=2, ms=6, label=lab)
        for x, y in zip(xs, ys):
            by_x.setdefault(round(x, 4), []).append((y, lab, col))
    for x, items in by_x.items():
        items.sort(key=lambda t: t[0])
        # Collapse nearly identical A1-1 seed labels to avoid colliding text
        shown = []
        for y, lab, col in items:
            if shown and abs(y - shown[-1][0]) < 0.12 and lab.startswith('A1-1') and shown[-1][1].startswith('A1-1'):
                continue
            shown.append((y, lab, col))
        n = len(shown)
        for idx, (y, lab, col) in enumerate(shown):
            if n == 1:
                dy = 8
            elif idx == n - 1:
                dy = 8
            elif idx == 0:
                dy = -14
            else:
                # Middle point: place on the side with more vertical room
                gap_up = shown[idx + 1][0] - y
                gap_dn = y - shown[idx - 1][0]
                dy = 7 if gap_up >= gap_dn else -13
            ax.annotate(f'{y:.1f}', (x, y), textcoords='offset points', xytext=(0, dy), ha='center',
                        fontsize=8.5, fontweight='bold' if lab.startswith('SF') and not lab.startswith('SF_C') else 'normal',
                        color=col if lab.startswith('SF') else INK)
    ax.set_xticks([zoom(1), zoom(2), zoom(3)], ['toàn ảnh\n~1×', 'lưới 2×2\n~1,8×', 'lưới 3×3\n~2,6×'])
    ax.set_title(title, color=INK, fontsize=11)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color='#e6e5e1', lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.14)
axes[0].legend(frameon=False, fontsize=8, loc='lower center')
suptitle = ('Hệ số phóng (VAL, @100): phóng quá thì hại; fine-tune trên lát (SF_T) vượt đối chứng SF_C'
            if a.sf else 'Hệ số phóng lúc suy luận (VAL, @100): phóng vừa phải giúp, phóng quá thì hại')
fig.suptitle(suptitle, color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(a.out, dpi=160, facecolor=SURF)
print('saved', a.out, {k: [(round(x, 2), round(v['APs'], 2), round(v['mAP'], 2)) for x, v in p] for k, p in series.items()})
