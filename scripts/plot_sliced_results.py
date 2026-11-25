"""Bar chart: APs @100, full image vs sliced inference, per model (VAL and test-dev).

Usage: python scripts/plot_sliced_results.py --root <dir holding k2*/infer/...> --out reports/tv1/figs/e014_aps_sliced.png
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--metric', default='APs')
a = ap.parse_args()

# only the E014 jobs (K21-K23): K24+ hold other grids / fine-tuned models under the same names
ORDER = ['C0', 'R1', 'A1_1', 'A1_1_s2027', 'A1_3', 'COMB_A']
LABEL = {'C0': 'C0', 'R1': 'R1', 'A1_1': 'A1-1', 'A1_1_s2027': 'A1-1\nseed 2027', 'A1_3': 'A1-3 (①)', 'COMB_A': 'COMB-A'}
vals = {}
for f in glob.glob(os.path.join(a.root, 'k2[1-3]', 'infer', '*', '*', '*.metrics.json')):
    p = f.replace(os.sep, '/').split('/')
    vals[(p[-3], p[-2], p[-1].split('.')[0])] = json.load(open(f))['@100'][a.metric]

INK, MUTED, SURF = '#0b0b0b', '#52514e', '#fcfcfb'
C_FULL, C_SL = '#2a78d6', '#eb6834'
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, facecolor=SURF)
for ax, (split, title) in zip(axes, [('val', 'VAL (chọn cấu hình)'), ('testdev', 'Test-dev (chạy 1 lần)')]):
    ax.set_facecolor(SURF)
    x = range(len(ORDER))
    full = [vals[(m, split, 'full')] for m in ORDER]
    sl = [vals[(m, split, 'sliced')] for m in ORDER]
    w = 0.36
    ax.bar([i - w / 2 - 0.01 for i in x], full, w, color=C_FULL, label='Ảnh toàn cục')
    ax.bar([i + w / 2 + 0.01 for i in x], sl, w, color=C_SL, label='+ cắt lát 2×2')
    for i in x:
        ax.text(i + w / 2 + 0.01, max(sl[i], full[i]) + 0.2, f'{sl[i] - full[i]:+.1f}', ha='center', va='bottom', fontsize=8, color=INK)

    ax.set_xticks(list(x), [LABEL[m] for m in ORDER], fontsize=8, color=MUTED)
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.grid(axis='y', color='#e4e3df', linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#c9c8c3')
    ax.tick_params(colors=MUTED, labelsize=8)
axes[0].set_ylim(0, 1.12 * max(vals.values()))
axes[0].set_ylabel(f'{a.metric} @100 (%)', color=MUTED, fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc='upper right', ncol=2)
fig.suptitle(f'{a.metric} theo mô hình: suy luận toàn ảnh và cắt lát (E014)', fontsize=11, color=INK, x=0.01, ha='left')
fig.tight_layout()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fig.savefig(a.out, dpi=160, facecolor=SURF)
print('saved', a.out)
