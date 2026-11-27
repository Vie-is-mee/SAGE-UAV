"""Plot 2-seed VAL (@100) ablation summary for E017-E020 (training tiles + inference post-processing).

Reads exact metrics JSON files from I:/cs331_kaggle_out (never hardcoded) and produces a clean two-panel
figure for the TV1 report and presentation slides.

Usage:
  python scripts/plot_sf_ablation.py --root I:/cs331_kaggle_out --out reports/tv1/figs/sf_ablation_2seed.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load100(root, *parts):
    return json.load(open(os.path.join(root, *parts), encoding='utf-8'))['@100']


def mean_std(vals):
    return float(np.mean(vals)), float(np.std(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    r = a.root

    # Panel A: 2-seed VAL (@100) progression & SF ablations (sliced except C0 full)
    prog = [
        ('C0\n(full)', [load100(r, 'k22', 'infer', 'C0', 'val', 'full.metrics.json')], '#9ca3af'),
        ('A1-1\n+SAHI', [load100(r, 'k21', 'infer', 'A1_1', 'val', 'sliced.metrics.json'),
                         load100(r, 'k21', 'infer', 'A1_1_s2027', 'val', 'sliced.metrics.json')], '#60a5fa'),
        ('SF_C\n(không lát)', [load100(r, 'k25', 'infer', 'SF_C', 'val', 'sliced.metrics.json'),
                               load100(r, 'k26', 'infer', 'SF_C_s2027', 'val', 'sliced.metrics.json')], '#6b7280'),
        ('SF_T\n(random\niscrowd)', [load100(r, 'k25', 'infer', 'SF_T', 'val', 'sliced.metrics.json'),
                                     load100(r, 'k26', 'infer', 'SF_T_s2027', 'val', 'sliced.metrics.json')], '#f97316'),
        ('SF_NAIVE\n(random\nnaive 0,1)', [load100(r, 'k28', 'infer', 'SF_NAIVE', 'val', 'sliced.metrics.json'),
                                           load100(r, 'k29', 'infer', 'SF_NAIVE_s2027', 'val', 'sliced.metrics.json')], '#eab308'),
        ('SAGE_SF\n(①+③\nρ=0,25)', [load100(r, 'k28', 'infer', 'SAGE_SF', 'val', 'sliced.metrics.json'),
                                     load100(r, 'k29', 'infer', 'SAGE_SF_s2027', 'val', 'sliced.metrics.json')], '#10b981'),
        ('DENS_SF\n(mật độ\nρ=0,25)★', [load100(r, 'k30', 'infer', 'DENS_SF', 'val', 'sliced.metrics.json'),
                                        load100(r, 'k30', 'infer', 'DENS_SF_s2027', 'val', 'sliced.metrics.json')], '#059669'),
        ('DENS\n+NAIVE\n(E021)', [load100(r, 'k32', 'infer', 'DENS_NAIVE', 'val', 'sliced.metrics.json'),
                                  load100(r, 'k32', 'infer', 'DENS_NAIVE_s2027', 'val', 'sliced.metrics.json')], '#14b8a6'),
    ]

    # Panel B: E019 inference post-processing ablation on SF_T (2 seeds, VAL @100)
    inf_modes = [
        ('SAHI\nGreedyNMM', [load100(r, 'k27', 'infer', 'SF_T', 'val', 'sliced_nmm.metrics.json'),
                             load100(r, 'k27', 'infer', 'SF_T_s2027', 'val', 'sliced_nmm.metrics.json')], '#ef4444'),
        ('Tắt lọc\nmép trong', [load100(r, 'k27', 'infer', 'SF_T', 'val', 'sliced_noedge.metrics.json'),
                                load100(r, 'k27', 'infer', 'SF_T_s2027', 'val', 'sliced_noedge.metrics.json')], '#f59e0b'),
        ('NMS 0,6 +\nlọc mép\n(mặc định)', [load100(r, 'k25', 'infer', 'SF_T', 'val', 'sliced.metrics.json'),
                                            load100(r, 'k26', 'infer', 'SF_T_s2027', 'val', 'sliced.metrics.json')], '#2563eb'),
        ('WBF +\nlọc mép', [load100(r, 'k27', 'infer', 'SF_T', 'val', 'sliced_wbf.metrics.json'),
                            load100(r, 'k27', 'infer', 'SF_T_s2027', 'val', 'sliced_wbf.metrics.json')], '#6366f1'),
    ]

    INK, MUTED, SURF = '#0b0b0b', '#52514e', '#fcfcfb'
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), facecolor=SURF,
                                   gridspec_kw={'width_ratios': [1.65, 1.0]})

    # --- Panel A ---
    ax1.set_facecolor(SURF)
    x = np.arange(len(prog))
    w = 0.36
    maps = [mean_std([d['mAP'] for d in items]) for _, items, _ in prog]
    apss = [mean_std([d['APs'] for d in items]) for _, items, _ in prog]
    cols = [c for _, _, c in prog]

    b1 = ax1.bar(x - w / 2, [v[0] for v in maps], w, color=cols, alpha=0.92, label='mAP@[.5:.95]')
    b2 = ax1.bar(x + w / 2, [v[0] for v in apss], w, color=cols, alpha=0.48, hatch='///', edgecolor=cols,
                 linewidth=0.8, label='APs (< 32×32 px)')
    for i, (m_v, s_v) in enumerate(zip(maps, apss)):
        if len(prog[i][1]) > 1:
            ax1.errorbar(x[i] - w / 2, m_v[0], yerr=m_v[1], fmt='none', ecolor=INK, elinewidth=1.1, capsize=2.5)
            ax1.errorbar(x[i] + w / 2, s_v[0], yerr=s_v[1], fmt='none', ecolor=INK, elinewidth=1.1, capsize=2.5)
        ax1.text(x[i] - w / 2, m_v[0] + m_v[1] + 0.25, f'{m_v[0]:.2f}', ha='center', va='bottom',
                 fontsize=7.3, fontweight='bold' if i == 6 else 'normal', color=INK)
        ax1.text(x[i] + w / 2, s_v[0] + s_v[1] + 0.25, f'{s_v[0]:.2f}', ha='center', va='bottom',
                 fontsize=7.3, fontweight='bold' if i == 6 else 'normal', color=MUTED)
    ax1.set_xticks(x, [lbl for lbl, _, _ in prog], fontsize=7.6)
    ax1.set_ylim(10, 29.2)
    ax1.set_ylabel('Điểm COCO (%)', color=INK, fontsize=9)
    ax1.set_title('(a) Tiến trình cải tiến & Ablation SF (TB 2 seed, VAL @100)', color=INK, fontsize=10, pad=8)
    ax1.legend(frameon=False, fontsize=8, loc='upper left')
    ax1.grid(axis='y', color='#e6e5e1', lw=0.8)
    for s in ('top', 'right'):
        ax1.spines[s].set_visible(False)

    # --- Panel B ---
    ax2.set_facecolor(SURF)
    x2 = np.arange(len(inf_modes))
    m2 = [mean_std([d['mAP'] for d in items]) for _, items, _ in inf_modes]
    a75 = [mean_std([d['AP75'] for d in items]) for _, items, _ in inf_modes]
    s2 = [mean_std([d['APs'] for d in items]) for _, items, _ in inf_modes]
    c2 = [c for _, _, c in inf_modes]
    w2 = 0.26
    ax2.bar(x2 - w2, [v[0] for v in m2], w2, color=c2, alpha=0.92)
    ax2.bar(x2, [v[0] for v in a75], w2, color=c2, alpha=0.62)
    ax2.bar(x2 + w2, [v[0] for v in s2], w2, color=c2, alpha=0.35, hatch='///', edgecolor=c2,
            linewidth=0.8)
    from matplotlib.patches import Patch
    ax2.legend(handles=[
        Patch(facecolor='#4b5563', alpha=0.92, label='mAP'),
        Patch(facecolor='#4b5563', alpha=0.62, label='AP75'),
        Patch(facecolor='#4b5563', alpha=0.35, hatch='///', edgecolor='#4b5563', label='APs'),
    ], frameon=False, fontsize=8, loc='upper left', ncol=3)
    for i in range(len(inf_modes)):
        for dx, arr in ((-w2, m2), (0.0, a75), (w2, s2)):
            val, sd = arr[i]
            ax2.text(x2[i] + dx, val + 0.25, f'{val:.1f}', ha='center', va='bottom', fontsize=7.4,
                     fontweight='bold' if i == 2 else 'normal', color=INK)
    ax2.set_xticks(x2, [lbl for lbl, _, _ in inf_modes], fontsize=8)
    ax2.set_ylim(14, 30.0)
    ax2.set_title('(b) Ablation suy luận trên SF_T (E019, TB 2 seed)', color=INK, fontsize=10, pad=8)
    ax2.grid(axis='y', color='#e6e5e1', lw=0.8)
    for s in ('top', 'right'):
        ax2.spines[s].set_visible(False)

    fig.suptitle('SAGE-UAV (TV1): Tách biến huấn luyện SF (E017–E021) và hậu xử lý suy luận (E019)',
                 color=INK, fontsize=11, fontweight='bold')
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=180, facecolor=SURF)
    print('saved', a.out)


if __name__ == '__main__':
    main()
