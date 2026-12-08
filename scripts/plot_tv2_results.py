"""Plot TV2 (② B1-v2 + ④ B2-v1/B2-v2 + COMB-B) & TV1+TV2 Unified real-GPU results.

Reads exact metrics JSONs from I:/cs331_kaggle_out (never hardcoded, except TV2's R0_fit real-only
VAL reference from nguyenminhtric/notebook84851b1886 recorded in PROJECT_NOTES.txt).

Usage:
  python scripts/plot_tv2_results.py --root I:/cs331_kaggle_out --out reports/tv2/figs/fig_tv2_ablation_results.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_m(root: Path, *parts, det='@100'):
    return json.loads((root.joinpath(*parts)).read_text(encoding='utf-8'))[det]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='I:/cs331_kaggle_out')
    ap.add_argument('--out', default='reports/tv2/figs/fig_tv2_ablation_results.png')
    a = ap.parse_args()
    r = Path(a.root)

    # Panel A: TV2 standalone ablation on TRAIN-FIT + R1 (VAL full @100)
    tv2_items = [
        ('B2-v1\nfull\n(top25%+lều)', load_m(r, 'k37', 'infer', 'TV2_B2_full', 'val', 'full.metrics.json'), '#ef4444'),
        ('B2-v1\nquality\n(top25%)', load_m(r, 'k36', 'infer', 'TV2_B2_quality', 'val', 'full.metrics.json'), '#f87171'),
        ('B2-v1\ncurriculum\n(30% lều)', load_m(r, 'k35', 'infer', 'TV2_B2_curriculum', 'val', 'full.metrics.json'), '#f59e0b'),
        ('B2-v1\nfixed\n(30% đều)', load_m(r, 'k34', 'infer', 'TV2_B2_fixed', 'val', 'full.metrics.json'), '#64748b'),
        ('B1-v2\nfull ②\n(Scale+Flip)', load_m(r, 'k38', 'infer', 'TV2_B1v2_full', 'val', 'full.metrics.json'), '#2563eb'),
        ('B1-v2\nlr_proxy\n(IoU thuần)', load_m(r, 'k39', 'infer', 'TV2_B1v2_lr_proxy', 'val', 'full.metrics.json'), '#3b82f6'),
        ('R0_fit\nthuần thật\n(0% sinh)', {'mAP': 19.80, 'APs': 11.40, 'APl': 34.40}, '#475569'),
        ('COMB-B ★\n②+④ B2-v2\n(12% cooloff)', load_m(r, 'k41', 'infer', 'TV2_COMB_B', 'val', 'full.metrics.json'), '#059669'),
    ]

    # Panel B: End-to-end group progression on full train (VAL @100 & @500)
    c0_100 = load_m(r, 'k22', 'infer', 'C0', 'val', 'full.metrics.json', det='@100')
    c0_500 = load_m(r, 'k22', 'infer', 'C0', 'val', 'full.metrics.json', det='@500')
    a11_100 = load_m(r, 'k21', 'infer', 'A1_1', 'val', 'sliced.metrics.json', det='@100')
    a11_500 = load_m(r, 'k21', 'infer', 'A1_1', 'val', 'sliced.metrics.json', det='@500')
    int1_100 = load_m(r, 'k40', 'infer', 'SAGE_INT_B2v2_A1_1', 'val', 'sliced.metrics.json', det='@100')
    int1_500 = load_m(r, 'k40', 'infer', 'SAGE_INT_B2v2_A1_1', 'val', 'sliced.metrics.json', det='@500')
    dens_100 = load_m(r, 'k30', 'infer', 'DENS_SF', 'val', 'sliced.metrics.json', det='@100')
    dens_500 = load_m(r, 'k30', 'infer', 'DENS_SF', 'val', 'sliced.metrics.json', det='@500')
    fin_100 = load_m(r, 'k40', 'infer', 'SAGE_FINAL_SF', 'val', 'sliced.metrics.json', det='@100')
    fin_500 = load_m(r, 'k40', 'infer', 'SAGE_FINAL_SF', 'val', 'sliced.metrics.json', det='@500')

    group_items = [
        ('C0\n(baseline\nfull)', c0_100, c0_500, '#94a3b8'),
        ('A1-1\n+SAHI 2×2\n(TV1 ①)', a11_100, a11_500, '#60a5fa'),
        ('INT-1\nA1-1+B2v2\n+SAHI 2×2', int1_100, int1_500, '#3b82f6'),
        ('DENS_SF\n(TV1 đỉnh\ns2026)', dens_100, dens_500, '#10b981'),
        ('SAGE_FINAL\n(TV1+TV2 ★\nB2v2+SF)', fin_100, fin_500, '#047857'),
    ]

    INK, MUTED, SURF = '#0f172a', '#475569', '#fcfcfb'
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), facecolor=SURF,
                                   gridspec_kw={'width_ratios': [1.38, 1.0]})
    plt.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.19, wspace=0.22)
    fig.suptitle('Kết quả thực nghiệm GPU thật: TV2 (② B1-v2 + ④ B2-v2) & Hệ hợp nhất SAGE-UAV (VisDrone VAL 548 ảnh)',
                 fontsize=11.5, fontweight='bold', color=INK, y=0.96)

    # --- Panel A ---
    ax1.set_facecolor(SURF)
    x = np.arange(len(tv2_items))
    w = 0.38
    maps = [it[1]['mAP'] for it in tv2_items]
    apss = [it[1]['APs'] for it in tv2_items]
    cols = [it[2] for it in tv2_items]
    ax1.bar(x - w / 2, maps, w, color=cols, alpha=0.92, label='mAP@[.5:.95] (full @100)')
    ax1.bar(x + w / 2, apss, w, color=cols, alpha=0.45, hatch='///', edgecolor=cols, lw=0.8, label='APs < 32×32 px (full @100)')
    ax1.axhline(19.80, color='#334155', ls='--', lw=1.1, alpha=0.72, zorder=1)
    ax1.text(-0.35, 20.12, 'Mốc R0_fit thuần ảnh thật (19,80 mAP)', fontsize=7.5, color='#334155', fontweight='bold')
    for i, (mv, sv) in enumerate(zip(maps, apss)):
        ax1.text(x[i] - w / 2, mv + 0.24, f'{mv:.2f}', ha='center', va='bottom',
                 fontsize=7.6, fontweight='bold' if i in (4, 7) else 'normal', color=INK,
                 bbox=dict(fc=SURF, ec='none', pad=0.6, alpha=0.88), zorder=4)
        ax1.text(x[i] + w / 2, sv + 0.24, f'{sv:.2f}', ha='center', va='bottom',
                 fontsize=7.4, fontweight='bold' if i in (4, 7) else 'normal', color=MUTED, zorder=4)
    ax1.set_xticks(x, [it[0] for it in tv2_items], fontsize=7.5)
    ax1.set_ylim(7.5, 24.0)
    ax1.set_ylabel('Điểm COCO (%)', fontsize=9, color=INK)
    ax1.set_title('(a) TV2 độc lập (TRAIN-FIT + R1, 9.708 vòng): B2-v1 → B1-v2 → COMB-B ★',
                  fontsize=9.4, fontweight='bold', color=INK, pad=8)
    ax1.legend(loc='upper left', ncol=2, fontsize=7.6, frameon=True, facecolor='white', framealpha=0.95)
    ax1.grid(axis='y', ls='--', alpha=0.28)
    ax1.spines[['top', 'right']].set_visible(False)

    # --- Panel B ---
    ax2.set_facecolor(SURF)
    x2 = np.arange(len(group_items))
    w2 = 0.27
    m100 = [it[1]['mAP'] for it in group_items]
    s100 = [it[1]['APs'] for it in group_items]
    m500 = [it[2]['mAP'] for it in group_items]
    cols2 = [it[3] for it in group_items]
    ax2.bar(x2 - w2, m100, w2, color=cols2, alpha=0.92, label='mAP @100')
    ax2.bar(x2, s100, w2, color=cols2, alpha=0.45, hatch='///', edgecolor=cols2, lw=0.8, label='APs @100')
    ax2.bar(x2 + w2, m500, w2, color=cols2, alpha=0.72, edgecolor=INK, lw=0.7, label='mAP @500 (VisDrone)')
    for i, (v1, v2, v3) in enumerate(zip(m100, s100, m500)):
        ax2.text(x2[i] - w2, v1 + 0.36, f'{v1:.2f}', ha='center', va='bottom',
                 fontsize=7.3, fontweight='bold' if i == 4 else 'normal', color=INK)
        ax2.text(x2[i], v2 + 0.36, f'{v2:.2f}', ha='center', va='bottom',
                 fontsize=6.9, fontweight='bold' if i == 4 else 'normal', color=INK,
                 bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
        ax2.text(x2[i] + w2, v3 + 0.36, f'{v3:.2f}', ha='center', va='bottom',
                 fontsize=7.3, fontweight='bold' if i == 4 else 'normal', color='#065f46' if i == 4 else INK)
    ax2.set_xticks(x2, [it[0] for it in group_items], fontsize=7.6)
    ax2.set_ylim(10, 33.4)
    ax2.set_ylabel('Điểm COCO (%)', fontsize=9, color=INK)
    ax2.set_title('(b) Tiến trình hợp nhất TV1 + TV2 trên đủ train (6.471 ảnh)',
                  fontsize=9.4, fontweight='bold', color=INK, pad=8)
    ax2.legend(loc='upper left', fontsize=7.5, frameon=True, facecolor='white', framealpha=0.94, ncol=3)
    ax2.grid(axis='y', ls='--', alpha=0.28)
    ax2.spines[['top', 'right']].set_visible(False)

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=220, facecolor=SURF)
    print(f'Saved {out_p} ({out_p.stat().st_size // 1024} KB)')


if __name__ == '__main__':
    main()
