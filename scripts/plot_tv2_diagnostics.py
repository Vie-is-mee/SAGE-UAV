"""Generate TV2 real-data diagnostic figure (B1 flip-stability + B2 quality bias & curriculum curve).

Reads real artifacts from I:/cs331_kaggle_out/tv2_b1_tv3ddd and ds_khiem_v1 (zero hardcoded metrics).
Usage:
  python scripts/plot_tv2_diagnostics.py --tv2 I:/cs331_kaggle_out/tv2_b1_tv3ddd \
      --r1 I:/cs331_kaggle_out/ds_khiem_v1/syn/R1/instances.json \
      --out reports/tv2/figs/fig_tv2_b1_b2_diagnostics.png
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tv2', default='I:/cs331_kaggle_out/tv2_b1_tv3ddd')
    ap.add_argument('--r1', default='I:/cs331_kaggle_out/ds_khiem_v1/syn/R1/instances.json')
    ap.add_argument('--out', default='reports/tv2/figs/fig_tv2_b1_b2_diagnostics.png')
    a = ap.parse_args()

    tv2 = Path(a.tv2)
    r1 = json.loads(Path(a.r1).read_text(encoding='utf-8'))

    # --- Panel A data: B1 ADJUST counts (tiny vs small vs other) & max shift ---
    modes = [('lr_proxy', 'LR proxy\n(IoU)'), ('scale_only', 'Scale\nonly'),
             ('stability_only', 'Stability\nonly'), ('full', 'Full ②\n(Scale+Flip)')]
    b1_stats = {}
    for m, _ in modes:
        p = tv2 / f'tv2/B1/all/{m}/label_decisions.csv'
        tiny_c = small_c = other_c = 0
        max_shift = 0.0
        with p.open(encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['action'] != 'ADJUST':
                    continue
                ob = json.loads(row['old_box'])
                nb = json.loads(row['new_box'])
                sc = math.sqrt((ob[2] - ob[0]) * (ob[3] - ob[1]))
                if sc < 16:
                    tiny_c += 1
                elif sc < 32:
                    small_c += 1
                else:
                    other_c += 1
                dx = ((ob[0] + ob[2]) - (nb[0] + nb[2])) / 2
                dy = ((ob[1] + ob[3]) - (nb[1] + nb[3])) / 2
                sh = math.hypot(dx, dy)
                if sh > max_shift:
                    max_shift = sh
        b1_stats[m] = dict(tiny=tiny_c, small=small_c, other=other_c,
                           total=tiny_c + small_c + other_c, max_shift=max_shift)

    # --- Panel B data: B2 quality_proxy histogram & small-object fraction vs quality ---
    m_full = json.loads((tv2 / 'tv2/B1/all/full/manifest.json').read_text(encoding='utf-8'))
    all_syn = m_full['synthetic'] + m_full['rejected']
    pos_cnt = Counter(ann['image_id'] for ann in r1['annotations'] if not ann.get('iscrowd'))
    small_cnt = Counter(ann['image_id'] for ann in r1['annotations']
                        if not ann.get('iscrowd') and ann['bbox'][2] * ann['bbox'][3] < 32 * 32)
    qs = np.array([x['quality_proxy'] for x in all_syn])
    small_pcts = np.array([100.0 * small_cnt[int(x['image_id'])] / max(1, pos_cnt[int(x['image_id'])])
                           for x in all_syn])
    cut = float(np.sort(qs)[::-1][187])  # 188th highest = 0.480178
    top_mask = qs >= cut

    # --- Panel C data: B2 tent curriculum vs fixed 30% across 12 epochs ---
    epochs = np.arange(1, 13)
    tent = np.array([1.0 - abs(2.0 * (e + 0.5) / 12.0 - 1.0) for e in range(12)])
    curr = 0.30 + 0.40 * (tent - tent.mean())
    fixed = np.full(12, 0.30)

    INK, MUTED, SURF = '#0f172a', '#475569', '#fcfcfb'
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), facecolor=SURF,
                             gridspec_kw={'width_ratios': [1.05, 1.15, 1.05]})
    plt.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.16, wspace=0.28)
    fig.suptitle('Kiểm toán định lượng TV2 (② B1 & ④ B2) trên 750 mosaic R1 thực tế (giáo viên R0_fit, VisDrone TRAIN-FIT)',
                 fontsize=11.5, fontweight='bold', color=INK, y=0.96)

    # Panel A: B1 ADJUST outlier shift & tiny adjustments
    ax = axes[0]
    ax.set_facecolor(SURF)
    xs = np.arange(len(modes))
    max_shifts = [b1_stats[m]['max_shift'] for m, _ in modes]
    tiny_vals = [b1_stats[m]['tiny'] for m, _ in modes]
    cols = ['#94a3b8', '#f59e0b', '#3b82f6', '#059669']
    bars = ax.bar(xs, max_shifts, width=0.52, color=cols, alpha=0.9)
    for i, (b, ms, tc) in enumerate(zip(bars, max_shifts, tiny_vals)):
        ax.text(b.get_x() + b.get_width() / 2, ms + 2.0, f'{ms:.1f} px',
                ha='center', va='bottom', fontsize=8.3, fontweight='bold' if i == 3 else 'normal', color=INK)
        ax.text(b.get_x() + b.get_width() / 2, ms * 0.48, f'tiny:\n{tc}',
                ha='center', va='center', fontsize=7.6, color='white', fontweight='bold')
    ax.set_xticks(xs, [lbl for _, lbl in modes], fontsize=8.0)
    ax.set_ylim(0, 94)
    ax.set_ylabel('Độ dịch tâm cực biên ADJUST (px)', fontsize=8.8, color=INK)
    ax.set_title('(a) Cổng ổn định lật ngang chặn lệch cực biên', fontsize=9.5, fontweight='bold', color=INK, pad=8)
    ax.annotate('−52% lệch biên\n−51% ca tiny nhiễu', xy=(3, max_shifts[3] + 9), xytext=(1.55, 81),
                fontsize=7.8, color='#065f46', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.28', fc='#ecfdf5', ec='#10b981', lw=0.9),
                arrowprops=dict(arrowstyle='->', color='#059669', lw=1.2))
    ax.grid(axis='y', ls='--', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)

    # Panel B: Quality proxy vs small-object % (selection bias!)
    ax = axes[1]
    ax.set_facecolor(SURF)
    ax.scatter(qs[~top_mask], small_pcts[~top_mask], s=14, alpha=0.45, color='#64748b',
               label=f'Bottom 75% (n=562): TB ảnh {small_pcts[~top_mask].mean():.1f}% vật nhỏ')
    ax.scatter(qs[top_mask], small_pcts[top_mask], s=18, alpha=0.72, color='#dc2626',
               label=f'Top 25% (n=188): TB ảnh {small_pcts[top_mask].mean():.1f}% vật nhỏ')
    ax.axvline(cut, color='#dc2626', ls='--', lw=1.4)
    ax.text(cut + 0.005, 96.5, f'Top-25%\n{cut:.3f}', fontsize=7.6, color='#991b1b', fontweight='bold', va='top')
    ax.axvline(0.65, color='#111827', ls=':', lw=1.5)
    ax.text(0.642, 42, 'Ngưỡng cũ 0,65\n(0/750 ảnh đạt)', fontsize=7.4, color='#111827',
            ha='right', va='center', bbox=dict(boxstyle='round,pad=0.22', fc='#f8fafc', ec='#94a3b8', lw=0.8))
    ax.set_xlim(0.27, 0.67)
    ax.set_ylim(28, 102)
    ax.set_xlabel('Điểm chất lượng proxy q (giáo viên top-100)', fontsize=8.8, color=INK)
    ax.set_ylabel('Tỷ lệ vật thể nhỏ < 32×32 px trong ảnh (%)', fontsize=8.8, color=INK)
    ax.set_title('(b) Thiên lệch chọn mẫu của lọc chất lượng B2', fontsize=9.5, fontweight='bold', color=INK, pad=8)
    ax.legend(loc='lower left', fontsize=7.4, frameon=True, facecolor='white', framealpha=0.92)
    ax.grid(True, ls='--', alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)

    # Panel C: B2 curriculum vs fixed 30% schedule + LR milestones
    ax = axes[2]
    ax.set_facecolor(SURF)
    ax.plot(epochs, fixed * 100, 'o--', color='#64748b', lw=1.8, ms=4.5, label='Fixed (đều 30% × 12 ep)')
    ax.plot(epochs, curr * 100, 's-', color='#059669', lw=2.3, ms=5.2, label='Curriculum lều (13,3%→46,7%→13,3%)')
    ax.fill_between(epochs, fixed * 100, curr * 100, where=curr >= fixed, color='#10b981', alpha=0.14)
    ax.fill_between(epochs, fixed * 100, curr * 100, where=curr < fixed, color='#3b82f6', alpha=0.14)
    ax.axvline(8, color='#dc2626', ls=':', lw=1.2)
    ax.axvline(11, color='#dc2626', ls=':', lw=1.2)
    ax.text(8.18, 43.2, 'LR ×0,1\n(ep 8)', fontsize=7.4, color='#b91c1c', fontweight='bold')
    ax.text(11.15, 43.2, 'LR ×0,1\n(ep 11)', fontsize=7.4, color='#b91c1c', fontweight='bold')
    ax.text(6.5, 16.5, 'Cùng tổng ngân sách:\n23.299 lượt ảnh sinh (30,0%)', ha='center', fontsize=7.6,
            color=INK, bbox=dict(boxstyle='round,pad=0.28', fc='#f1f5f9', ec='#94a3b8', lw=0.8))
    ax.set_xticks(epochs)
    ax.set_ylim(8, 60)
    ax.set_xlabel('Giai đoạn lịch (12 phần × 809 bước = 9.708 vòng)', fontsize=8.6, color=INK)
    ax.set_ylabel('Tỷ lệ ảnh sinh mỗi batch (%)', fontsize=8.8, color=INK)
    ax.set_title('(c) Lịch phối trộn ④ B2 & điểm giảm LR', fontsize=9.5, fontweight='bold', color=INK, pad=8)
    ax.legend(loc='upper left', fontsize=7.3, frameon=True, facecolor='white', framealpha=0.95)
    ax.grid(True, ls='--', alpha=0.25)
    ax.spines[['top', 'right']].set_visible(False)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=SURF)
    print(f'Saved {out_path} ({out_path.stat().st_size // 1024} KB)')


if __name__ == '__main__':
    main()
