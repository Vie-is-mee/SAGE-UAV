"""Report figures for the dataset section (4.1) from the D0 statistics file and COCO annotations (CPU only).

Usage: python scripts/make_report_figures.py --d0 <d0_stats.json> --ann-dir <dir with instances_*.json> --out reports/tv1/figs
Writes:
  d0_size_bins.png      share of objects per sqrt(area) bin, per split (original image pixels)
  d0_objects_per_image.png   histogram of objects per image (train vs val vs test-dev), with the 100 / 500 caps marked
  d0_table.md           numeric table used in the report
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SPLITS = ['train', 'val', 'testdev']
LABEL = {'train': 'TRAIN', 'val': 'VAL', 'testdev': 'TEST-DEV'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d0', required=True)
    ap.add_argument('--ann-dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d0 = json.loads(Path(a.d0).read_text())

    bins = list(d0['train']['size_bins'].keys())
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.8 / len(SPLITS)
    for i, sp in enumerate(SPLITS):
        sb = d0[sp]['size_bins']
        tot = sum(sb.values())
        ax.bar([j + i * w for j in range(len(bins))], [100 * sb[b] / tot for b in bins], w, label=LABEL[sp])
    ax.set_xticks([j + w for j in range(len(bins))], [f'{b} px' for b in bins])
    ax.set_ylabel('% đối tượng')
    ax.set_xlabel('√diện tích (pixel ảnh gốc)')
    ax.set_title('Phân bố kích thước đối tượng VisDrone2019-DET')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'd0_size_bins.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for sp in SPLITS:
        coco = json.loads((Path(a.ann_dir) / f'instances_{sp}.json').read_text())
        cnt = {im['id']: 0 for im in coco['images']}
        for an in coco['annotations']:
            if not an.get('iscrowd', 0):
                cnt[an['image_id']] += 1
        ax.hist(list(cnt.values()), bins=range(0, 460, 10), histtype='step', density=True, linewidth=1.6,
                label=f'{LABEL[sp]} (>100: {sum(v > 100 for v in cnt.values())}/{len(cnt)} ảnh)')
    for x, s in ((100, 'max_per_img = 100 (COCO)'), (500, '')):
        ax.axvline(x, color='k', linestyle='--', linewidth=1)
    ax.text(103, ax.get_ylim()[1] * 0.9, 'giới hạn 100 box/ảnh', fontsize=8)
    ax.set_xlabel('Số đối tượng trong một ảnh')
    ax.set_ylabel('Mật độ')
    ax.set_title('Số đối tượng mỗi ảnh')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 'd0_objects_per_image.png', dpi=160)
    plt.close(fig)

    rows = ['| Tập | Ảnh | Đối tượng | Vùng ignore | Đối tượng/ảnh (TB / trung vị / p90 / max) | ' +
            ' | '.join(f'{b} px' for b in bins) + ' |',
            '|' + '---|' * (5 + len(bins))]
    for sp in ['train', 'train_fit', 'train_monitor', 'val', 'testdev']:
        s = d0[sp]
        o = s['objects_per_image']
        tot = sum(s['size_bins'].values())
        rows.append(f"| {sp} | {s['images']} | {s['objects']} | {s['crowd_regions']} | "
                    f"{o['mean']} / {o['median']} / {o['p90']} / {o['max']} | " +
                    ' | '.join(f"{100 * s['size_bins'][b] / tot:.1f}%" for b in bins) + ' |')
    (out / 'd0_table.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    print('\n'.join(rows))


if __name__ == '__main__':
    main()
