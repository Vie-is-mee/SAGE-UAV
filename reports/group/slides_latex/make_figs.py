"""Build figures for the LaTeX defense deck from repo figures and measured numbers.

Numbers are copied from reports/tv2/RESULTS.md (TV2 runs), reports/group/E030_uavgen_cost_compare.json
(E030) and the schedule definitions in src/sage_uav/mixing.py / mixing_v2.py. Run from the repo root:
  python reports/group/slides_latex/make_figs.py --a11 I:/cs331_kaggle_out/k03/syn/A1_1
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figs'
REPO = HERE.parents[2]
BLUE, TEAL, GREY, RED, GREEN, ORANGE = '#2B3A8C', '#1A9E8F', '#7A869A', '#C0392B', '#1E7B34', '#E67E22'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False})


def crop(src, box, name):
    im = Image.open(src)
    w, h = im.size
    im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).save(OUT / name)


def tv2_bars():
    runs = ['R0', 'Fixed', 'B2 cũ', 'E1', 'E2', 'E3', 'E4', 'COMB-B']
    mAP = [19.8, 19.0, 16.8, 16.9, 18.4, 19.2, 19.0, 18.9]
    aps = [11.4, 11.4, 9.5, 9.7, 11.3, 11.7, 11.8, 11.5]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = range(len(runs))
    b1 = ax.bar([i - 0.2 for i in x], mAP, 0.4, color=BLUE, label='mAP')
    b2 = ax.bar([i + 0.2 for i in x], aps, 0.4, color=TEAL, label='APs')
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f'{b.get_height():.1f}'.replace('.', ','),
                    ha='center', fontsize=9)
    ax.set_xticks(list(x), runs)
    ax.set_ylabel('AP (%)')
    ax.set_ylim(0, 22.5)
    ax.legend(frameon=False, ncol=2, loc='upper right')
    ax.set_title('TV2 — VAL 548 ảnh, seed 2026, bộ chấm gốc TV2', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'tv2_bars.png', dpi=220)
    plt.close(fig)


def schedules():
    st = list(range(1, 13))
    tent = [13.3, 20.0, 26.7, 33.3, 40.0, 46.7, 46.7, 40.0, 33.3, 26.7, 20.0, 13.3]
    e4 = [40 - 20 * i / 11 for i in range(12)]
    cool = [18] * 8 + [0] * 4
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(st, [30] * 12, 'o-', color=GREY, label='Fixed 30 % (đối chứng)')
    ax.plot(st, tent, 's-', color=ORANGE, label='B2 cũ: hình lều, TB 30 %')
    ax.plot(st, e4, 'o-', color=GREEN, lw=2.4, label='E4 SN-SCS: 40 % → 20 %, TB 30 %')
    ax.plot(st, cool, 'd--', color=RED, label='cooloff (TV1 thử): 18 % → 0 %, TB 12 %')
    for s, lab in ((8.5, 'giảm LR\n6.472'), (11.5, 'giảm LR\n8.899')):
        ax.axvline(s, color='k', ls=':', lw=0.9)
        ax.text(s + 0.08, 47, lab, fontsize=8, va='top')
    ax.set_xticks(st)
    ax.set_xlabel('Giai đoạn (12 × 809 bước = 9.708)')
    ax.set_ylabel('Tỷ lệ ảnh tổng hợp (%)')
    ax.set_ylim(-2, 50)
    ax.legend(frameon=False, fontsize=8.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'schedules.png', dpi=220)
    plt.close(fig)


def e030_bars():
    d = json.loads((REPO / 'reports/group/E030_uavgen_cost_compare.json').read_text(encoding='utf-8'))['runs']
    names = [('C0', 'C0'), ('A1_1', 'A1-1'), ('DENS_SF', 'DENS_SF'), ('SAGE_FINAL_SF', 'SAGE_FINAL_SF')]
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    x = range(len(names))
    full = [d[k]['full']['metrics']['mAP'] for k, _ in names]
    sl = [d[k]['sliced']['metrics']['mAP'] for k, _ in names]
    b1 = ax.bar([i - 0.2 for i in x], full, 0.4, color=BLUE, label='toàn ảnh (1 lượt)')
    b2 = ax.bar([i + 0.2 for i in x], sl, 0.4, color=TEAL, label='cắt lát (5 lượt)')
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f'{b.get_height():.2f}'.replace('.', ','),
                    ha='center', fontsize=8.5)
    ax.set_xticks(list(x), [n for _, n in names])
    ax.set_ylabel('mAP VAL (%)')
    ax.set_ylim(15, 33)
    ax.legend(frameon=False, fontsize=8.5, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT / 'e030_bars.png', dpi=220)
    plt.close(fig)


def mosaic(a11):
    a11 = Path(a11)
    coco = json.loads((a11 / 'instances.json').read_text(encoding='utf-8'))
    img = coco['images'][0]
    im = Image.open(a11 / 'images' / img['file_name']).convert('RGB')
    dr = ImageDraw.Draw(im)
    n = 0
    for a in coco['annotations']:
        if a['image_id'] != img['id'] or a.get('iscrowd', 0):
            continue
        x, y, w, h = a['bbox']
        n += 1
        small = (w * h) ** 0.5 < 32
        dr.rectangle([x, y, x + w, y + h], outline=(255, 200, 0) if small else (0, 220, 255), width=2)
    im.save(OUT / 'mosaic_a11.jpg', quality=88)
    return img['file_name'], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a11', default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t1, t2 = REPO / 'reports/tv1/figs', REPO / 'reports/tv2/figs'
    crop(t1 / 'fig_eada_heatmap_and_regions.png', (0.0, 0.07, 0.52, 1.0), 'eada_heatmap.png')
    crop(t1 / 'fig_eada_heatmap_and_regions.png', (0.52, 0.55, 1.0, 1.0), 'scfrs_geometry.png')
    crop(t2 / 'fig_tv2_b1_b2_diagnostics.png', (0.0, 0.08, 0.32, 1.0), 'b1_flip_gate.png')
    crop(t2 / 'fig_tv2_b1_b2_diagnostics.png', (0.33, 0.08, 0.67, 1.0), 'b2_bias_scatter.png')
    for f in ('zoom_curve.png', 'fig_problem_tiny_zoom.png', 'fig_qualitative_compare.png', 'd0_size_bins.png'):
        Image.open(t1 / f).save(OUT / f)
    tv2_bars()
    schedules()
    e030_bars()
    if a.a11:
        print('mosaic', mosaic(a.a11))
    lighten()



def lighten(max_w=1600):
    """Drop alpha, cap width, store photos as JPG: keeps the Overleaf free-plan XeLaTeX compile under its time limit."""
    for p in sorted(OUT.iterdir()):
        im = Image.open(p)
        if im.mode in ('RGBA', 'LA', 'P'):
            im = im.convert('RGBA'); bg = Image.new('RGB', im.size, 'white'); bg.paste(im, mask=im.split()[3]); im = bg
        else:
            im = im.convert('RGB')
        if im.width > max_w:
            im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
        if p.name in ('fig_problem_tiny_zoom.png', 'fig_qualitative_compare.png'):
            p.unlink(); im.save(p.with_suffix('.jpg'), quality=88, optimize=True)
        elif p.suffix == '.png':
            im.save(p, optimize=True)
        else:
            im.save(p, quality=88, optimize=True)

if __name__ == '__main__':
    main()
