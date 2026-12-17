"""Figures for the condensed defense deck (v2): few colours, little text inside images.

Run with the demo venv (needs mmdet for the C0-vs-SAGE figure), from the repo root:
  python reports/group/slides_latex/make_figs_v2.py --artefacts demo/artefacts.json
Numbers in the charts are copied from reports/group/E030_UAVGEN_COST_COMPARE.md (paper protocol),
reports/tv1/RESULTS.md (@100 protocol, TV1 steps) and reports/tv2/RESULTS.md (TV2 runs).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figs'
REPO = HERE.parents[2]
NAVY, GREY, LIGHT, ACCENT = '#2B3A8C', '#9AA3B2', '#C9CFDA', '#E07B00'
OK, MISS = (40, 200, 90), (235, 50, 50)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#555555'})


def vn(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, facecolor='white')
    plt.close(fig)
    im = Image.open(OUT / name).convert('RGB')
    if im.width > 1600:
        im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
    im.save(OUT / name)


def font(size):
    for f in ('DejaVuSans-Bold.ttf', 'arialbd.ttf'):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


# ----------------------------------------------------------------------------- charts
def chart_final():
    """Paper vs ours, paper protocol, VAL: mAP and APs."""
    names = ['Chỉ ảnh thật\n(bài báo)', 'UAVGen\n(bài báo)', 'C0\n(nhóm)', 'C0 +\ncắt ảnh', 'Thêm\nảnh ghép',
             'SAGE-UAV\nđầy đủ']
    mAP = [24.5, 25.9, 23.04, 25.29, 23.62, 29.92]
    aps = [15.4, 16.7, 14.02, 17.84, 14.54, 22.58]
    col = [GREY, GREY, NAVY, NAVY, NAVY, ACCENT]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, vals, t in ((axes[0], mAP, 'mAP (mọi cỡ vật)'), (axes[1], aps, 'APs (vật nhỏ)')):
        b = ax.bar(range(6), vals, color=col, width=0.62)
        for r in b:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.3, vn(r.get_height(), 1),
                    ha='center', fontsize=12)
        ax.set_xticks(range(6), names, fontsize=10.5)
        ax.set_title(t, fontsize=14)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
    save(fig, 'v2_final_compare.png')


def chart_tv1_steps():
    """Where TV1's gain comes from (@100 protocol, VAL, mean of 2 seeds where available)."""
    steps = ['C0\nbaseline', '+ ảnh ghép\nnhiều vật nhỏ', '+ cắt ảnh\nthành 4 phần', '+ học thêm 50 % bước\ntrên phần cắt',
             '+ ưu tiên phần\ndày vật']
    vals = [21.38, 21.69, 22.49, 25.82, 26.29]
    fig, ax = plt.subplots(figsize=(11, 3.9))
    prev = 0
    for i, v in enumerate(vals):
        if i == 0:
            ax.bar(i, v, color=GREY, width=0.6)
        else:
            ax.bar(i, prev, color=LIGHT, width=0.6)
            ax.bar(i, v - prev, bottom=prev, color=NAVY if i != 3 else ACCENT, width=0.6)
        ax.text(i, v + 0.2, vn(v) + ('' if i == 0 else f'\n(+{vn(v - prev)})'), ha='center', va='bottom',
                fontsize=12, color='#222222')
        prev = v
    ax.set_xticks(range(len(steps)), steps, fontsize=11)
    ax.set_ylim(18, 29)
    ax.set_ylabel('mAP VAL (%)')
    save(fig, 'v2_tv1_steps.png')


def chart_tv2():
    runs = ['Trộn đều\n30 % (đối chứng)', 'Lọc theo điểm\nchất lượng (cũ)', '(2) Sửa nhãn', '(4) Lịch trộn mới']
    mAP = [19.0, 16.8, 19.2, 19.0]
    aps = [11.4, 9.5, 11.7, 11.8]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    x = np.arange(len(runs))
    b1 = ax.bar(x - 0.19, mAP, 0.38, color=LIGHT, label='mAP')
    b2 = ax.bar(x + 0.19, aps, 0.38, color=[GREY, GREY, NAVY, NAVY], label='APs (vật nhỏ)')
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.3, vn(r.get_height(), 1),
                    ha='center', fontsize=12)
    ax.set_xticks(x, runs, fontsize=11)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_ylim(0, 24.5)
    ax.legend(frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.08))
    save(fig, 'v2_tv2.png')


def chart_error_map(art):
    """Out-of-sample miss/error rate per class x size (TRAIN-MONITOR), one blue scale."""
    ed = json.loads(Path(art['eada_errors']).read_text(encoding='utf-8'))
    M = np.full((10, 4), np.nan)
    for k, v in ed['e_smoothed'].items():
        c, b = map(int, k.split('_'))
        M[c - 1, b] = v
    cls = ['người đi bộ', 'người (ngồi…)', 'xe đạp', 'ô tô', 'xe van', 'xe tải', 'xe ba bánh', 'ba bánh có mui',
           'xe buýt', 'xe máy']
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(M, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i in range(10):
        for j in range(4):
            ax.text(j, i, f'{round(M[i, j] * 100):d} %', ha='center', va='center', fontsize=11,
                    color='white' if M[i, j] > 0.6 else '#222222')
    ax.set_xticks(range(4), ['< 8 px', '8–16', '16–32', '≥ 32 px'])
    ax.set_yticks(range(10), cls)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, 'v2_error_map.png')


def chart_schedules():
    st = np.arange(1, 13)
    fixed = np.full(12, 30.0)
    tent = [13.3, 20, 26.7, 33.3, 40, 46.7, 46.7, 40, 33.3, 26.7, 20, 13.3]
    sn = np.linspace(40, 20, 12)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(st, fixed, color=GREY, lw=2, label='Trộn đều 30 % (đối chứng)')
    ax.plot(st, tent, color=LIGHT, lw=2, ls='--', label='Lịch cũ: tăng rồi giảm')
    ax.plot(st, sn, color=NAVY, lw=3.2, label='Lịch mới: 40 % → 20 %')
    ax.set_xlabel('Giai đoạn huấn luyện')
    ax.set_ylabel('% ảnh ghép trong lô')
    ax.set_ylim(0, 52)
    ax.legend(frameon=False, loc='lower left', fontsize=11)
    save(fig, 'v2_schedules.png')


# ----------------------------------------------------------------------------- images
def chart_zoom():
    """Zoom factor vs accuracy (VAL @100). Values = plotted points of scripts/plot_zoom_curve.py (E005-E017)."""
    x = [0, 1, 2]
    lab = ['toàn ảnh\n(×1)', 'lưới 2×2\n(×1,8)', 'lưới 3×3\n(×2,6)']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    data = {'APs (vật nhỏ)': ([13.1, 15.4, 12.3], [14.2, 16.6], [14.0, 18.2]),
            'mAP': ([21.8, 22.5, 19.6], [23.0, 23.9], [23.1, 25.8])}
    for ax, (t, (a1, sfc, sft)) in zip(axes, data.items()):
        ax.plot(x, a1, 'o-', color=GREY, lw=2, label='Mô hình train toàn ảnh (A1-1)')
        ax.plot(x[:2], sfc, 's--', color=NAVY, lw=2, label='SF_C: train thêm trên toàn ảnh')
        ax.plot(x[:2], sft, 'o-', color=ACCENT, lw=3, label='SF_T: train thêm trên lát cắt')
        hi_c = sfc[0] > sft[0]
        for xs, ys, c, up in ((x, a1, '#555555', False), (x[:2], sfc, NAVY, hi_c), (x[:2], sft, ACCENT, not hi_c)):
            for xi, yi in zip(xs, ys):
                if xi == 0 and c != '#555555':
                    ax.text(-0.06, yi + (0.25 if up else -0.25), vn(yi, 1), fontsize=11, color=c, va='center',
                            ha='right')
                else:
                    ax.text(xi + 0.06, yi, vn(yi, 1), fontsize=11, color=c, va='center')
        ax.set_xticks(x, lab, fontsize=11)
        ax.set_title(t, fontsize=13)
        ax.set_xlim(-0.45, 2.35)
    axes[1].legend(frameon=False, fontsize=9.5, loc='lower left')
    save(fig, 'v2_zoom.png')


def chart_scfrs():
    """Region-selection geometry on TRAIN-FIT (from fig_eada_heatmap_and_regions panel c)."""
    names = ['Ngẫu nhiên\n(R1)', 'Theo mật độ\n(A1-1, ý FRE-DP)', '(1) SC-FRS\n(A1-3)']
    cov = [42.3, 82.7, 85.3]
    cut = [2.87, 2.51, 1.67]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, vals, t, fmt in ((axes[0], cov, 'Tỷ lệ vật < 16 px được phủ (%) — cao là tốt', lambda v: vn(v, 1) + ' %'),
                             (axes[1], cut, 'Số hộp bị cắt ngang / vùng — thấp là tốt', lambda v: vn(v, 2))):
        b = ax.bar(range(3), vals, color=[GREY, LIGHT, NAVY], width=0.6)
        for r in b:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() * 1.02, fmt(r.get_height()), ha='center', fontsize=12)
        ax.set_xticks(range(3), names, fontsize=10.5)
        ax.set_title(t, fontsize=12)
        ax.set_yticks([]); ax.spines['left'].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.18)
    save(fig, 'v2_scfrs.png')


def chart_flip_gate():
    """B1 ablation: extreme centre shift of ADJUST boxes (from tv2 label_decisions.csv, plot_tv2_diagnostics)."""
    names = ['Chỉ dùng IoU', 'Chỉ thêm\nthang đo cỡ', 'Chỉ thêm\ncổng lật', 'B1-v2 đầy đủ\n(cỡ + cổng lật)']
    shift = [45.5, 78.7, 29.9, 37.6]
    tiny = [217, 218, 107, 107]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    b = ax.bar(range(4), shift, color=[GREY, LIGHT, LIGHT, NAVY], width=0.58)
    for r, s, t in zip(b, shift, tiny):
        ax.text(r.get_x() + r.get_width() / 2, s + 1.5, vn(s, 1) + ' px', ha='center', fontsize=12)
        ax.text(r.get_x() + r.get_width() / 2, s / 2, f'{t}\nhộp tí hon', ha='center', va='center', fontsize=10,
                color='white' if r.get_facecolor()[0] < 0.5 else '#222222')
    ax.set_xticks(range(4), names, fontsize=10.5)
    ax.set_ylabel('Độ dịch tâm lớn nhất khi sửa (px)')
    ax.set_ylim(0, 90)
    save(fig, 'v2_flip_gate.png')


def chart_b2_bias(tv2='I:/cs331_kaggle_out/tv2_b1_tv3ddd',
                  r1='I:/cs331_kaggle_out/ds_khiem_v1/syn/R1/instances.json'):
    """Old B2 quality filter keeps images with fewer small objects (real per-image data)."""
    from collections import Counter
    r1 = json.loads(Path(r1).read_text(encoding='utf-8'))
    man = json.loads((Path(tv2) / 'tv2/B1/all/full/manifest.json').read_text(encoding='utf-8'))
    syn = man['synthetic'] + man['rejected']
    pos = Counter(a['image_id'] for a in r1['annotations'] if not a.get('iscrowd'))
    small = Counter(a['image_id'] for a in r1['annotations']
                    if not a.get('iscrowd') and a['bbox'][2] * a['bbox'][3] < 32 * 32)
    q = np.array([x['quality_proxy'] for x in syn])
    sp = np.array([100.0 * small[int(x['image_id'])] / max(1, pos[int(x['image_id'])]) for x in syn])
    cut = float(np.sort(q)[::-1][187])
    top = q >= cut
    r = float(np.corrcoef(q, sp)[0, 1])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(q[~top], sp[~top], s=14, color=GREY, alpha=0.6,
               label=f'75 % bị loại: TB {vn(sp[~top].mean(), 1)} % vật nhỏ')
    ax.scatter(q[top], sp[top], s=18, color=ACCENT, alpha=0.85,
               label=f'25 % được giữ: TB {vn(sp[top].mean(), 1)} % vật nhỏ')
    ax.axvline(cut, color=ACCENT, ls='--', lw=1.4)
    ax.text(cut + 0.004, 99, f'ngưỡng top 25 %\nq ≥ {vn(cut, 3)}', fontsize=10, color=ACCENT, va='top')
    ax.set_xlabel('Điểm chất lượng q của ảnh ghép')
    ax.set_ylabel('% vật nhỏ (< 32 px) trong ảnh')
    ax.set_title(f'Tương quan r = {vn(r, 2)}', fontsize=12)
    ax.legend(frameon=False, fontsize=10, loc='lower left')
    print('b2 bias r =', r, 'cut =', cut)
    save(fig, 'v2_b2_bias.png')


def load_val(art):
    coco = json.loads(Path(art['val_ann']).read_text(encoding='utf-8'))
    files = {p.name for p in Path(art['img_dir']).glob('*.jpg')}
    names = [c['name'] for c in sorted(coco['categories'], key=lambda c: c['id'])]
    ims = {im['id']: im['file_name'] for im in coco['images'] if im['file_name'] in files}
    gt = {f: {'boxes': [], 'labels': [], 'crowd': []} for f in ims.values()}
    for a in coco['annotations']:
        f = ims.get(a['image_id'])
        if f is None:
            continue
        name = next(c['name'] for c in coco['categories'] if c['id'] == a['category_id'])
        if a.get('iscrowd') or name in ('ignored regions', 'others'):
            gt[f]['crowd'].append(a['bbox'])
        else:
            gt[f]['boxes'].append(a['bbox']); gt[f]['labels'].append(name)
    return gt, names


def fig_problem(art, gt):
    """Real VAL image, tiny objects marked in one colour, two zoomed crops."""
    f = max(gt, key=lambda k: sum((w * h) ** .5 < 16 for _, _, w, h in gt[k]['boxes']))
    im = Image.open(Path(art['img_dir']) / f).convert('RGB')
    tiny = [b for b in gt[f]['boxes'] if (b[2] * b[3]) ** .5 < 16]
    # two crops centred on dense tiny clusters
    pts = np.array([[x + w / 2, y + h / 2] for x, y, w, h in tiny])
    dens = [((np.abs(pts - p) < 40).all(1)).sum() for p in pts]
    c1 = pts[int(np.argmax(dens))]
    far = [i for i, p in enumerate(pts) if np.abs(p - c1).max() > 200]
    c2 = pts[max(far, key=lambda i: dens[i])] if far else pts[0]
    big = im.copy()
    d = ImageDraw.Draw(big)
    for x, y, w, h in tiny:
        d.rectangle([x - 1, y - 1, x + w + 1, y + h + 1], outline=(255, 140, 0), width=2)
    crops = []
    for c in (c1, c2):
        x0, y0 = int(np.clip(c[0] - 50, 0, im.width - 100)), int(np.clip(c[1] - 50, 0, im.height - 100))
        crops.append((x0, y0, im.crop((x0, y0, x0 + 100, y0 + 100)).resize((300, 300), Image.LANCZOS)))
        d.rectangle([x0, y0, x0 + 100, y0 + 100], outline=(255, 255, 255), width=4)
    H = 620
    left = big.resize((round(big.width * H / big.height), H), Image.LANCZOS)
    canvas = Image.new('RGB', (left.width + 330, H), 'white')
    canvas.paste(left, (0, 0))
    for i, (_, _, c) in enumerate(crops):
        canvas.paste(c, (left.width + 15, 5 + i * 310))
    canvas.save(OUT / 'v2_problem.jpg', quality=90)
    n_small = sum((w * h) ** .5 < 32 for _, _, w, h in gt[f]['boxes'])
    return f, len(gt[f]['boxes']), n_small, len(tiny)


def match_mask(pred, g, thr):
    """Greedy per-class IoU>=0.5 matching; returns found mask over GT and FP count (crowd ignored)."""
    keep = pred['scores'] >= thr
    pb, pl, ps = pred['boxes'][keep], pred['labels'][keep], pred['scores'][keep]
    gb = np.array([[x, y, x + w, y + h] for x, y, w, h in g['boxes']], np.float32).reshape(-1, 4)
    gl = np.array(g['lab'])
    used = np.zeros(len(gb), bool)
    fp = 0
    for i in np.argsort(-ps):
        cand = np.where((gl == pl[i]) & ~used)[0]
        if len(cand):
            b = pb[i]
            ix = np.clip(np.minimum(b[2], gb[cand, 2]) - np.maximum(b[0], gb[cand, 0]), 0, None)
            iy = np.clip(np.minimum(b[3], gb[cand, 3]) - np.maximum(b[1], gb[cand, 1]), 0, None)
            inter = ix * iy
            u = (b[2] - b[0]) * (b[3] - b[1]) + (gb[cand, 2] - gb[cand, 0]) * (gb[cand, 3] - gb[cand, 1]) - inter
            iou = inter / np.maximum(u, 1e-9)
            j = int(np.argmax(iou))
            if iou[j] >= 0.5:
                used[cand[j]] = True
                continue
        b = pb[i]
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
        if g['crowd'] and max(max(0, min(b[2], x + w) - max(b[0], x)) * max(0, min(b[3], y + h) - max(b[1], y)) / area
                              for x, y, w, h in g['crowd']) > 0.5:
            continue
        fp += 1
    return used, fp


def fig_c0_vs_sage(art, gt, f, thr=0.4):
    sys.path.insert(0, str(REPO / 'demo'))
    import sage_infer as si
    pil, _ = si.open_image((Path(art['img_dir']) / f).read_bytes())
    img = si.to_bgr(pil)
    base = si.detect(si.load_model(art['ckpt_baseline']), img, 1)
    fin = si.detect(si.load_model(art['ckpt_final']), img, 2)
    g = {'boxes': gt[f]['boxes'], 'lab': [si.CLASSES.index(n) for n in gt[f]['labels']], 'crowd': gt[f]['crowd']}
    panels, stats = [], []
    for r in (base, fin):
        used, fp = match_mask(r, g, thr)
        p = pil.copy()
        d = ImageDraw.Draw(p)
        for (x, y, w, h), u in zip(g['boxes'], used):
            d.rectangle([x, y, x + w, y + h], outline=OK if u else MISS, width=3)
        panels.append(p)
        stats.append(dict(found=int(used.sum()), missed=int((~used).sum()), fp=fp))
    W = 790
    ps = [p.resize((W, round(p.height * W / p.width)), Image.LANCZOS) for p in panels]
    canvas = Image.new('RGB', (2 * W + 20, ps[0].height), 'white')
    canvas.paste(ps[0], (0, 0)); canvas.paste(ps[1], (W + 20, 0))
    canvas.save(OUT / 'v2_c0_vs_sage.jpg', quality=90)
    return stats


def fig_relabel(art):
    r1 = Path(art['synthetic_sets']['R1'])
    coco = json.loads((r1 / 'instances.json').read_text(encoding='utf-8'))
    edits = json.loads(Path(art['b1v2_edits']).read_text(encoding='utf-8'))['edits']
    aid = {a['id']: a for a in coco['annotations']}
    cnt = Counter(aid[int(i)]['image_id'] for i in edits if int(i) in aid)
    im_id = cnt.most_common(1)[0][0]
    meta = next(i for i in coco['images'] if i['id'] == im_id)
    im = Image.open(r1 / 'images' / meta['file_name']).convert('RGB')
    pairs = [(aid[int(i)]['bbox'], e) for i, e in edits.items() if int(i) in aid and aid[int(i)]['image_id'] == im_id]
    # densest 220x220 window of edits
    cs = np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b, _ in pairs])
    best = max(cs, key=lambda c: (np.abs(cs - c) < 110).all(1).sum())
    S = 220
    x0 = int(np.clip(best[0] - S / 2, 0, im.width - S)); y0 = int(np.clip(best[1] - S / 2, 0, im.height - S))
    k = 4
    crop = im.crop((x0, y0, x0 + S, y0 + S)).resize((S * k, S * k), Image.LANCZOS)
    d = ImageDraw.Draw(crop)
    n = 0
    for b, e in pairs:
        if not (x0 <= b[0] + b[2] / 2 <= x0 + S and y0 <= b[1] + b[3] / 2 <= y0 + S):
            continue
        n += 1
        for (x, y, w, h), c, wd in ((b, (235, 50, 50), 3), (e, (40, 200, 90), 3)):
            d.rectangle([(x - x0) * k, (y - y0) * k, (x + w - x0) * k, (y + h - y0) * k], outline=c, width=wd)
    crop.save(OUT / 'v2_relabel.jpg', quality=90)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artefacts', default=str(REPO / 'demo' / 'artefacts.json'))
    ap.add_argument('--skip-model', action='store_true')
    a = ap.parse_args()
    art = json.loads(Path(a.artefacts).read_text(encoding='utf-8'))
    chart_final(); chart_tv1_steps(); chart_tv2(); chart_schedules(); chart_error_map(art)
    chart_zoom(); chart_scfrs(); chart_flip_gate(); chart_b2_bias()
    gt, _ = load_val(art)
    f, n, ns, nt = fig_problem(art, gt)
    print(f'problem: {f} objects {n}, small<32 {ns}, tiny<16 {nt}')
    print('relabel boxes in crop:', fig_relabel(art))
    if not a.skip_model:
        dense = max(gt, key=lambda k: len(gt[k]['boxes']))
        print('c0_vs_sage on', dense, len(gt[dense]['boxes']), 'GT', fig_c0_vs_sage(art, gt, dense))


if __name__ == '__main__':
    main()
