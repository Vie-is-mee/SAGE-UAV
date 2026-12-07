"""Generate 4 real-data visual & architecture figures for CS331 TV1 report and slides (Tiêu chí 2.2 & 3).

Outputs under reports/tv1/figs/:
  1. fig_problem_tiny_zoom.png       - Real VisDrone UAV image + 4 crisp x6 zoomed <8 px crops + P3 note
  2. fig_qualitative_compare.png     - Side-by-side C0 vs A1-1+SAHI vs DENS_SF (winning + failure cases)
  3. fig_eada_heatmap_and_regions.png- Real EADA TRAIN-MONITOR error heatmap + Copy-Paste mosaic + SC-FRS bars
  4. fig_architecture_sage_uav.png   - Clean architecture comparison diagram: UAVGen/SAHI vs SAGE-UAV (TV1)

Usage:
  python scripts/make_visual_figures.py --artefacts demo/artefacts.json --out-dir reports/tv1/figs
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import numpy as np
from PIL import Image, ImageDraw

CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
SIZE_BINS = ['< 8 px', '8–16 px', '16–32 px', '≥ 32 px']
SIZE_COL_RGB = [(8, (230, 40, 40)), (16, (255, 145, 0)), (32, (245, 220, 35)), (1e9, (50, 195, 85))]
INK, MUTED, SURF = '#111827', '#4b5563', '#fcfcfb'


def size_color(w: float, h: float):
    s = (w * h) ** 0.5
    return next(c for lim, c in SIZE_COL_RGB if s < lim)


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    iw = max(0.0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    ih = max(0.0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def inside_xywh(b, c):
    return b[0] >= c[0] and b[1] >= c[1] and b[0] + b[2] <= c[0] + c[2] and b[1] + b[3] <= c[1] + c[3]


def match_dets(gts, dets, thr=0.5):
    real = [g for g in gts if not g.get('iscrowd')]
    crowd = [g for g in gts if g.get('iscrowd')]
    used, tp, fp = set(), [], []
    for d in sorted(dets, key=lambda x: -x['score']):
        best, bi = thr, None
        for i, g in enumerate(real):
            if i in used or g['category_id'] != d['category_id']:
                continue
            v = iou_xywh(d['bbox'], g['bbox'])
            if v >= best:
                best, bi = v, i
        if bi is not None:
            used.add(bi)
            tp.append(d)
        elif any(iou_xywh(d['bbox'], c['bbox']) > 0.5 or inside_xywh(d['bbox'], c['bbox']) for c in crowd):
            continue
        else:
            fp.append(d)
    fn = [g for i, g in enumerate(real) if i not in used]
    return tp, fp, fn


def make_problem_tiny_zoom(art, by_name, anns, cats, out_path: Path):
    fname = '0000269_00001_d_0000348.jpg'
    im = by_name[fname]
    src = Image.open(Path(art['img_dir']) / fname).convert('RGB')
    vis = src.copy()
    dr = ImageDraw.Draw(vis)

    tiny_cands = []
    counts = [0, 0, 0, 0]
    for a in anns[im['id']]:
        x, y, w, h = a['bbox']
        if a.get('iscrowd'):
            dr.rectangle((x, y, x + w, y + h), outline=(170, 170, 170), width=1)
            continue
        s = (w * h) ** 0.5
        col = size_color(w, h)
        dr.rectangle((x, y, x + w, y + h), outline=col, width=2)
        idx = 0 if s < 8 else 1 if s < 16 else 2 if s < 32 else 3
        counts[idx] += 1
        if 3.5 <= s < 8.0 and 24 < x < im['width'] - 24 and 24 < y < im['height'] - 24:
            tiny_cands.append(a)

    picked = []
    for a in sorted(tiny_cands, key=lambda z: (z['category_id'] != 1, -(z['bbox'][2] * z['bbox'][3]))):
        cx, cy = a['bbox'][0] + a['bbox'][2] / 2, a['bbox'][1] + a['bbox'][3] / 2
        if all(((cx - (p['bbox'][0] + p['bbox'][2] / 2)) ** 2 + (cy - (p['bbox'][1] + p['bbox'][3] / 2)) ** 2) ** 0.5 > 55
               for p in picked):
            picked.append(a)
        if len(picked) == 4:
            break

    fig = plt.figure(figsize=(12.8, 5.6), facecolor=SURF)
    gs = fig.add_gridspec(3, 5, width_ratios=[1.18, 1.18, 1.18, 0.78, 0.78], height_ratios=[1.0, 1.0, 0.52],
                          wspace=0.14, hspace=0.30, left=0.02, right=0.98, top=0.86, bottom=0.09)
    ax_main = fig.add_subplot(gs[:, :3])
    ax_main.imshow(vis)
    ax_main.axis('off')
    for idx, a in enumerate(picked, 1):
        x, y, w, h = a['bbox']
        cx, cy = x + w / 2, y + h / 2
        ax_main.add_patch(Rectangle((cx - 18, cy - 18), 36, 36, fill=False, edgecolor='#ffffff', lw=2.0))
        ax_main.add_patch(Rectangle((cx - 18, cy - 18), 36, 36, fill=False, edgecolor='#ef4444', lw=1.1, ls='--'))
        ax_main.text(cx - 18, cy - 24, f'#{idx}', color='#ffffff', fontsize=8.5, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.15', facecolor='#dc2626', edgecolor='none'))
    ax_main.set_title(
        f'Ảnh VisDrone VAL ({fname}, {im["width"]}×{im["height"]} px — {sum(counts)} vật: '
        f'{counts[0]} <8px, {counts[1]} 8–16px, {counts[2]} 16–32px, {counts[3]} ≥32px)',
        fontsize=9.2, color=INK, pad=6)

    for idx, a in enumerate(picked):
        r, c = divmod(idx, 2)
        ax = fig.add_subplot(gs[r, 3 + c])
        x, y, w, h = a['bbox']
        cx, cy = x + w / 2, y + h / 2
        half = 16
        crop = src.crop((cx - half, cy - half, cx + half, cy + half)).resize((192, 192), Image.NEAREST)
        cd = ImageDraw.Draw(crop)
        sc = 192 / (2 * half)
        cd.rectangle(((x - (cx - half)) * sc, (y - (cy - half)) * sc,
                      (x + w - (cx - half)) * sc, (y + h - (cy - half)) * sc), outline=(235, 35, 35), width=3)
        ax.imshow(crop)
        ax.axis('off')
        ax.set_title(f'#{idx + 1} {cats[a["category_id"]]} ({w:.0f}×{h:.0f} px)', fontsize=8.6, color=INK, pad=4)

    # Clean explanation box in bottom-right cell
    ax_note = fig.add_subplot(gs[2, 3:])
    ax_note.set_xlim(0, 1)
    ax_note.set_ylim(0, 1)
    ax_note.axis('off')
    ax_note.add_patch(FancyBboxPatch((0.02, 0.08), 0.96, 0.84, boxstyle='round,pad=0.03,rounding_size=0.08',
                                     facecolor='#fef2f2', edgecolor='#fca5a5', lw=1.2))
    ax_note.text(0.5, 0.52,
                 'Phóng to ×6 vùng 32×32 px (4 vật < 8 px):\n'
                 'Qua tầng đặc trưng mịn nhất P3 (bước nhảy 8),\n'
                 'mỗi vật chỉ còn ≤ 1 ô đặc trưng → dễ bỏ sót\n'
                 'nếu không phóng to ảnh (cắt lát 2×2 ~1,8×).',
                 ha='center', va='center', fontsize=8.1, color='#991b1b', linespacing=1.35)

    handles = [
        Patch(facecolor='none', edgecolor='#e62828', lw=2, label='< 8 px (đỏ)'),
        Patch(facecolor='none', edgecolor='#ff9100', lw=2, label='8–16 px (cam)'),
        Patch(facecolor='none', edgecolor='#f5dc23', lw=2, label='16–32 px (vàng)'),
        Patch(facecolor='none', edgecolor='#32c355', lw=2, label='≥ 32 px (xanh)'),
        Patch(facecolor='none', edgecolor='#aaaaaa', lw=1.5, label='Vùng ignore (xám)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=8.6, bbox_to_anchor=(0.35, 0.012))
    fig.suptitle('Minh họa bài toán: Vật thể siêu nhỏ & dày đặc trong ảnh UAV VisDrone2019-DET',
                 fontsize=11.6, fontweight='bold', color=INK, y=0.96)
    fig.savefig(out_path, dpi=180, facecolor=SURF)
    plt.close(fig)
    print('saved', out_path)


def make_qualitative_compare(art, by_name, anns, out_path: Path):
    model_keys = [
        ('C0', 'C0 (baseline toàn ảnh)'),
        ('A1-1 + cắt lát', 'A1-1 + cắt lát 2×2 (E014)'),
        ('DENS_SF + cắt lát (E020, chốt cuối)', 'DENS_SF + cắt lát 2×2 (E020 ★)'),
    ]
    preds = {}
    for k, _ in model_keys:
        d = defaultdict(list)
        for x in json.loads(Path(art['predictions'][k]).read_text(encoding='utf-8')):
            if x['score'] >= 0.3:
                d[x['image_id']].append(x)
        preds[k] = d

    cases = [
        ('0000194_00399_d_0000121.jpg', 'Ca thắng điển hình (143 vật): DENS_SF tăng TP (84→102) & giảm 32 % báo động giả (FP 136→92) so với SAHI'),
        ('0000244_01000_d_0000003.jpg', 'Ca hạn chế trung thực (122 vật, 49 vật < 8 px): bay rất cao nên vẫn còn 63 vật bỏ sót (FN)'),
    ]
    fig = plt.figure(figsize=(13.6, 7.8), facecolor=SURF)
    gs = fig.add_gridspec(2, 3, left=0.015, right=0.985, top=0.815, bottom=0.025, wspace=0.04, hspace=0.40)

    for row, (fname, row_desc) in enumerate(cases):
        im = by_name[fname]
        src = Image.open(Path(art['img_dir']) / fname).convert('RGB')
        row_axes = []
        for col, (mkey, mlabel) in enumerate(model_keys):
            ax = fig.add_subplot(gs[row, col])
            row_axes.append(ax)
            img = src.copy()
            dr = ImageDraw.Draw(img)
            tp, fp, fn = match_dets(anns[im['id']], preds[mkey][im['id']])
            for rgb, grp, wd in (((50, 210, 85), tp, 2), ((235, 45, 45), fp, 2), ((45, 130, 255), fn, 2)):
                for o in grp:
                    x, y, w, h = o['bbox']
                    dr.rectangle((x, y, x + w, y + h), outline=rgb, width=wd)
            ax.imshow(img)
            ax.axis('off')
            hdr = f'{mlabel}\nTP={len(tp)}  |  FP={len(fp)}  |  FN={len(fn)}'
            ax.set_title(hdr, fontsize=8.8, color='#065f46' if col == 2 else INK,
                         fontweight='bold' if col == 2 else 'normal', pad=5)
        # Place row banner cleanly ABOVE the column titles using exact axes bbox
        pos = row_axes[1].get_position()
        y_banner = pos.y1 + 0.072
        fig.text(0.5, y_banner, row_desc, ha='center', va='center', fontsize=9.1, fontweight='bold',
                 color='#065f46' if row == 0 else '#991b1b',
                 bbox=dict(boxstyle='round,pad=0.28', facecolor='#ecfdf5' if row == 0 else '#fef2f2',
                           edgecolor='#6ee7b7' if row == 0 else '#fca5a5'))

    handles = [
        Patch(facecolor='none', edgecolor='#32d255', lw=2.2, label='Xanh lá: TP (phát hiện đúng)'),
        Patch(facecolor='none', edgecolor='#eb2d2d', lw=2.2, label='Đỏ: FP (báo động giả)'),
        Patch(facecolor='none', edgecolor='#2d82ff', lw=2.2, label='Xanh dương: FN (bỏ sót vật thật)'),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle('So sánh trực quan dự đoán trên ảnh VAL thật (ngưỡng điểm ≥ 0,30 · khớp IoU ≥ 0,50)',
                 fontsize=11.8, fontweight='bold', color=INK, y=0.98)
    fig.savefig(out_path, dpi=180, facecolor=SURF)
    plt.close(fig)
    print('saved', out_path)


def make_eada_and_regions(art, out_path: Path):
    ed = json.loads(Path(art['eada_errors']).read_text(encoding='utf-8'))
    reg = json.loads(Path(art['regions_summary']).read_text(encoding='utf-8'))['methods']
    syn_dir = Path(art['synthetic_sets']['A1_3'])
    syn_coco = json.loads((syn_dir / 'instances.json').read_text(encoding='utf-8'))
    syn_im = syn_coco['images'][5]
    syn_img = Image.open(syn_dir / 'images' / Path(syn_im['file_name']).name).convert('RGB')
    dr = ImageDraw.Draw(syn_img)
    n_boxes = 0
    for a in syn_coco['annotations']:
        if a['image_id'] == syn_im['id'] and not a.get('iscrowd'):
            x, y, w, h = a['bbox']
            dr.rectangle((x, y, x + w, y + h), outline=size_color(w, h), width=2)
            n_boxes += 1

    M = np.full((10, 4), np.nan)
    for k, v in ed['e_smoothed'].items():
        c, b = map(int, k.split('_'))
        M[c - 1, b] = v

    fig = plt.figure(figsize=(12.8, 5.9), facecolor=SURF)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.15], height_ratios=[1.20, 1.05],
                          wspace=0.22, hspace=0.40, left=0.11, right=0.96, top=0.88, bottom=0.09)

    ax_hm = fig.add_subplot(gs[:, 0])
    im_hm = ax_hm.imshow(M, cmap='YlOrRd', vmin=0.0, vmax=1.0, aspect='auto')
    ax_hm.set_xticks(range(4), SIZE_BINS, fontsize=8.8)
    ax_hm.set_yticks(range(10), CLASSES, fontsize=8.8)
    for i in range(10):
        for j in range(4):
            if not np.isnan(M[i, j]):
                val = M[i, j]
                ax_hm.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8.3,
                           fontweight='bold' if val >= 0.85 else 'normal',
                           color='#ffffff' if val >= 0.62 else INK)
    cb = fig.colorbar(im_hm, ax=ax_hm, fraction=0.045, pad=0.03)
    cb.ax.tick_params(labelsize=8)
    ax_hm.set_title(f'(a) ③ EADA: Tỷ lệ lỗi làm mượt $e_g$ trên TRAIN-MONITOR ($\\bar{{e}}={ed["e_bar"]:.2f}$)',
                    fontsize=9.6, color=INK, pad=8)

    ax_syn = fig.add_subplot(gs[0, 1])
    ax_syn.imshow(syn_img)
    ax_syn.axis('off')
    ax_syn.set_title(f'(b) Mẫu ảnh ghép 3×5 Copy-Paste ({syn_img.size[0]}×{syn_img.size[1]} px, {n_boxes} nhãn từ ① SC-FRS)',
                     fontsize=9.1, color=INK, pad=5)

    ax_bar = fig.add_subplot(gs[1, 1])
    ax_bar.set_facecolor(SURF)
    labels = ['Ngẫu nhiên\n(R1)', 'Mật độ\n(A1-1, ý tưởng FRE-DP)', '① SC-FRS\n(A1-3)']
    keys = ['random', 'density', 'scfrs']
    cov_tiny = [reg[k]['cov_tiny'] * 100 for k in keys]
    cuts = [reg[k]['cut_boxes_per_region'] for k in keys]
    x = np.arange(3)
    ax_bar2 = ax_bar.twinx()
    ax_bar.bar(x - 0.18, cov_tiny, 0.34, color='#2563eb', alpha=0.88, label='Phủ tiny Cov_tiny (%)')
    ax_bar2.bar(x + 0.18, cuts, 0.34, color='#ef4444', alpha=0.78, label='Box bị cắt / vùng (thấp = tốt)')
    for i, (cv, ct) in enumerate(zip(cov_tiny, cuts)):
        ax_bar.text(x[i] - 0.18, cv + 2.5, f'{cv:.1f}%', ha='center', fontsize=8.2, fontweight='bold', color='#1d4ed8')
        ax_bar2.text(x[i] + 0.18, ct + 0.10, f'{ct:.2f}', ha='center', fontsize=8.2, fontweight='bold', color='#b91c1c')
    ax_bar.set_xticks(x, labels, fontsize=8.5)
    ax_bar.set_ylim(0, 126)
    ax_bar2.set_ylim(0, 4.3)
    ax_bar.set_ylabel('Cov_tiny (%)', color='#1d4ed8', fontsize=8.5)
    ax_bar2.set_ylabel('Box bị cắt / vùng', color='#b91c1c', fontsize=8.5)
    ax_bar.set_title('(c) Chỉ số hình học chọn vùng trên toàn TRAIN-FIT (không phải AP)', fontsize=9.1, color=INK, pad=5)
    ax_bar.grid(axis='y', color='#e5e7eb', lw=0.7)
    ax_bar.spines['top'].set_visible(False)
    ax_bar2.spines['top'].set_visible(False)
    h1, l1 = ax_bar.get_legend_handles_labels()
    h2, l2 = ax_bar2.get_legend_handles_labels()
    ax_bar.legend(h1 + h2, l1 + l2, loc='upper center', ncol=2, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, 1.01))

    fig.suptitle('Phân tích mô-đun TV1: Bản đồ lỗi ngoài mẫu ③ EADA, ảnh ghép Copy-Paste & chỉ số hình học ① SC-FRS',
                 fontsize=11.2, fontweight='bold', color=INK, y=0.965)
    fig.savefig(out_path, dpi=180, facecolor=SURF)
    plt.close(fig)
    print('saved', out_path)


def _box(ax, x, y, w, h, title, subtitle, fc, ec, title_col=INK, sub_col='#374151',
         lw=1.6, title_fs=8.8, sub_fs=7.3, title_y=0.78, sub_y=0.35):
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.015',
                           facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * title_y, title, ha='center', va='center', fontsize=title_fs,
                fontweight='bold', color=title_col)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha='center', va='center', fontsize=sub_fs,
                color=sub_col, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=title_fs,
                fontweight='bold', color=title_col)


def _arrow(ax, x1, y1, x2, y2, col='#475569', rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 connectionstyle=f'arc3,rad={rad}',
                                 arrowstyle='-|>,head_length=6,head_width=3.5',
                                 color=col, lw=1.6))


def make_architecture_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(13.8, 7.6), facecolor=SURF)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.968, 'So sánh quy trình: Bài báo gốc (UAVGen + SAHI) so với Hệ thống cải tiến SAGE-UAV (TV1)',
            ha='center', va='center', fontsize=12.4, fontweight='bold', color=INK)

    # ===== TOP BAND: BASELINE PAPERS (UAVGen + SAHI) =====
    ax.add_patch(FancyBboxPatch((0.015, 0.655), 0.97, 0.275, boxstyle='round,pad=0.008,rounding_size=0.015',
                                facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1.2))
    ax.text(0.03, 0.905, 'A. PHƯƠNG PHÁP CÓ SẴN TRONG BÀI BÁO GỐC (UAVGen CVPR 2026 & SAHI ICIP 2022)',
            ha='left', va='center', fontsize=9.4, fontweight='bold', color='#475569')

    _box(ax, 0.03, 0.72, 0.145, 0.15, 'VisDrone2019-DET', '6.471 ảnh huấn luyện\n60–68% vật < 32 px', '#ffffff', '#94a3b8')
    _box(ax, 0.21, 0.72, 0.16, 0.15, 'FRE-DP (UAVGen)', 'K-means tâm hộp, đếm hộp\nKhông phạt cắt / không lỗi', '#f1f5f9', '#94a3b8')
    _box(ax, 0.405, 0.72, 0.165, 0.15, 'VPC-DM (FLUX.1-dev)', 'Train trên GPU A800\nChưa công bố mã/trọng số', '#fef2f2', '#fca5a5', '#991b1b')
    _box(ax, 0.605, 0.72, 0.155, 0.15, 'GFL–ResNet50–FPN', 'Học ở cỡ ảnh 1×\nVật <16px còn ~1 ô P3', '#f1f5f9', '#94a3b8')
    _box(ax, 0.795, 0.72, 0.175, 0.15, 'SAHI (ICIP 2022)', 'SF: patch cỡ ngẫu nhiên\nThư viện gộp GreedyNMM', '#fef2f2', '#fca5a5', '#991b1b')

    for x1, x2 in ((0.175, 0.21), (0.37, 0.405), (0.57, 0.605), (0.76, 0.795)):
        _arrow(ax, x1, 0.795, x2, 0.795, '#64748b')

    ax.text(0.5, 0.682,
            'Hạn chế quan sát được:   (1) VPC-DM chưa công bố mã, train trên A800   •   (2) Dữ liệu 1× kẹt trần độ phân giải (APs ≈ 13)   •   (3) GreedyNMM (bản cài lại) tụt −3,1 mAP & SF ngẫu nhiên dính góc trống',
            ha='center', va='center', fontsize=8.2, color='#b91c1c', fontweight='bold')

    # Transition arrow A -> B
    _arrow(ax, 0.5, 0.65, 0.5, 0.605, '#059669')
    ax.text(0.515, 0.628, 'Biến đổi & kiểm chứng có tách biến của TV1 (2 seed · VAL & test-dev 1 lần)',
            ha='left', va='center', fontsize=8.4, fontweight='bold', color='#047857')

    # ===== BOTTOM BAND: SAGE-UAV (TV1) =====
    ax.add_patch(FancyBboxPatch((0.015, 0.03), 0.97, 0.565, boxstyle='round,pad=0.008,rounding_size=0.015',
                                facecolor='#f0fdf4', edgecolor='#86efac', linewidth=1.4))
    ax.text(0.03, 0.572, 'B. QUY TRÌNH CẢI TIẾN SAGE-UAV — PHẦN THÀNH VIÊN 1 (chạy hoàn toàn trên Kaggle 2×T4 miễn phí)',
            ha='left', va='center', fontsize=9.4, fontweight='bold', color='#065f46')

    # Stage 1 (Data 1x)
    ax.text(0.03, 0.530, 'Chặng 1 (dữ liệu sinh 1×, E005–E013): xác nhận chọn vùng mật độ > ngẫu nhiên & chẩn đoán trần độ phân giải',
            ha='left', va='center', fontsize=8.2, style='italic', color='#1e40af')
    _box(ax, 0.03, 0.345, 0.165, 0.16, 'Chia theo chuỗi video', 'TRAIN-FIT (5.474 ảnh)\nTRAIN-MONITOR (997 ảnh)\nignore/others → iscrowd',
         '#eff6ff', '#60a5fa', '#1e3a8a', title_y=0.80, sub_y=0.35)
    _box(ax, 0.225, 0.345, 0.215, 0.16, '① SC-FRS & ③ EADA [TV1]', 'Trọng số nhỏ–hiếm–ngữ cảnh\nPhạt trùng/cắt · Lỗi MONITOR\n(A1-1 ≈ A1-3 > R1 ở cỡ 1×)',
         '#dbeafe', '#3b82f6', '#1e3a8a', title_y=0.80, sub_y=0.35)
    _box(ax, 0.47, 0.345, 0.185, 0.16, 'Copy-Paste 3×5 [thay FLUX]', '750 ảnh ghép 768×1280\nGiữ nguyên tỷ lệ gốc 1,04×\nKhông cần A800',
         '#eff6ff', '#60a5fa', '#1e3a8a', title_y=0.80, sub_y=0.35)
    _box(ax, 0.685, 0.345, 0.285, 0.16, 'GFL–ResNet50–FPN (T = 9.708 vòng)', 'A1-1 đạt 21,79 / 13,10 (VAL)\n5 hướng 1× (gồm NWD) đều kẹt APs ≈ 13\n→ Xác định nút thắt ĐỘ PHÂN GIẢI',
         '#ffffff', '#3b82f6', '#1e3a8a', title_y=0.80, sub_y=0.35)

    for x1, x2 in ((0.195, 0.225), (0.44, 0.47), (0.655, 0.685)):
        _arrow(ax, x1, 0.425, x2, 0.425, '#2563eb')

    # Clean orthogonal connector gutter between Stage 1 and Stage 2
    ax.plot([0.825, 0.825, 0.41, 0.41], [0.345, 0.305, 0.305, 0.268], color='#059669', lw=1.7)
    _arrow(ax, 0.41, 0.275, 0.41, 0.238, '#059669')
    ax.text(0.62, 0.317, 'Khởi tạo từ checkpoint A1-1 (2 seed 2026 & 2027)',
            ha='center', va='center', fontsize=7.9, color='#047857', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.16', facecolor='#f0fdf4', edgecolor='none'))

    # Stage 2 (1.8x Scale Alignment & TV1 SF)
    ax.text(0.03, 0.272, 'Chặng 2 (thang đo ~1,8×, E014–E021 — CẤU HÌNH CHỐT CUỐI TV1):',
            ha='left', va='center', fontsize=8.2, style='italic', color='#065f46', fontweight='bold')

    _box(ax, 0.03, 0.06, 0.255, 0.175, 'DENS_SF — Chọn lát mật độ [TV1 ★]',
         '1 lát 2×2/ảnh: 75% đông nhất + 25% ngẫu nhiên\n+65% nhãn dương, +86% vật < 16 px\nHơn SF_T (1 lát ngẫu nhiên) +0,47 / +0,63 APs',
         '#dcfce7', '#10b981', '#065f46', lw=2.0, title_fs=8.6, sub_fs=7.1, title_y=0.81, sub_y=0.35)
    _box(ax, 0.315, 0.06, 0.19, 0.175, 'Fine-tune GFL (+4.854)',
         'Khởi tạo từ A1-1 (2 seed)\nĐối chứng SF_C cùng số bước\nRòng +2,44 mAP / +2,25 APs',
         '#ffffff', '#10b981', '#065f46', lw=1.8, title_fs=8.6, sub_fs=7.2, title_y=0.81, sub_y=0.35)
    _box(ax, 0.535, 0.06, 0.225, 0.175, 'Cắt lát 2×2 + Lọc mép [TV1 ★]',
         '1 lượt toàn ảnh + 4 lát chồng 20%\nLọc mép trong (+0,46 mAP, E019)\nNMS 0,6 (+3,10 mAP vs NMM)',
         '#dcfce7', '#10b981', '#065f46', lw=2.0, title_fs=8.6, sub_fs=7.2, title_y=0.81, sub_y=0.35)
    _box(ax, 0.79, 0.06, 0.18, 0.175, 'KẾT QUẢ CHỐT (2 seed)',
         'VAL @100: 26,29 / 18,90 APs\n(+4,91 / +6,38 vs C0)\nTest-dev: 21,31 / 12,80\n−20,3% FP (11 ảnh demo)',
         '#065f46', '#047857', '#ffffff', sub_col='#ecfdf5', lw=2.0, title_fs=8.5, sub_fs=7.1, title_y=0.82, sub_y=0.36)

    for x1, x2 in ((0.285, 0.315), (0.505, 0.535), (0.76, 0.79)):
        _arrow(ax, x1, 0.148, x2, 0.148, '#059669')

    fig.savefig(out_path, dpi=180, facecolor=SURF)
    plt.close(fig)
    print('saved', out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artefacts', default='demo/artefacts.json')
    ap.add_argument('--out-dir', default='reports/tv1/figs')
    a = ap.parse_args()

    art = json.loads(Path(a.artefacts).read_text(encoding='utf-8'))
    gt = json.loads(Path(art['val_ann']).read_text(encoding='utf-8'))
    by_name = {im['file_name']: im for im in gt['images']}
    cats = {c['id']: c['name'] for c in gt['categories']}
    anns = defaultdict(list)
    for an in gt['annotations']:
        anns[an['image_id']].append(an)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_problem_tiny_zoom(art, by_name, anns, cats, out_dir / 'fig_problem_tiny_zoom.png')
    make_qualitative_compare(art, by_name, anns, out_dir / 'fig_qualitative_compare.png')
    make_eada_and_regions(art, out_dir / 'fig_eada_heatmap_and_regions.png')
    make_architecture_diagram(out_dir / 'fig_architecture_sage_uav.png')


if __name__ == '__main__':
    main()
