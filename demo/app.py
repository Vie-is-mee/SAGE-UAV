"""SAGE-UAV demo (TV1): runs on a laptop CPU from precomputed artefacts, no GPU or MMDetection needed.

Tabs
  1. Ảnh & nhãn      : VisDrone VAL image with ground truth coloured by size; zoom on objects < 8 px.
  2. Chọn vùng (①)    : geometric coverage of the four region-selection methods on real TRAIN-FIT labels.
  3. Lỗi theo ô (③)   : smoothed out-of-sample error per (class x size) cell on TRAIN-MONITOR.
  4. Ảnh tổng hợp     : copy-paste mosaics produced by the generator, with their labels.
  5. Dự đoán          : side-by-side comparison of C0 / A1-1 / A1-1 + SAHI / SF_T / DENS_SF (E020) vs ground truth, with TP/FP/FN counts.

Usage:  python demo/app.py --artefacts demo/artefacts.json
`artefacts.json` lists local paths (see demo/README.md); nothing is downloaded at run time.
"""
import argparse
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
SIZE_COL = [(8, (230, 40, 40)), (16, (255, 150, 0)), (32, (250, 230, 40)), (1e9, (60, 200, 90))]
SIZE_BINS = ['<8', '8-16', '16-32', '≥32']


def size_colour(w, h):
    s = (w * h) ** 0.5
    return next(c for lim, c in SIZE_COL if s < lim)


def load(a):
    art = json.loads(Path(a).read_text(encoding='utf-8'))
    gt = json.loads(Path(art['val_ann']).read_text(encoding='utf-8'))
    img_dir = Path(art['img_dir'])
    files = sorted(p.name for p in img_dir.glob('*.jpg'))
    by_name = {im['file_name']: im for im in gt['images'] if im['file_name'] in set(files)}
    cats = {c['id']: c['name'] for c in gt['categories']}
    anns = defaultdict(list)
    for an in gt['annotations']:
        anns[an['image_id']].append(an)
    preds = {}
    for name, path in art.get('predictions', {}).items():
        p = Path(path)
        if p.exists():
            d = defaultdict(list)
            for x in json.loads(p.read_text(encoding='utf-8')):
                d[x['image_id']].append(x)
            preds[name] = d
    return art, img_dir, files, by_name, cats, anns, preds


def iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    iw = max(0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    ih = max(0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def match(gts, dets, thr=0.5):
    """Greedy per-class matching by score (COCO-like, IoU 0.5). Crowd GT absorbs detections without counting."""
    real = [g for g in gts if not g.get('iscrowd')]
    crowd = [g for g in gts if g.get('iscrowd')]
    used, tp, fp = set(), [], []
    for d in sorted(dets, key=lambda x: -x['score']):
        best, bi = thr, None
        for i, g in enumerate(real):
            if i in used or g['category_id'] != d['category_id']:
                continue
            v = iou(d['bbox'], g['bbox'])
            if v >= best:
                best, bi = v, i
        if bi is not None:
            used.add(bi)
            tp.append(d)
        elif any(iou(d['bbox'], c['bbox']) > 0.5 or _inside(d['bbox'], c['bbox']) for c in crowd):
            continue
        else:
            fp.append(d)
    fn = [g for i, g in enumerate(real) if i not in used]
    return tp, fp, fn


def _inside(b, c):
    return b[0] >= c[0] and b[1] >= c[1] and b[0] + b[2] <= c[0] + c[2] and b[1] + b[3] <= c[1] + c[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artefacts', default=str(Path(__file__).with_name('artefacts.json')))
    ap.add_argument('--port', type=int, default=7860)
    a = ap.parse_args()
    art, img_dir, files, by_name, cats, anns, preds = load(a.artefacts)

    # ---------- tab 1
    def show_gt(fname):
        im = by_name[fname]
        img = Image.open(img_dir / fname).convert('RGB')
        dr = ImageDraw.Draw(img)
        tiny = []
        for an in anns[im['id']]:
            x, y, w, h = an['bbox']
            if an.get('iscrowd'):
                dr.rectangle((x, y, x + w, y + h), outline=(150, 150, 150), width=1)
                continue
            dr.rectangle((x, y, x + w, y + h), outline=size_colour(w, h), width=2)
            if (w * h) ** 0.5 < 8:
                tiny.append(an)
        crops = []
        src = Image.open(img_dir / fname).convert('RGB')
        for an in tiny[:12]:
            x, y, w, h = an['bbox']
            cx, cy = x + w / 2, y + h / 2
            c = src.crop((cx - 16, cy - 16, cx + 16, cy + 16)).resize((128, 128), Image.NEAREST)
            ImageDraw.Draw(c).rectangle(((x - cx + 16) * 4, (y - cy + 16) * 4, (x - cx + 16 + w) * 4,
                                         (y - cy + 16 + h) * 4), outline=(230, 40, 40), width=2)
            crops.append((c, f"{cats[an['category_id']]} {w:.0f}×{h:.0f}px"))
        real = [x for x in anns[im['id']] if not x.get('iscrowd')]
        cnt = defaultdict(int)
        for an in real:
            s = (an['bbox'][2] * an['bbox'][3]) ** 0.5
            cnt[SIZE_BINS[next(i for i, (lim, _) in enumerate(SIZE_COL) if s < lim)]] += 1
        info = (f"{len(real)} đối tượng — " + ', '.join(f'{k}: {cnt[k]}' for k in SIZE_BINS) +
                ". Màu: đỏ <8, cam 8–16, vàng 16–32, xanh ≥32 px; xám = vùng ignore.")
        return img, crops, info

    # ---------- tab 2
    def regions_view():
        s = json.loads(Path(art['regions_summary']).read_text(encoding='utf-8'))['methods']
        names = {'random': 'Ngẫu nhiên (R1)', 'density': 'Mật độ (A1-1 ≈ FRE-DP)', 'tiny': 'Mật độ + nhỏ (A1-2)',
                 'scfrs': '① SC-FRS (A1-3)'}
        rows = [[names.get(k, k), round(v['cov_all'], 4), round(v['cov_tiny'], 4), round(v['objects_per_region'], 2),
                 round(v['cut_boxes_per_region'], 3), round(v['mean_pairwise_iou_same_image'], 4)] for k, v in s.items()]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.bar([r[0] for r in rows], [r[2] for r in rows], color='#4c72b0', label='Cov_tiny')
        ax.bar([r[0] for r in rows], [r[1] for r in rows], color='#dd8452', alpha=.8, label='Cov_all')
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', labelsize=7.5)
        ax.legend()
        ax.set_title('Độ phủ hình học (GEOMETRY, không phải AP)')
        fig.tight_layout()
        return rows, fig

    # ---------- tab 3
    def error_view():
        d = json.loads(Path(art['eada_errors']).read_text(encoding='utf-8'))
        M = np.full((10, 4), np.nan)
        for k, v in d['e_smoothed'].items():
            c, b = map(int, k.split('_'))
            M[c - 1, b] = v
        fig, ax = plt.subplots(figsize=(5.4, 5.0))
        im = ax.imshow(M, cmap='YlOrRd', vmin=0, vmax=1)
        ax.set_xticks(range(4), SIZE_BINS)
        ax.set_yticks(range(10), CLASSES)
        for i in range(10):
            for j in range(4):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                            color='white' if M[i, j] >= 0.62 else 'black')
        ax.set_title(f"Lỗi làm mượt e_g trên MONITOR (ē = {d['e_bar']:.2f})")
        fig.colorbar(im, ax=ax, fraction=.046)
        fig.tight_layout()
        return fig

    # ---------- tab 4
    syn_sets = {k: Path(v) for k, v in art.get('synthetic_sets', {}).items()}

    def syn_view(set_name, seed):
        if not set_name or set_name not in syn_sets:
            return None, 'Không tìm thấy tập tổng hợp.'
        root = syn_sets[set_name]
        coco = json.loads((root / 'instances.json').read_text(encoding='utf-8'))
        im = random.Random(int(seed or 0)).choice(coco['images'])
        img = Image.open(root / 'images' / Path(im['file_name']).name).convert('RGB')
        dr = ImageDraw.Draw(img)
        n = 0
        for an in coco['annotations']:
            if an['image_id'] == im['id']:
                x, y, w, h = an['bbox']
                dr.rectangle((x, y, x + w, y + h), outline=size_colour(w, h), width=2)
                n += 1
        return img, f"{im['file_name']} — {n} nhãn, {img.size[0]}×{img.size[1]} px"

    # ---------- tab 5
    def _draw_model(fname, model, thr):
        im = by_name[fname]
        img = Image.open(img_dir / fname).convert('RGB')
        dr = ImageDraw.Draw(img)
        dets = [d for d in preds[model][im['id']] if d['score'] >= thr]
        tp, fp, fn = match(anns[im['id']], dets)
        for col, group, wd in (((60, 200, 90), tp, 2), ((230, 40, 40), fp, 2), ((40, 120, 255), fn, 2)):
            for o in group:
                x, y, w, h = o['bbox']
                dr.rectangle((x, y, x + w, y + h), outline=col, width=wd)
        small_fn = sum((g['bbox'][2] * g['bbox'][3]) ** 0.5 < 16 for g in fn)
        txt = (f"**{model}** ({len(dets)} box ≥ {thr:.2f}): **TP {len(tp)}** (xanh lá) · **FP {len(fp)}** (đỏ) · "
               f"**FN {len(fn)}** (xanh dương; trong đó {small_fn} vật < 16 px).")
        return img, txt, tp, fp, fn

    def pred_compare(fname, model_a, model_b, thr):
        img_a, txt_a, _, _, _ = _draw_model(fname, model_a, thr)
        img_b, txt_b, _, _, _ = _draw_model(fname, model_b, thr)
        return img_a, img_b, f"{txt_a}\n\n{txt_b}\n\n*Khớp IoU ≥ 0,5 cùng lớp; vùng ignore không tính FP.*"

    def export(fname, model, thr):
        _, _, tp, fp, fn = _draw_model(fname, model, thr)
        out_dir = Path(art.get('export_dir', '.'))
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_model = re.sub(r'[^\w\-]+', '_', model).strip('_')
        out = out_dir / f"demo_{Path(fname).stem}_{safe_model}.json"
        out.write_text(json.dumps({'image': fname, 'model': model, 'score_thr': thr, 'tp': len(tp), 'fp': len(fp),
                                   'fn': len(fn), 'metrics_table': art.get('metrics_table', [])}, indent=1,
                                  ensure_ascii=False), encoding='utf-8')
        return str(out)

    pred_keys = list(preds)
    default_img = '0000194_00399_d_0000121.jpg' if '0000194_00399_d_0000121.jpg' in files else files[0]
    default_a = pred_keys[0] if pred_keys else None
    default_b = pred_keys[-1] if pred_keys else None

    with gr.Blocks(title='SAGE-UAV demo (TV1)') as app:
        gr.Markdown('## SAGE-UAV — phát hiện vật thể nhỏ trong ảnh UAV (VisDrone2019-DET · phần TV1)')
        with gr.Tab('1. Ảnh & nhãn'):
            f1 = gr.Dropdown(files, value=files[0], label='Ảnh VAL')
            with gr.Row():
                o1 = gr.Image(label='Nhãn thật', height=520)
                g1 = gr.Gallery(label='Phóng to vật < 8 px (×4)', columns=4, height=520)
            t1 = gr.Markdown()
            f1.change(show_gt, f1, [o1, g1, t1])
            app.load(show_gt, f1, [o1, g1, t1])
        with gr.Tab('2. Chọn vùng (①)'):
            df2 = gr.Dataframe(headers=['Cách chọn', 'Cov_all', 'Cov_tiny', 'Vật/vùng', 'Box bị cắt/vùng',
                                        'IoU vùng cùng ảnh'])
            p2 = gr.Plot()
            app.load(regions_view, None, [df2, p2])
        with gr.Tab('3. Lỗi theo ô (③)'):
            p3 = gr.Plot()
            app.load(error_view, None, p3)
        with gr.Tab('4. Ảnh tổng hợp'):
            with gr.Row():
                s4 = gr.Dropdown(list(syn_sets), value=next(iter(syn_sets), None), label='Tập sinh')
                n4 = gr.Number(0, label='Seed chọn ảnh', precision=0)
            o4 = gr.Image(height=520)
            t4 = gr.Markdown()
            for c in (s4, n4):
                c.change(syn_view, [s4, n4], [o4, t4])
            app.load(syn_view, [s4, n4], [o4, t4])
        with gr.Tab('5. Dự đoán (So sánh song song)'):
            with gr.Row():
                f5 = gr.Dropdown(files, value=default_img, label='Ảnh VAL')
                m5a = gr.Dropdown(pred_keys, value=default_a, label='Mô hình A (trái)')
                m5b = gr.Dropdown(pred_keys, value=default_b, label='Mô hình B (phải)')
                th5 = gr.Slider(0.05, 0.9, 0.3, step=0.05, label='Ngưỡng điểm')
            with gr.Row():
                o5a = gr.Image(label='Mô hình A', height=480)
                o5b = gr.Image(label='Mô hình B', height=480)
            t5 = gr.Markdown()
            gr.Dataframe(value=art.get('metrics_table', []), headers=art.get('metrics_headers'),
                         label='AP trên toàn VAL (COCO @100, số nhóm tự đo)')
            b5 = gr.Button('Xuất báo cáo JSON (Mô hình B)')
            out5 = gr.Textbox(label='Đã lưu')
            for c in (f5, m5a, m5b, th5):
                c.change(pred_compare, [f5, m5a, m5b, th5], [o5a, o5b, t5])
            app.load(pred_compare, [f5, m5a, m5b, th5], [o5a, o5b, t5])
            b5.click(export, [f5, m5b, th5], out5)
    app.launch(server_name='127.0.0.1', server_port=a.port)


if __name__ == '__main__':
    main()
