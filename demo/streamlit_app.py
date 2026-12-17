"""SAGE-UAV V3 — demo Streamlit: so sánh dự đoán GPU thật (V3), chạy phát hiện trực tiếp (CPU),
biểu đồ Pareto/Bootstrap (đọc trực tiếp từ docs/v3/*.json) và dữ liệu huấn luyện V1.

Chạy từ thư mục gốc repo (để nhận giao diện tối trong .streamlit/config.toml):
    powershell -ExecutionPolicy Bypass -File demo/run_streamlit_demo.ps1
hoặc:
    streamlit run demo/streamlit_app.py -- --artefacts demo/artefacts.json

Lưu ý minh bạch:
  - Tab 1 (So sánh V3) chạy NGOẠI TUYẾN từ tệp dự đoán GPU thật đã chấm (demo/demo_preds/*.json, top-500/ảnh),
    KHÔNG giả lập suy luận sống (mmcv 2.1.0 CPU không biên dịch sẵn kernel CUDA cho CARAFE).
  - Tab 2 (Chạy trực tiếp CPU) hỗ trợ chạy sống thật trên ảnh bất kỳ với các checkpoint FPN gốc
    (Baseline C0, E211 HR-DENS 9.708v, SAGE_FINAL_SF V1).
"""
import argparse
import hashlib
import io
import json
import math
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
V3_DOCS = ROOT / 'docs' / 'v3'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sage_infer as si  # noqa: E402
from sage_infer import CLASSES, find_densest_small_roi, match, match_detailed, open_image  # noqa: E402

CLASS_VI = ['người đi bộ', 'người', 'xe đạp', 'ô tô', 'xe van', 'xe tải', 'xe ba bánh', 'xe ba bánh mui', 'xe buýt', 'xe máy']
CLASS_COL = [
    (230, 25, 75), (245, 130, 48), (255, 225, 25), (60, 180, 75), (70, 240, 240),
    (0, 130, 200), (145, 30, 180), (240, 50, 230), (250, 190, 212), (210, 245, 60),
]
SIZE_COL = [
    (8, (239, 68, 68), '< 8 px'),
    (16, (245, 158, 11), '8–16 px'),
    (32, (250, 204, 21), '16–32 px'),
    (1e9, (34, 197, 94), '≥ 32 px'),
]
STATUS_COL = {
    'tp': (34, 197, 94),   # xanh lá
    'fp': (239, 68, 68),   # đỏ
    'ign': (148, 163, 184),
    'fn': (245, 158, 11),  # vàng cam
}
FIGS = ROOT / 'reports' / 'group' / 'slides_latex' / 'figs'


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artefacts', default=str(ROOT / 'demo' / 'artefacts.json'))
    ap.add_argument('--device', default='cpu')
    return ap.parse_known_args(sys.argv[1:])[0]


ARGS = parse_args()


@st.cache_data
def load_json_safe(path_str):
    p = Path(path_str)
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}


ART = load_json_safe(ARGS.artefacts)
CKPT_BASE = ART.get('ckpt_baseline', 'I:/cs331_kaggle_out/demo_ckpts/c0/runs/C0/work/iter_9708.pth')
CKPT_V1 = ART.get('ckpt_final', 'I:/cs331_kaggle_out/demo_ckpts/final/runs/SAGE_FINAL_SF/work/iter_4854.pth')
CKPT_E211 = ART.get('ckpt_v3_e211', 'I:/cs331_kaggle_out/trichh/cs331-v3-tv1-hr-dens-9708-2026/v1/runs/DENS/work/iter_9708.pth')


# ----------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner=False)
def load_model(ckpt):
    return si.load_model(ckpt, ARGS.device)


@st.cache_data(show_spinner=False)
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@st.cache_data(show_spinner='Đang tải ảnh từ link...', ttl=3600, max_entries=16)
def fetch_url(url, limit=25 << 20):
    import urllib.request
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError('Chỉ hỗ trợ liên kết http:// hoặc https:// hợp lệ.')
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (SAGE-UAV demo)'})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Ảnh lớn hơn 25 MB.')
    Image.open(io.BytesIO(data)).verify()
    return data


def size_of(w, h):
    s = (max(w, 0) * max(h, 0)) ** 0.5
    return next(i for i, (lim, _, _) in enumerate(SIZE_COL) if s < lim)


def draw_boxes(img, boxes, labels, color_by='lớp', width=2, gt=None, roi=None):
    im = img.copy()
    d = ImageDraw.Draw(im)
    if gt is not None:
        for (x, y, bw, bh) in gt:
            d.rectangle([x, y, x + bw, y + bh], outline=(255, 255, 255), width=1)
    for b, l in zip(boxes, labels):
        x1, y1, x2, y2 = [float(v) for v in b]
        c = CLASS_COL[int(l)] if color_by == 'lớp' else SIZE_COL[size_of(x2 - x1, y2 - y1)][1]
        d.rectangle([x1, y1, x2, y2], outline=c, width=width)
    if roi is not None:
        d.rectangle(list(roi), outline=(56, 189, 248), width=max(2, width + 1))
    return im


def draw_tpfpfn(img, res, width=2, show_fn=True, show_ign=False, roi=None):
    im = img.copy()
    d = ImageDraw.Draw(im)
    if show_fn:
        for b in res['fn_boxes']:
            x1, y1, x2, y2 = [float(v) for v in b]
            d.rectangle([x1, y1, x2, y2], outline=STATUS_COL['fn'], width=width)
    for b, stt in zip(res['boxes'], res['det_status']):
        if stt == 'ign' and not show_ign:
            continue
        x1, y1, x2, y2 = [float(v) for v in b]
        d.rectangle([x1, y1, x2, y2], outline=STATUS_COL[stt], width=width)
    if roi is not None:
        d.rectangle(list(roi), outline=(56, 189, 248), width=max(2, width + 1))
    return im


def crop_with_pad(pil, roi, boxes_xyxy=None, colors=None, width=2):
    x1, y1, x2, y2 = [int(v) for v in roi]
    crop = pil.crop((x1, y1, x2, y2)).copy()
    if boxes_xyxy is not None and colors is not None:
        d = ImageDraw.Draw(crop)
        for b, c in zip(boxes_xyxy, colors):
            bx1, by1, bx2, by2 = float(b[0]) - x1, float(b[1]) - y1, float(b[2]) - x1, float(b[3]) - y1
            if bx2 < 0 or by2 < 0 or bx1 > crop.width or by1 > crop.height:
                continue
            d.rectangle([bx1, by1, bx2, by2], outline=c, width=width)
    return crop


@st.cache_data
def load_val():
    ann, img_dir = ART.get('val_ann'), ART.get('img_dir')
    if not ann or not Path(ann).exists() or not img_dir or not Path(img_dir).exists():
        return {}, None, {}, {}
    coco = json.loads(Path(ann).read_text(encoding='utf-8'))
    files = {p.name for p in Path(img_dir).glob('*.jpg')}
    cat2label = {c['id']: CLASSES.index(c['name']) for c in coco['categories'] if c['name'] in CLASSES}
    id2fn = {im['id']: im['file_name'] for im in coco['images'] if im['file_name'] in files}
    gt = {f: {'boxes': [], 'labels': [], 'crowd': [], 'id': iid} for iid, f in id2fn.items()}
    for a in coco['annotations']:
        f = id2fn.get(a['image_id'])
        if f is None:
            continue
        if a.get('iscrowd') or a['category_id'] not in cat2label:
            gt[f]['crowd'].append(a['bbox'])
        else:
            gt[f]['boxes'].append(a['bbox'])
            gt[f]['labels'].append(cat2label[a['category_id']])
    return gt, img_dir, id2fn, cat2label


@st.cache_data(show_spinner=False)
def load_saved_preds(pred_path, id2fn, cat2label):
    p = Path(pred_path)
    if not p.is_file():
        return {}
    rows = json.loads(p.read_bytes())
    by = {fn: ([], [], []) for fn in id2fn.values()}
    for r in rows:
        fn = id2fn.get(r['image_id'])
        if fn is None or r['category_id'] not in cat2label:
            continue
        x, y, w, h = r['bbox']
        by[fn][0].append([x, y, x + w, y + h])
        by[fn][1].append(float(r['score']))
        by[fn][2].append(int(cat2label[r['category_id']]))
    return {
        fn: {
            'boxes': np.array(b, dtype=np.float32).reshape(-1, 4),
            'scores': np.array(s, dtype=np.float32),
            'labels': np.array(l, dtype=np.int64),
        }
        for fn, (b, s, l) in by.items()
    }


def run_with_progress(img_bytes, mode, run_base, ckpt_main, label_main):
    pil, _ = open_image(img_bytes)
    proc, grid, _ = si.plan(pil, mode)
    img = si.to_bgr(proc)
    total = si.n_passes(grid) + (1 if run_base else 0)
    bar = st.progress(0, text='Đang nạp mô hình (lần đầu mất khoảng 20 giây)… 0 %')
    done = [0]

    def step(label):
        def cb(_):
            done[0] += 1
            pct = round(100 * done[0] / total)
            bar.progress(pct, text=f'{label}… {pct} % (lượt mạng {done[0]}/{total})')
        return cb

    m_fin = load_model(ckpt_main)
    m_base = load_model(CKPT_BASE) if run_base else None
    res = {}
    if run_base:
        res['base'] = si.detect(m_base, img, 1, on_pass=step('Baseline C0 đang chạy'))
    res['final'] = si.detect(m_fin, img, grid, on_pass=step(f'{label_main} đang chạy'))
    bar.progress(100, text='Hoàn tất 100 %')
    time.sleep(0.3)
    bar.empty()
    return res


def box(html):
    st.markdown(f'<div class="sg-box">{html}</div>', unsafe_allow_html=True)


def fmt_pct(v):
    return '—' if (v is None or (isinstance(v, float) and math.isnan(v))) else f'{100 * v:.1f} %'


# ----------------------------------------------------------------------------- giao diện
st.set_page_config(page_title='SAGE-UAV V3 · Demo CS331', layout='wide')
st.markdown("""<style>
.block-container{padding-top:2.8rem;max-width:1540px}
.sg-title{background:linear-gradient(90deg,#312E81,#4F46E5 55%,#7C3AED);color:#fff;padding:.95rem 1.25rem;
  border-radius:10px;font-size:1.5rem;font-weight:700;letter-spacing:.2px}
.sg-sub{color:#C7D2FE;margin:.4rem 0 .9rem 0;font-size:.96rem}
.sg-box{background:#181430;border-left:4px solid #6366F1;padding:.65rem .95rem;border-radius:6px;margin:.45rem 0}
.sg-badge{display:inline-block;background:#1E293B;border:1px solid #38BDF8;color:#BAE6FD;
  padding:.18rem .55rem;border-radius:999px;font-size:.80rem;font-weight:600;margin-right:.4rem}
.sg-badge-ok{border-color:#22C55E;color:#BBF7D0}
.sg-empty{border:1px dashed #4B3F72;border-radius:10px;padding:3rem 1rem;text-align:center;color:#94A3B8}
.sg-head{font-size:1.05rem;font-weight:600;color:#E0E7FF;margin:.25rem 0 .45rem 0}
div[data-testid="stMetricValue"]{font-size:1.45rem}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="sg-title">SAGE-UAV V3 · Phát hiện vật thể nhỏ trong ảnh drone (CS331)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sg-sub"><b>GFL–ResNet50–FPN</b> cải tiến theo hướng <i>model- &amp; training-centric</i>: '
    '<code>FPN_CARAFE_AMP</code> (+0,87 % FLOPs) · <code>HR 2000×1200</code> + lịch <code>9.708v</code> · '
    '<code>SAHI 2×2 + Soft-NMS</code>. Tách minh bạch so sánh GPU ngoại tuyến và suy luận CPU trực tiếp.</div>',
    unsafe_allow_html=True,
)

gt_all, val_dir, id2fn, cat2label = load_val()
preds_v3_map = {k: v for k, v in ART.get('predictions_v3', {}).items() if Path(v).is_file()}
if not preds_v3_map:
    preds_v3_map = {k: v for k, v in ART.get('predictions', {}).items() if Path(v).is_file()}

live_ckpts = {}
if Path(CKPT_E211).is_file():
    live_ckpts['E211 HR-DENS 9.708v (V3, FPN gốc)'] = CKPT_E211
if Path(CKPT_V1).is_file():
    live_ckpts['SAGE_FINAL_SF (V1, FPN gốc)'] = CKPT_V1

with st.sidebar:
    st.header('Thiết lập chung')
    thr = st.slider(
        'Ngưỡng điểm hiển thị (score)', 0.05, 0.90, 0.35, 0.05,
        help='Chỉ ảnh hưởng hiển thị & đếm TP/FP/FN. Tệp dự đoán lưu tới top-500 hộp/ảnh từ score 0,05/0,001.',
    )
    cap_100 = st.checkbox(
        'Giới hạn top-100 hộp/ảnh (@100)', value=False,
        help='Bật để mô phỏng đúng trần @100 của thước đo COCOeval chính trên VisDrone.',
    )
    show_fn = st.checkbox('Hiện vật bỏ sót FN (chế độ TP/FP/FN)', value=True)
    show_roi_box = st.checkbox('Vẽ khung xanh vùng phóng to (ROI)', value=True)
    st.divider()
    st.caption(f'Ảnh VAL mẫu cục bộ: **{len(gt_all)}** ảnh')
    st.caption(f'Bộ dự đoán GPU V3 sẵn có: **{len(preds_v3_map)}**')
    st.caption(f'Thiết bị suy luận sống: **{ARGS.device.upper()}**')
    for name, p in [('Baseline C0', CKPT_BASE), ('E211 (V3 FPN)', CKPT_E211), ('SAGE_FINAL_SF (V1)', CKPT_V1)]:
        if Path(p).is_file():
            st.caption(f'✓ {name}: `{file_sha256(p)[:10]}…`')
        else:
            st.caption(f'— {name}: chưa có cục bộ')
    st.caption('ⓘ `E212 (FPN_CARAFE_AMP)` trình diễn ở Tab 1 bằng dự đoán GPU thật (mmcv CPU không có op CARAFE).')

tab_v3, tab_live, tab_res, tab_data = st.tabs([
    'So sánh V3 (dự đoán GPU thật)',
    'Chạy trực tiếp (CPU)',
    'Kết quả V3, Pareto & Bootstrap',
    'Dữ liệu nền V1',
])

# ========================================================================= TAB 1: V3 OFFLINE COMPARISON
with tab_v3:
    st.markdown(
        '<span class="sg-badge">NGOẠI TUYẾN · DỰ ĐOÁN GPU THẬT</span>'
        '<span class="sg-badge sg-badge-ok">KHỚP CHUẨN VISDRONE VAL (IoU ≥ 0,5)</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        'Đọc trực tiếp tệp dự đoán xuất từ Kaggle 2×T4 / Modal A100 (`top-500/ảnh`, `demo/subset_v3_preds.py`). '
        'Không giả lập suy luận sống. Cho phép so sánh cả mô hình thắng (`E212`, `E211`, `E206`) lẫn các nhánh âm (`E215`, `E198`, `E196`).'
    )

    if not gt_all or not preds_v3_map:
        st.warning('Chưa tìm thấy ảnh VAL mẫu hoặc `predictions_v3` trong `demo/artefacts.json`. Chạy `python demo/subset_v3_preds.py`.')
    else:
        model_names = list(preds_v3_map.keys())
        def_a = next((i for i, n in enumerate(model_names) if 'DENS_SF' in n), 0)
        def_b = next((i for i, n in enumerate(model_names) if 'E212' in n and 'soft' in n), len(model_names) - 1)

        img_names = sorted(gt_all.keys())
        img_labels = {}
        for fn in img_names:
            n_gt = len(gt_all[fn]['boxes'])
            n_16 = sum((w * h) ** 0.5 < 16 for _, _, w, h in gt_all[fn]['boxes'])
            img_labels[fn] = f'{fn}  ({n_gt} GT · {n_16} vật <16 px)'
        def_img = img_names.index('0000291_00001_d_0000868.jpg') if '0000291_00001_d_0000868.jpg' in img_names else 0

        c1, c2, c3, c4 = st.columns([1.4, 1.15, 1.15, 0.9])
        with c1:
            sel_img = st.selectbox('Chọn ảnh VisDrone VAL mẫu', img_names, index=def_img, format_func=lambda f: img_labels[f])
        with c2:
            mod_a = st.selectbox('Mô hình A (trái — đối chứng)', model_names, index=def_a)
        with c3:
            mod_b = st.selectbox('Mô hình B (phải — cải tiến)', model_names, index=def_b)
        with c4:
            v3_color = st.selectbox('Tô màu khung theo', ['TP / FP / FN', 'kích thước', 'lớp'])

        pil = Image.open(Path(val_dir) / sel_img).convert('RGB')
        gt = gt_all[sel_img]
        pa = load_saved_preds(preds_v3_map[mod_a], id2fn, cat2label)[sel_img]
        pb = load_saved_preds(preds_v3_map[mod_b], id2fn, cat2label)[sel_img]

        cap = 100 if cap_100 else 0
        ra = match_detailed(pa, gt['boxes'], gt['labels'], gt['crowd'], thr, cap=cap)
        rb = match_detailed(pb, gt['boxes'], gt['labels'], gt['crowd'], thr, cap=cap)

        # ROI zoom selector
        auto_roi = find_densest_small_roi(gt['boxes'], pil.width, pil.height, crop_w=420, crop_h=280)
        rc1, rc2, rc3, rc4 = st.columns([1.2, 1, 1, 1])
        with rc1:
            roi_mode = st.radio('Vùng phóng to cận cảnh (ROI)', ['Tự động (dày <16 px nhất)', 'Tùy chỉnh'], horizontal=True)
        if roi_mode == 'Tùy chỉnh':
            with rc2:
                rx = st.slider('Tọa độ X góc trái', 0, max(0, pil.width - 160), auto_roi[0], 10)
            with rc3:
                ry = st.slider('Tọa độ Y góc trên', 0, max(0, pil.height - 120), auto_roi[1], 10)
            with rc4:
                rsize = st.slider('Chiều rộng ô (px)', 160, min(900, pil.width), 420, 20)
            rh = min(round(rsize * 2 / 3), pil.height - ry)
            rw = min(rsize, pil.width - rx)
            roi = (rx, ry, rx + rw, ry + rh)
        else:
            roi = auto_roi

        roi_draw = roi if show_roi_box else None
        lw = max(2, round(max(pil.size) / 900))
        col_l, col_r = st.columns(2, gap='medium')
        for col, title, res in [(col_l, mod_a, ra), (col_r, mod_b, rb)]:
            with col:
                st.markdown(f'**{title}**')
                if v3_color == 'TP / FP / FN':
                    vis = draw_tpfpfn(pil, res, width=lw, show_fn=show_fn, roi=roi_draw)
                else:
                    vis = draw_boxes(pil, res['boxes'], res['labels'], v3_color, width=lw, gt=None, roi=roi_draw)
                st.image(vis, width='stretch')
                m1, m2, m3, m4 = st.columns(4)
                m1.metric('Tìm đúng (TP)', res['tp'])
                m2.metric('Báo nhầm (FP)', res['fp'])
                m3.metric('Bỏ sót (FN)', res['fn'])
                m4.metric('Precision / R<32', f"{fmt_pct(res['precision'])}", f"R<32: {fmt_pct(res['recall_small'])}", delta_color='off')

        dtp = rb['tp'] - ra['tp']
        dfp = rb['fp'] - ra['fp']
        dfn = rb['fn'] - ra['fn']
        box(
            f"<b>Chênh lệch ({mod_b} so với {mod_a}) trên <code>{sel_img}</code></b> "
            f"(ngưỡng <code>{thr:.2f}</code>{', trần <code>@100</code>' if cap_100 else ', không giới hạn @100'}): "
            f"TP <b>{dtp:+d}</b> · FP <b>{dfp:+d}</b> · FN <b>{dfn:+d}</b> · "
            f"Precision {fmt_pct(ra['precision'])} → <b>{fmt_pct(rb['precision'])}</b> · "
            f"Recall vật nhỏ &lt;32 px {fmt_pct(ra['recall_small'])} → <b>{fmt_pct(rb['recall_small'])}</b> "
            f"({len(gt['boxes'])} GT dương, {ra['n_small']} vật &lt;32 px)."
        )

        if v3_color == 'TP / FP / FN':
            st.markdown(
                '<span style="color:#22c55e">■</span> TP (tìm đúng, IoU ≥ 0,5) &nbsp;·&nbsp; '
                '<span style="color:#ef4444">■</span> FP (báo nhầm) &nbsp;·&nbsp; '
                '<span style="color:#f59e0b">■</span> FN (bỏ sót) &nbsp;·&nbsp; '
                '<span style="color:#38bdf8">□</span> Vùng phóng to ROI',
                unsafe_allow_html=True,
            )
        elif v3_color == 'kích thước':
            st.markdown(' · '.join(f'<span style="color:rgb{c}">■</span> {t}' for _, c, t in SIZE_COL), unsafe_allow_html=True)
        else:
            st.markdown(' · '.join(f'<span style="color:rgb{CLASS_COL[i]}">■</span> {CLASS_VI[i]}' for i in range(10)), unsafe_allow_html=True)

        # Zoomed 3-column crop
        st.markdown(f'<div class="sg-head">Phóng to cận cảnh ROI: x={roi[0]}..{roi[2]}, y={roi[1]}..{roi[3]} ({roi[2]-roi[0]}×{roi[3]-roi[1]} px)</div>', unsafe_allow_html=True)
        zc1, zc2, zc3 = st.columns(3, gap='small')
        gt_xyxy = [[x, y, x + w, y + h] for x, y, w, h in gt['boxes']]
        gt_cols = [SIZE_COL[size_of(w, h)][1] for _, _, w, h in gt['boxes']]
        with zc1:
            st.image(crop_with_pad(pil, roi, gt_xyxy, gt_cols, width=2), width='stretch', caption='Nhãn thật (GT, tô theo kích thước)')
        for zcol, title, res in [(zc2, mod_a, ra), (zc3, mod_b, rb)]:
            b_list, c_list = [], []
            if v3_color == 'TP / FP / FN':
                if show_fn:
                    for b in res['fn_boxes']:
                        b_list.append(b); c_list.append(STATUS_COL['fn'])
                for b, stt in zip(res['boxes'], res['det_status']):
                    if stt == 'ign':
                        continue
                    b_list.append(b); c_list.append(STATUS_COL[stt])
            else:
                for b, l in zip(res['boxes'], res['labels']):
                    b_list.append(b)
                    c_list.append(CLASS_COL[int(l)] if v3_color == 'lớp' else SIZE_COL[size_of(b[2] - b[0], b[3] - b[1])][1])
            with zcol:
                st.image(crop_with_pad(pil, roi, b_list, c_list, width=2), width='stretch', caption=title)

        # Per-size-bin table on this image
        bc1, bc2 = st.columns([1.15, 1])
        with bc1:
            st.markdown('<div class="sg-head">Phân rã 4 nhóm kích thước trên ảnh đang xem</div>', unsafe_allow_html=True)
            brows = []
            for lbl in ['< 8 px', '8–16 px', '16–32 px', '≥ 32 px']:
                ba, bb = ra['bins'][lbl], rb['bins'][lbl]
                brows.append({
                    'Nhóm cỡ': lbl,
                    'Số GT': ba['n_gt'],
                    'TP (A)': ba['tp'],
                    'TP (B)': bb['tp'],
                    'ΔTP': bb['tp'] - ba['tp'],
                    'Recall (A)': fmt_pct(ba['recall']),
                    'Recall (B)': fmt_pct(bb['recall']),
                })
            st.dataframe(brows, width='stretch', hide_index=True)
        with bc2:
            with st.expander('So sánh số hộp theo 10 lớp trên ảnh đang xem', expanded=True):
                crows = []
                for i in range(10):
                    n_g = gt['labels'].count(i)
                    n_a = int((ra['labels'] == i).sum())
                    n_b = int((rb['labels'] == i).sum())
                    if n_g == 0 and n_a == 0 and n_b == 0:
                        continue
                    crows.append({'Lớp': f'{CLASSES[i]} ({CLASS_VI[i]})', 'GT': n_g, 'A': n_a, 'B': n_b})
                st.dataframe(crows, width='stretch', hide_index=True)

# ========================================================================= TAB 2: LIVE CPU INFERENCE
with tab_live:
    st.markdown(
        '<span class="sg-badge sg-badge-ok">CHẠY SỐNG TRÊN CPU · KHÔNG GIẢ LẬP</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        'Tải ảnh drone bất kỳ để chạy suy luận thật bằng MMDetection (lưới cắt 2×2 chồng 20 %, lọc mép 2 px, NMS). '
        'Chỉ hỗ trợ các checkpoint dùng FPN gốc (`C0`, `E211 HR-DENS 9.708v`, `SAGE_FINAL_SF V1`) vì `mmcv 2.1.0` CPU '
        'không có kernel CUDA cho `CARAFE` (`E212`).'
    )
    col_in, col_prev = st.columns([1, 1.7], gap='large')
    with col_in:
        st.markdown('<div class="sg-head">1. Chọn ảnh &amp; mô hình CPU</div>', unsafe_allow_html=True)
        live_names = list(live_ckpts.keys())
        sel_live = st.selectbox('Mô hình chính (FPN gốc)', live_names if live_names else ['(thiếu checkpoint)'])
        grid_opt = st.selectbox(
            'Cắt lát khi suy luận',
            ['Tự động theo cỡ ảnh', 'Lưới 2×2 (giao thức đã chấm)', 'Lưới 3×3', 'Lưới 4×4', 'Không cắt (1 lượt toàn ảnh)'],
        )
        live_color = st.radio('Tô màu khung', ['lớp', 'kích thước'], horizontal=True, key='live_col')
        run_base = st.checkbox('Chạy kèm Baseline C0 (1 lượt toàn ảnh)', value=Path(CKPT_BASE).is_file())
        show_gt_live = st.checkbox('Hiện nhãn thật (khung trắng, ảnh mẫu VAL)', value=False)
        up = st.file_uploader('Tải ảnh drone lên', type=['jpg', 'jpeg', 'png', 'webp', 'bmp'])
        url = st.text_input('Hoặc dán link ảnh (http/https)', placeholder='https://.../anh-drone.jpg')
        sample = st.selectbox('Hoặc chọn ảnh mẫu VisDrone VAL', ['(không)'] + sorted(gt_all)) if gt_all else '(không)'

    img_bytes, gt_live, src = None, None, ''
    if up is not None:
        img_bytes, src = up.getvalue(), up.name
    elif url.strip():
        try:
            img_bytes, src = fetch_url(url.strip()), url.strip().split('/')[-1][:60]
        except Exception as e:  # noqa: BLE001
            with col_in:
                st.error(f'Không tải được ảnh từ link: {e}')
    elif sample != '(không)':
        img_bytes, src = (Path(val_dir) / sample).read_bytes(), sample
        gt_live = gt_all[sample]

    pil_live = None
    with col_prev:
        st.markdown('<div class="sg-head">2. Ảnh đầu vào</div>', unsafe_allow_html=True)
        if img_bytes is None:
            st.markdown('<div class="sg-empty">Chưa có ảnh. Tải ảnh lên, dán link hoặc chọn ảnh mẫu ở bên trái.</div>', unsafe_allow_html=True)
        else:
            try:
                pil_live, note = open_image(img_bytes)
            except Exception as e:  # noqa: BLE001
                st.error(f'Không đọc được file ảnh: {e}')
                st.stop()
            orig = pil_live.size
            mode = {'Lưới 2×2 (giao thức đã chấm)': 2, 'Lưới 3×3': 3, 'Lưới 4×4': 4, 'Không cắt (1 lượt toàn ảnh)': 1}.get(grid_opt, 'auto')
            pil_live, grid, plan_note = si.plan(pil_live, mode)
            st.image(pil_live, width='stretch')
            mode_txt = f'cắt lát {grid}×{grid}' if grid > 1 else '1 lượt toàn ảnh'
            npass = si.n_passes(grid)
            st.caption(
                f'{src} · gốc {orig[0]}×{orig[1]} px · xử lý {pil_live.width}×{pil_live.height} px · '
                f'{mode_txt} ({npass} lượt mạng, ~{4 * npass} giây trên CPU)'
                + (f' · {len(gt_live["boxes"])} GT dương' if gt_live else '')
            )
            for msg in (note, plan_note):
                if msg:
                    st.info(msg)
            ckpt_main = live_ckpts.get(sel_live, '')
            ready = bool(ckpt_main) and Path(ckpt_main).is_file() and (not run_base or Path(CKPT_BASE).is_file())
            clicked = st.button('Chạy phát hiện trực tiếp', type='primary', width='stretch', disabled=not ready)

    if pil_live is not None and live_names:
        ckpt_main = live_ckpts[sel_live]
        key = (hashlib.md5(img_bytes).hexdigest(), mode, run_base, ckpt_main)
        cache = st.session_state.setdefault('live_results', {})
        if clicked and key not in cache:
            cache[key] = run_with_progress(img_bytes, mode, run_base, ckpt_main, sel_live.split(' (')[0])
            while len(cache) > 8:
                cache.pop(next(iter(cache)))
        if (clicked or st.session_state.get('live_last') == key) and key in cache:
            st.session_state['live_last'] = key
            res = cache[key]
            st.divider()
            show = [('base', 'Baseline C0 · 1 lượt toàn ảnh')] if run_base else []
            show.append(('final', f'{sel_live} · {mode_txt}'))
            lw = max(2, round(max(pil_live.size) / 900))
            cols = st.columns(len(show), gap='medium')
            for col, (k, title) in zip(cols, show):
                r = res[k]
                m = r['scores'] >= thr
                with col:
                    st.markdown(f'**{title}**')
                    st.image(draw_boxes(pil_live, r['boxes'][m], r['labels'][m], live_color, width=lw,
                                        gt=gt_live['boxes'] if (gt_live and show_gt_live) else None), width='stretch')
                    a, b, c = st.columns(3)
                    a.metric('Phát hiện', int(m.sum()))
                    b.metric('Nhỏ < 32 px', int(sum(size_of(x[2] - x[0], x[3] - x[1]) < 3 for x in r['boxes'][m])))
                    c.metric('Thời gian CPU', f"{r['seconds']:.1f} s", f"{r['passes']} lượt", delta_color='off')
                    if gt_live:
                        s = match(r, gt_live['boxes'], gt_live['labels'], gt_live['crowd'], thr)
                        x1, x2, x3, x4 = st.columns(4)
                        x1.metric('TP', s['tp']); x2.metric('FP', s['fp']); x3.metric('FN', s['fn'])
                        x4.metric('R<32', fmt_pct(s['recall_small']))

# ========================================================================= TAB 3: V3 RESULTS, PARETO & BOOTSTRAP
with tab_res:
    st.subheader('1. Luồng kiến trúc SAGE-UAV V3 (tách sạch 3 lớp cải tiến)')
    st.graphviz_chart('''digraph{rankdir=LR;bgcolor="transparent";
      node[shape=box,style="rounded,filled",fillcolor="#1E1B4B",color="#818CF8",fontcolor="#EEF2FF",fontname=Arial,fontsize=11];
      edge[color="#A5B4FC"];
      a[label="Nền V1 (khóa)\\nA1-1 + TILES_DENS\\n(6.471 lát)"];
      b[label="Training-centric\\nHR 2000×1200\\n9.708v từ K09",fillcolor="#1E3A5F",color="#38BDF8"];
      c[label="Backbone\\nResNet-50\\n(BN đóng băng)"];
      d[label="Model-centric thuần\\nFPN_CARAFE_AMP\\n(3×3 → 5×5, +0,87% FLOPs)",fillcolor="#3B0764",color="#C084FC"];
      e[label="Head\\nGFLHead gốc\\n(QFL+DFL, ATSS)"];
      f[label="Inference-centric\\nSAHI 2×2 (5 lượt)\\n+ Soft-NMS (σ=0,5)",fillcolor="#064E3B",color="#34D399"];
      a->b->c->d->e->f}''')

    s3 = load_json_safe(V3_DOCS / 'stage3_analysis.json')
    s2 = load_json_safe(V3_DOCS / 'stage2_analysis.json')
    mc = load_json_safe(V3_DOCS / 'model_cost_table.json')
    tv2 = load_json_safe(V3_DOCS / 'tv2_ignore_audit.json')
    p2g = load_json_safe(V3_DOCS / 'p2_hr_cpu_gate.json')

    st.subheader('2. Bảng đối chứng tổng hợp V3 (`VAL 548 ảnh`, seed `2026`, `@100` — đọc trực tiếp JSON)')
    rows_tbl = [
        {'Mô hình': 'C0 baseline (V1 gốc, 1p 1333×800)', 'Lớp': 'Mốc gốc', 'Hard 5p mAP/APs': '21,38 / 12,52 (1p)', 'Soft 5p mAP': None, 'Soft 5p APs': None, 'GFLOPs/lượt': 428.74, 'Kết luận': 'Mốc gốc'},
        {'Mô hình': 'K30 DENS_SF (V1, 5p 1333×800)', 'Lớp': 'Data (V1)', 'Hard 5p mAP/APs': '26,38 / 18,78', 'Soft 5p mAP': None, 'Soft 5p APs': None, 'GFLOPs/lượt': 428.74, 'Kết luận': 'Mốc V1 (TB 2s: 26,29/18,90)'},
    ]
    if s3.get('models'):
        meta_map = [
            ('hr_dens', 'Training (HR)', 977.19, 'Nền V3'),
            ('b1_carafe', 'Model (CARAFE)', 985.66, 'Chốt neck'),
            ('e211_hr9708', 'Training (9.708v)', 977.19, 'Đối chứng GĐ4'),
            ('e212_carafe9708', 'Model + Train ★', 985.66, 'CHỐT (vượt Mức A s2026)'),
            ('e215_carafe_p2', 'Model (+P2)', 2695.11, 'LOẠI (2,73× FLOPs, −0,61)'),
        ]
        for k, cls, gf, verdict in meta_map:
            m = s3['models'][k]
            h, s = m['hard_5p_100'], m['soft_5p_100']
            rows_tbl.append({
                'Mô hình': m['label'], 'Lớp': cls,
                'Hard 5p mAP/APs': f"{h['mAP']:.2f} / {h['APs']:.2f}",
                'Soft 5p mAP': s['mAP'], 'Soft 5p APs': s['APs'],
                'GFLOPs/lượt': gf, 'Kết luận': verdict,
            })
    if s2.get('models'):
        for k, cls, verdict in [
            ('b2_dgqp', 'Model (DGQP)', 'TẮT (CI cắt 0)'),
            ('a1_ms', 'Train (MS-only)', 'LOẠI (−0,93)'),
            ('e196_snip_ms', 'Train (SNIP-MS)', 'LOẠI (−1,30)'),
        ]:
            m = s2['models'][k]
            h, s = m['hard_5p_100'], m['soft_5p_100']
            rows_tbl.append({
                'Mô hình': m['label'], 'Lớp': cls,
                'Hard 5p mAP/APs': f"{h['mAP']:.2f} / {h['APs']:.2f}",
                'Soft 5p mAP': s['mAP'], 'Soft 5p APs': s['APs'],
                'GFLOPs/lượt': 977.33 if k == 'b2_dgqp' else 977.19, 'Kết luận': verdict,
            })
    rows_tbl.append({'Mô hình': 'E198 RFLA-HR 4.854v', 'Lớp': 'Gán nhãn (RFLA)', 'Hard 5p mAP/APs': '25,22 / 19,14', 'Soft 5p mAP': 25.58, 'Soft 5p APs': 19.51, 'GFLOPs/lượt': 977.19, 'Kết luận': 'LOẠI (AP75 −3,69)'})
    st.dataframe(rows_tbl, width='stretch', hide_index=True)
    st.caption('Lưu ý: Mức A (29,29 mAP / 22,90 APs) là trung bình 2 seed (2026 & 2027). Cặp seed 2027 (E217–E218) đang chạy trên Modal; `test-dev` vẫn đang ĐÓNG.')

    if s3.get('models') and mc.get('complexity'):
        st.subheader('3. Đường cong Pareto (TFLOPs/ảnh vs mAP @100) & 4 nhóm kích thước')
        pc1, pc2 = st.columns(2, gap='medium')
        with pc1:
            fpn_s = mc['complexity']['gfl_fpn']['standard_1344x800']['total_gflops'] / 1000
            fpn_l = mc['complexity']['gfl_fpn']['hr_2016x1216']['total_gflops'] / 1000
            car_s = mc['complexity']['gfl_carafe']['standard_1344x800']['total_gflops'] / 1000
            car_l = mc['complexity']['gfl_carafe']['hr_2016x1216']['total_gflops'] / 1000
            pareto_df = pd.DataFrame([
                {'Cấu hình': 'C0 1p std', 'Nhóm': 'V1', 'TFLOPs': fpn_s, 'mAP': 21.38, 'APs': 12.52},
                {'Cấu hình': 'DENS_SF 5p std', 'Nhóm': 'V1', 'TFLOPs': 5 * fpn_s, 'mAP': 26.38, 'APs': 18.78},
                {'Cấu hình': 'HR 4854 5p soft', 'Nhóm': 'FPN', 'TFLOPs': 5 * fpn_l, 'mAP': 28.14, 'APs': 21.54},
                {'Cấu hình': 'E206 CARAFE 4854 5p soft', 'Nhóm': 'CARAFE', 'TFLOPs': 5 * car_l, 'mAP': 28.78, 'APs': 22.18},
                {'Cấu hình': 'E211 HR 9708 1p soft', 'Nhóm': 'FPN', 'TFLOPs': fpn_l, 'mAP': 28.96, 'APs': 20.66},
                {'Cấu hình': 'E212 CARAFE 9708 1p soft', 'Nhóm': 'CARAFE', 'TFLOPs': car_l, 'mAP': 29.44, 'APs': 21.33},
                {'Cấu hình': 'E211 HR 9708 5p soft', 'Nhóm': 'FPN', 'TFLOPs': 5 * fpn_l, 'mAP': 30.15, 'APs': 23.12},
                {'Cấu hình': 'E212 CARAFE 9708 5p soft ★', 'Nhóm': 'CARAFE', 'TFLOPs': 5 * car_l, 'mAP': 30.69, 'APs': 23.69},
                {'Cấu hình': 'E211 HR 9708 10p HHS', 'Nhóm': 'FPN', 'TFLOPs': 5 * (fpn_s + fpn_l), 'mAP': 30.56, 'APs': 23.19},
                {'Cấu hình': 'E212 CARAFE 9708 10p HHS', 'Nhóm': 'CARAFE', 'TFLOPs': 5 * (car_s + car_l), 'mAP': 30.92, 'APs': 23.63},
            ])
            ch_p = alt.Chart(pareto_df).mark_circle(size=140).encode(
                x=alt.X('TFLOPs:Q', title='TFLOPs / ảnh'),
                y=alt.Y('mAP:Q', title='mAP @100 (VAL 548)', scale=alt.Scale(domain=[20.5, 31.8])),
                color=alt.Color('Nhóm:N', scale=alt.Scale(domain=['V1', 'FPN', 'CARAFE'], range=['#94A3B8', '#38BDF8', '#22C55E'])),
                tooltip=['Cấu hình', alt.Tooltip('TFLOPs:Q', format='.3f'), 'mAP', 'APs'],
            ).properties(height=320, title='Pareto: E212 5p (4,93 TFLOPs) thắng E211 10p (7,03 TFLOPs)')
            lbl_p = ch_p.mark_text(align='left', dx=8, dy=-4, fontSize=10, color='#E2E8F0').encode(text='Cấu hình:N')
            st.altair_chart(ch_p + lbl_p, width='stretch')

        with pc2:
            bin_rows = []
            for k, short in [('hr_dens', 'HR 4854'), ('b1_carafe', 'E206 4854'), ('e211_hr9708', 'E211 9708'), ('e212_carafe9708', 'E212 9708 ★'), ('e215_carafe_p2', 'E215 +P2')]:
                b = s3['models'][k]['soft_5p_bins_100']
                for bl in ['<8', '8-16', '16-32', '32+']:
                    bin_rows.append({'Mô hình': short, 'Cỡ': bl, 'AP': b[bl]['AP']})
            ch_b = alt.Chart(pd.DataFrame(bin_rows)).mark_bar().encode(
                x=alt.X('Cỡ:N', sort=['<8', '8-16', '16-32', '32+'], title='Nhóm kích thước (√w·h px)'),
                xOffset='Mô hình:N',
                y=alt.Y('AP:Q', title='AP @100 (5p soft)'),
                color='Mô hình:N',
                tooltip=['Mô hình', 'Cỡ', 'AP'],
            ).properties(height=320, title='4 size bins: E215 tăng <8 px nhưng sập 8–16 px (−1,31)')
            st.altair_chart(ch_b, width='stretch')

        st.subheader('4. Kiểm định Paired Bootstrap (`B=1.000`, cụm `K=76` chuỗi video) — Mảng TV2')
        bc_rows = []
        bs_cmp = s3['paired_bootstrap']['comparisons']
        label_pairs = [
            ('e212_vs_e211', 'E212 vs E211 (CARAFE ở 9.708v)'),
            ('e212_vs_b1_carafe', 'E212 vs E206 (lịch 9.708v trên CARAFE)'),
            ('e211_vs_hr_dens', 'E211 vs HR4854 (lịch 9.708v trên FPN)'),
            ('e215_vs_b1_carafe', 'E215 vs E206 (CARAFE+P2 âm)'),
        ]
        for cn, lbl in label_pairs:
            r = bs_cmp[cn]['soft_5p_video_cluster']
            for met in ('mAP', 'APs', 'AP75'):
                v = r[met]
                bc_rows.append({
                    'Cặp so sánh': lbl, 'Chỉ số': met,
                    'Δ điểm': v['point_delta'], 'CI thấp': v['ci95'][0], 'CI cao': v['ci95'][1],
                    'p(≤0)': v['p_le_0'], 'p(≥0)': v['p_ge_0'],
                })
        bdf = pd.DataFrame(bc_rows)
        fc1, fc2 = st.columns([1.25, 1])
        with fc1:
            sub = bdf[bdf['Chỉ số'].isin(['mAP', 'APs'])]
            base = alt.Chart(sub).encode(y=alt.Y('Cặp so sánh:N', title=None), color='Chỉ số:N')
            rule = base.mark_rule(strokeWidth=3).encode(x=alt.X('CI thấp:Q', title='Δ (soft 5p, 95% CI cluster K=76)'), x2='CI cao:Q')
            pts = base.mark_point(filled=True, size=90).encode(x='Δ điểm:Q', tooltip=['Cặp so sánh', 'Chỉ số', 'Δ điểm', 'CI thấp', 'CI cao', 'p(≤0)'])
            zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(strokeDash=[5, 4], color='#F87171').encode(x='x:Q')
            st.altair_chart((rule + pts + zero).properties(height=230, title='Forest plot 95% CI (không cắt 0 = có ý nghĩa thống kê)'), width='stretch')
        with fc2:
            st.dataframe(bdf, width='stretch', hide_index=True)

        st.subheader('5. So sánh AP trên 10 lớp VisDrone (`E211` vs `E212` vs `E215`, `5p soft @100`)')
        cl_rows = []
        for cl in s3['models']['e212_carafe9708']['soft_5p_per_class']:
            for k, nm in [('e211_hr9708', 'E211 HR 9708'), ('e212_carafe9708', 'E212 CARAFE 9708 ★'), ('e215_carafe_p2', 'E215 +P2')]:
                cl_rows.append({'Lớp': cl, 'Mô hình': nm, 'AP': s3['models'][k]['soft_5p_per_class'][cl]['mAP']})
        ch_cl = alt.Chart(pd.DataFrame(cl_rows)).mark_bar().encode(
            x=alt.X('Lớp:N', title=None, axis=alt.Axis(labelAngle=-25)),
            xOffset='Mô hình:N',
            y=alt.Y('AP:Q', title='AP @100'),
            color='Mô hình:N',
            tooltip=['Lớp', 'Mô hình', 'AP'],
        ).properties(height=280)
        st.altair_chart(ch_cl, width='stretch')

    if tv2.get('part_b_atss_prior_ignore') and p2g.get('configs'):
        st.subheader('6. Kiểm toán cơ chế nhánh âm (`GEOMETRY` CPU — TV2)')
        ac1, ac2 = st.columns(2)
        with ac1:
            modes = tv2['part_b_atss_prior_ignore']['tiles_dens_100']['modes']
            srows = []
            for mk, lbl in [
                ('baseline_off', 'Tắt ignore'),
                ('orig_crowd_only', '+ orig_crowd'),
                ('orig_plus_cut', '+ cut_crowd'),
                ('orig_cut_plus_snip240', '+ SNIP(240) [E196]'),
            ]:
                mv = modes[mk]
                srows.append({
                    'Chế độ (100 lát TILES_DENS)': lbl,
                    'Prior bị ignore (%)': mv['ignored_priors_pct'],
                    'Mất tổng pos (%)': mv['pos_lost_pct'],
                    'Mất pos ≥96 px (%)': mv['by_bin']['>=96']['pos_lost_pct'],
                    'GT mất sạch pos': mv['gt_lost_all_pos_vs_baseline'],
                })
            st.dataframe(srows, width='stretch', hide_index=True)
        with ac2:
            rfla = tv2['part_c_fpn_shapes_and_rfla_2stage']['rfla_2stage_comparison']
            rrows = []
            for rk, rv in rfla.items():
                rrows.append({
                    'Assigner (5.178 GT)': rk,
                    'Bỏ đói <8 px (%)': rv['<8']['zero_pos_gt_pct'],
                    'Ngoài GT <8 px (%)': rv['<8']['pos_outside_gt_pct'],
                    'Ngoài GT chung (%)': rv['all']['pos_outside_gt_pct'],
                    'Cạnh DFL âm (%)': rv['all']['dfl_neg_edge_pct'],
                })
            st.dataframe(rrows, width='stretch', hide_index=True)
            st.caption('Lưu ý: kiểm toán này đo trên 100 ảnh TRAIN-FIT (5.178 GT); kiểm toán `stage1_cpu_audit.json` trên mẫu 100 ảnh khác (5.467 GT) cho kết quả tương tự (`73,69 %` ngoài GT `<8 px`).')

# ========================================================================= TAB 4: V1 DATA VIEWER
with tab_data:
    st.markdown('Dữ liệu nền V1 được giữ cố định trong toàn bộ V3 (`A1_1` 750 ảnh ghép + `TILES_DENS` 6.471 lát mật độ).')
    syn = ART.get('synthetic_sets', {})

    @st.cache_data
    def load_syn(d):
        p = Path(d) / 'instances.json'
        if not p.exists():
            return None
        c = json.loads(p.read_text(encoding='utf-8'))
        by = defaultdict(list)
        for a in c['annotations']:
            by[a['image_id']].append(a)
        return c['images'], by, {a['id']: a for a in c['annotations']}

    st.subheader('1. Ảnh ghép mật độ `A1_1` (750 ảnh mosaic `3×5`)')
    a11 = load_syn(syn['A1_1']) if syn.get('A1_1') else None
    if a11:
        ims, by, _ = a11
        k = st.slider('Ảnh ghép số', 0, len(ims) - 1, 0)
        im = ims[k]
        pim = Image.open(Path(syn['A1_1']) / 'images' / im['file_name']).convert('RGB')
        d = ImageDraw.Draw(pim)
        anns = by[im['id']]
        for a in anns:
            x, y, w, h = a['bbox']
            col = (120, 120, 120) if a.get('iscrowd') else SIZE_COL[size_of(w, h)][1]
            d.rectangle([x, y, x + w, y + h], outline=col, width=1)
        c1, c2 = st.columns([3, 1])
        c1.image(pim, width='stretch')
        pos = [a for a in anns if not a.get('iscrowd')]
        c2.metric('Nhãn dương', len(pos))
        c2.metric('Vật nhỏ < 32 px', sum(size_of(*a['bbox'][2:]) < 3 for a in pos))
        c2.metric('Khung bị cắt/bỏ qua', len(anns) - len(pos))
    else:
        st.info('Chưa có đường dẫn `synthetic_sets.A1_1` cục bộ.')

    st.subheader('2. Hiệu chỉnh nhãn `B1-v2` trên `R1` (lịch sử TV2 V1)')
    r1 = load_syn(syn['R1']) if syn.get('R1') else None
    edits_p = ART.get('b1v2_edits', 'I:/cs331_kaggle_out/tv2_assets_v1/tv2_assets/b1v2_adjust_full.json')
    if r1 and Path(edits_p).exists():
        edits = json.loads(Path(edits_p).read_text(encoding='utf-8'))['edits']
        ims, by, aid = r1
        cnt = Counter(aid[int(i)]['image_id'] for i in edits if int(i) in aid)
        cand = [im for im in ims if cnt.get(im['id'], 0) >= 5]
        k = st.slider('Ảnh có khung được sửa', 0, len(cand) - 1, 0)
        im = cand[k]
        pim = Image.open(Path(syn['R1']) / 'images' / im['file_name']).convert('RGB')
        d = ImageDraw.Draw(pim)
        changed = []
        for a in by[im['id']]:
            e = edits.get(str(a['id']))
            if e is None:
                continue
            x, y, w, h = a['bbox']
            d.rectangle([x, y, x + w, y + h], outline=(230, 40, 40), width=2)
            X, Y, W, H = e
            d.rectangle([X, Y, X + W, Y + H], outline=(60, 220, 90), width=2)
            changed.append((a['bbox'], e))
        c1, c2 = st.columns([3, 1])
        c1.image(pim, width='stretch')
        c2.markdown('<span style="color:#e62828">■</span> khung gốc &nbsp; <span style="color:#3cdc5a">■</span> sau sửa', unsafe_allow_html=True)
        c2.metric('Khung được sửa', len(changed))
        if changed:
            shift = [((e[0] + e[2] / 2 - b[0] - b[2] / 2) ** 2 + (e[1] + e[3] / 2 - b[1] - b[3] / 2) ** 2) ** 0.5 for b, e in changed]
            c2.metric('Dịch tâm TB', f'{np.mean(shift):.1f} px')
    else:
        st.info('Chưa có `R1` hoặc `b1v2_adjust_full.json` cục bộ.')
