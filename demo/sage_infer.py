"""Lõi suy luận SAGE-UAV cho demo (không phụ thuộc Streamlit, để kiểm thử được).

Dùng đúng các hàm cắt lát của src/sliced_infer.py: lưới g×g chồng 20 % + 1 lượt toàn ảnh, bỏ hộp chạm mép
trong 2 px, gộp NMS theo lớp (IoU 0,6), giữ tối đa 500 hộp — như giao thức chấm của nhóm.
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from sliced_infer import keep_mask_internal_edge, slice_windows  # noqa: E402

CLASSES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
MAX_PIXELS = 12_000_000   # trần tuyệt đối cho CPU
PROC_MAX_SIDE = 2000      # chế độ tự động: đưa ảnh rất lớn về độ phân giải cỡ VisDrone (ảnh VisDrone dài nhất 2000 px)


def load_model(ckpt, device='cpu'):
    import mmdet
    from mmdet.apis import init_detector
    from mmengine.config import Config
    base = Path(mmdet.__file__).parent / '.mim' / 'configs' / 'gfl' / 'gfl_r50_fpn_1x_coco.py'
    cfg = Config.fromfile(str(base))
    cfg.model.bbox_head.num_classes = 10
    cfg.model.backbone.init_cfg = None
    cfg.model.test_cfg.max_per_img = 1000  # giữ nhiều hộp thô mỗi lượt; trần cuối áp sau khi gộp (như sliced_infer.py)
    model = init_detector(cfg, ckpt, device=device)
    model.dataset_meta = {'classes': tuple(CLASSES)}
    return model


def open_image(data):
    """Đọc ảnh bất kỳ (jpg/png/webp/bmp; EXIF xoay; alpha; ảnh xám) -> PIL RGB, kèm ghi chú nếu phải thu nhỏ."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA')
        im = Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im)
    im = im.convert('RGB')
    note = ''
    if im.width * im.height > MAX_PIXELS:
        s = (MAX_PIXELS / (im.width * im.height)) ** 0.5
        old = im.size
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        note = f'Ảnh gốc {old[0]}×{old[1]} quá lớn cho CPU, đã thu về {im.width}×{im.height}.'
    return im, note


def plan(pil, mode='auto'):
    """Trả về (ảnh dùng để suy luận, lưới, ghi chú). mode: 'auto' hoặc số lưới 1–4 (giữ nguyên độ phân giải)."""
    if mode != 'auto':
        return pil, int(mode), ''
    side = max(pil.size)
    # Đo trên 11 ảnh VAL (demo/README.md): ảnh thu về 640 px vẫn lợi từ 2×2 (F1 0,487 so với 0,423 toàn ảnh);
    # ảnh phóng lên 4K: về 2000 px + 2×2 tốt hơn 4×4 ở độ phân giải gốc (F1 0,581 so với 0,512) và nhanh gấp ~3.
    if side > PROC_MAX_SIDE:
        s = PROC_MAX_SIDE / side
        im = pil.resize((round(pil.width * s), round(pil.height * s)), Image.LANCZOS)
        return im, 2, (f'Ảnh {pil.width}×{pil.height} được đưa về {im.width}×{im.height} (cỡ ảnh VisDrone) rồi cắt lát 2×2; '
                       'chọn lưới 3×3/4×4 ở thanh bên để giữ độ phân giải gốc (chậm hơn).')
    return pil, 2, ''


def n_passes(grid):
    return 1 + grid * grid if grid >= 2 else 1


def detect(model, img_bgr, grid, nms_iou=0.6, keep=500, on_pass=None):
    """grid=1: 1 lượt toàn ảnh. grid>=2: toàn ảnh + grid×grid lát chồng 20 %, bỏ hộp chạm mép trong 2 px, gộp NMS.

    on_pass(i): gọi sau mỗi lượt mạng (i = số lượt đã xong), dùng cho thanh tiến trình.
    """
    import torch
    from mmcv.ops import batched_nms
    from mmdet.apis import inference_detector
    h, w = img_bgr.shape[:2]
    crops, wins = [img_bgr], [None]
    if grid >= 2:
        for win in slice_windows(w, h, grid, 0.2):
            crops.append(np.ascontiguousarray(img_bgr[win[1]:win[3], win[0]:win[2]]))
            wins.append(win)
    t0 = time.perf_counter()
    outs = []
    with torch.no_grad():
        for i, c in enumerate(crops, 1):
            outs.append(inference_detector(model, c))
            if on_pass:
                on_pass(i)
    B, S, L, per_tile = [], [], [], []
    for out, win in zip(outs, wins):
        p = out.pred_instances
        boxes, scores, labels = p.bboxes, p.scores, p.labels
        if win is not None and len(boxes):
            m = keep_mask_internal_edge(boxes, win, w, h, margin=2.0)
            per_tile.append((win, boxes[m].numpy().copy(), scores[m].numpy(), labels[m].numpy()))
            boxes, scores, labels = boxes[m].clone(), scores[m], labels[m]
            boxes[:, [0, 2]] += win[0]
            boxes[:, [1, 3]] += win[1]
        B.append(boxes); S.append(scores); L.append(labels)
    boxes, scores, labels = torch.cat(B), torch.cat(S), torch.cat(L)
    if grid >= 2 and len(boxes):
        _, k = batched_nms(boxes, scores, labels, dict(type='nms', iou_threshold=nms_iou))
        boxes, scores, labels = boxes[k], scores[k], labels[k]
    order = scores.argsort(descending=True)[:keep]
    return dict(boxes=boxes[order].numpy(), scores=scores[order].numpy(), labels=labels[order].numpy(),
                seconds=time.perf_counter() - t0, passes=len(crops), tiles=per_tile)


def to_bgr(pil):
    return np.array(pil)[:, :, ::-1].copy()  # RGB -> BGR như mmcv.imread


def _iou(a, b):
    ix = np.maximum(0, np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]))
    iy = np.maximum(0, np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def match_detailed(pred, gt_boxes, gt_labels, crowd, thr, scale=1.0, cap=0):
    """So khớp tham lam theo lớp, IoU >= 0,5, trả thêm trạng thái từng hộp (tp/fp/ign),
    nhãn GT khớp được (để vẽ FN) và thống kê theo 4 nhóm kích thước (<8, 8-16, 16-32, >=32 px).
    """
    scores_all = pred['scores']
    order_all = np.argsort(-scores_all)
    if cap and cap > 0:
        order_all = order_all[:int(cap)]
    sel = order_all[scores_all[order_all] >= thr]
    pb = pred['boxes'][sel] * scale
    pl = pred['labels'][sel]
    ps = scores_all[sel]

    g = np.array([[x, y, x + w, y + h] for x, y, w, h in gt_boxes], dtype=np.float32).reshape(-1, 4) * scale
    cr = [[v * scale for v in c] for c in crowd]
    gl = np.array(gt_labels, dtype=int)
    used = np.zeros(len(g), bool)
    det_status = []
    tp = fp = ign = 0
    for i in range(len(sel)):
        cand = np.where((gl == pl[i]) & ~used)[0]
        if len(cand):
            ious = _iou(pb[i], g[cand])
            j = int(np.argmax(ious))
            if ious[j] >= 0.5:
                used[cand[j]] = True
                det_status.append('tp')
                tp += 1
                continue
        b = pb[i]
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
        if cr and max(max(0, min(b[2], x + w) - max(b[0], x)) * max(0, min(b[3], y + h) - max(b[1], y)) / area
                      for x, y, w, h in cr) > 0.5:
            det_status.append('ign')
            ign += 1
            continue
        det_status.append('fp')
        fp += 1

    sizes = np.array([(max(w, 0) * max(h, 0)) ** 0.5 for _, _, w, h in gt_boxes], dtype=np.float32)
    bins = {}
    for lbl, lo, hi in [('< 8 px', 0, 8), ('8–16 px', 8, 16), ('16–32 px', 16, 32), ('≥ 32 px', 32, 1e9)]:
        mask = (sizes >= lo) & (sizes < hi)
        n_gt = int(mask.sum())
        n_tp = int(used[mask].sum()) if n_gt else 0
        bins[lbl] = {'n_gt': n_gt, 'tp': n_tp, 'fn': n_gt - n_tp, 'recall': (n_tp / n_gt) if n_gt else float('nan')}

    small = sizes < 32
    fn_mask = ~used
    fn_boxes = g[fn_mask] if len(g) else np.zeros((0, 4), dtype=np.float32)
    return dict(
        n=int(len(sel)), tp=tp, fp=fp, ign=ign, fn=int(fn_mask.sum()),
        precision=float(tp / (tp + fp)) if (tp + fp) else float('nan'),
        recall=float(used.mean()) if len(used) else float('nan'),
        recall_small=float(used[small].mean()) if small.any() else float('nan'),
        n_small=int(small.sum()),
        boxes=pb, labels=pl, scores=ps, det_status=det_status,
        fn_boxes=fn_boxes, bins=bins,
    )


def find_densest_small_roi(gt_boxes, img_w, img_h, crop_w=420, crop_h=300):
    """Tìm cửa sổ (x1, y1, x2, y2) chứa nhiều vật siêu nhỏ (<16 px ưu tiên, fallback <32 px) nhất."""
    cw, ch = min(int(crop_w), img_w), min(int(crop_h), img_h)
    pts = []
    for x, y, w, h in gt_boxes:
        s = (max(w, 0) * max(h, 0)) ** 0.5
        if s < 16:
            pts.append((x + w / 2, y + h / 2, 2.0))
        elif s < 32:
            pts.append((x + w / 2, y + h / 2, 1.0))
    if not pts:
        for x, y, w, h in gt_boxes:
            pts.append((x + w / 2, y + h / 2, 1.0))
    if not pts:
        x1 = max(0, (img_w - cw) // 2)
        y1 = max(0, (img_h - ch) // 2)
        return (x1, y1, x1 + cw, y1 + ch)
    best = (-1.0, (0, 0, cw, ch))
    step_x = max(24, cw // 8)
    step_y = max(24, ch // 8)
    for y1 in range(0, max(1, img_h - ch + 1), step_y):
        y2 = y1 + ch
        for x1 in range(0, max(1, img_w - cw + 1), step_x):
            x2 = x1 + cw
            sc = sum(wt for cx, cy, wt in pts if x1 <= cx <= x2 and y1 <= cy <= y2)
            if sc > best[0]:
                best = (sc, (x1, y1, x2, y2))
    return best[1]


def match(pred, gt_boxes, gt_labels, crowd, thr, scale=1.0):
    """So khớp tham lam theo lớp, IoU >= 0,5 (nhãn xywh, nhân `scale` nếu ảnh đã đổi cỡ).

    Hộp dự đoán nằm > 50 % trong vùng ignore/others không tính là báo nhầm.
    """
    keep = pred['scores'] >= thr
    pb, pl, ps = pred['boxes'][keep], pred['labels'][keep], pred['scores'][keep]
    g = np.array([[x, y, x + w, y + h] for x, y, w, h in gt_boxes], dtype=np.float32).reshape(-1, 4) * scale
    cr = [[v * scale for v in c] for c in crowd]
    gl = np.array(gt_labels, dtype=int)
    used = np.zeros(len(g), bool)
    tp = fp = 0
    for i in np.argsort(-ps):
        cand = np.where((gl == pl[i]) & ~used)[0]
        if len(cand):
            ious = _iou(pb[i], g[cand])
            j = int(np.argmax(ious))
            if ious[j] >= 0.5:
                used[cand[j]] = True
                tp += 1
                continue
        b = pb[i]
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
        if cr and max(max(0, min(b[2], x + w) - max(b[0], x)) * max(0, min(b[3], y + h) - max(b[1], y)) / area
                      for x, y, w, h in cr) > 0.5:
            continue
        fp += 1
    small = np.array([(w * h) ** 0.5 < 32 for _, _, w, h in gt_boxes], bool)
    return dict(n=int(keep.sum()), tp=tp, fp=fp, fn=int((~used).sum()),
                recall=float(used.mean()) if len(used) else float('nan'),
                recall_small=float(used[small].mean()) if small.any() else float('nan'), n_small=int(small.sum()))
