"""Subset exact GPU-evaluated V3 prediction JSONs to the demo VAL image set (top-500/image).

Usage:
    python demo/subset_v3_preds.py
"""
import collections
import json
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
PRED_DIR = DEMO_DIR / 'demo_preds'
ART_PATH = DEMO_DIR / 'artefacts.json'
BASE = Path('I:/cs331_kaggle_out')

SOURCES = {
    'HR_DENS_4854_soft.json': (
        'HR-DENS 4.854v (FPN, 5p soft)',
        BASE / 'v3_stage0b_hr_inner/large/val/sliced_soft.bbox.json',
    ),
    'E206_CARAFE_4854_soft.json': (
        'E206 B1 CARAFE 4.854v (5p soft)',
        BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/infer/large_soft/val/sliced.bbox.json',
    ),
    'E211_HR_9708_soft.json': (
        'E211 HR-DENS 9.708v (FPN, 5p soft)',
        BASE / 'trichh/cs331-v3-tv1-hr-dens-9708-2026/v1/infer/large_soft/val/sliced.bbox.json',
    ),
    'E212_CARAFE_9708_hard.json': (
        'E212 CARAFE 9.708v (5p hard NMS)',
        BASE / 'trichh/cs331-v3-tv1-carafe-hr-9708-2026/v1/infer/large/val/sliced.bbox.json',
    ),
    'E212_CARAFE_9708_soft.json': (
        'E212 CARAFE 9.708v (5p soft) ★',
        BASE / 'trichh/cs331-v3-tv1-carafe-hr-9708-2026/v1/infer/large_soft/val/sliced.bbox.json',
    ),
    'E215_CARAFE_P2_4854_soft.json': (
        'E215 CARAFE+P2 4.854v (âm, 5p soft)',
        BASE / 'modal/e215_carafe_p2_hr_4854_s2026/infer/large_soft/val/sliced.bbox.json',
    ),
    'E198_RFLA_4854_soft.json': (
        'E198 RFLA-HR 4.854v (âm, 5p soft)',
        BASE / 'namle90/cs331-v3-tv1-rfla-hr-2026/v2/infer/large_soft/val/sliced.bbox.json',
    ),
    'E196_SNIP_MS_4854_soft.json': (
        'E196 SNIP-MS 4.854v (âm, 5p soft)',
        BASE / 'khiemvn/cs331-v3-tv1-snipms-hr-2026/v1/infer/large_soft/val/sliced.bbox.json',
    ),
}


def main():
    art = json.loads(ART_PATH.read_text(encoding='utf-8'))
    coco = json.loads(Path(art['val_ann']).read_text(encoding='utf-8'))
    img_files = {p.name for p in Path(art['img_dir']).glob('*.jpg')}
    keep_ids = {im['id'] for im in coco['images'] if im['file_name'] in img_files}
    assert keep_ids, 'No matching VAL images found in demo img_dir'
    print(f'Demo image count: {len(keep_ids)}')

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    preds_v3 = {
        'C0 baseline (1p 1333×800)': str((PRED_DIR / 'C0_full.json').as_posix()),
        'DENS_SF V1 (5p 1333×800)': str((PRED_DIR / 'DENS_SF_sliced.json').as_posix()),
    }

    for fname, (label, src) in SOURCES.items():
        if not src.is_file():
            print(f'  [SKIP] missing {src}')
            continue
        dets = json.loads(src.read_bytes())
        by_img = collections.defaultdict(list)
        for d in dets:
            if d['image_id'] in keep_ids:
                by_img[d['image_id']].append(d)
        assert set(by_img.keys()) == keep_ids, f'{fname}: image_id mismatch ({len(by_img)} vs {len(keep_ids)})'
        out = []
        for iid in sorted(keep_ids):
            rows = sorted(by_img[iid], key=lambda x: -float(x['score']))[:500]
            for r in rows:
                out.append({
                    'image_id': int(r['image_id']),
                    'category_id': int(r['category_id']),
                    'bbox': [round(float(v), 2) for v in r['bbox']],
                    'score': round(float(r['score']), 5),
                })
        dst = PRED_DIR / fname
        dst.write_text(json.dumps(out, separators=(',', ':')), encoding='utf-8')
        preds_v3[label] = str(dst.as_posix())
        print(f'  [OK] {fname:32s} | n={len(out):5,d} | {dst.stat().st_size:,} B | label={label}')

    art['predictions_v3'] = preds_v3
    e211_ck = BASE / 'trichh/cs331-v3-tv1-hr-dens-9708-2026/v1/runs/DENS/work/iter_9708.pth'
    if e211_ck.is_file():
        art['ckpt_v3_e211'] = str(e211_ck.as_posix())
    ART_PATH.write_text(json.dumps(art, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Updated {ART_PATH} with {len(preds_v3)} predictions_v3 entries.')


if __name__ == '__main__':
    main()
