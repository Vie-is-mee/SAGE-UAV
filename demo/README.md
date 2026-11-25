# Demo SAGE-UAV (TV1)

Chạy trên CPU laptop từ các file đã tính sẵn (không cần GPU, không cần MMDetection).

```bash
pip install gradio matplotlib pillow numpy
python demo/app.py --artefacts demo/artefacts.json   # mở http://127.0.0.1:7860
```

`demo/artefacts.json` (không đưa lên Git vì chứa đường dẫn máy cá nhân) có dạng:

```json
{
  "val_ann": ".../instances_val.json",
  "img_dir": ".../visdrone_demo/val",              // vài ảnh VAL (VisDrone không phân phối lại)
  "regions_summary": ".../k03/regions/summary.json",
  "eada_errors": ".../k04/runs/R0_fit/eada_errors.json",
  "synthetic_sets": {"A1_1": ".../syn/A1_1", "A1_3": ".../syn/A1_3", "R1": ".../syn/R1"},
  "predictions": {"C0": ".../demo_preds/C0_full.json", "A1-1": "...", "A1-1 + cắt lát": "..."},
  "metrics_headers": ["Mô hình", "mAP", "AP50", "APs", "APm", "APl"],
  "metrics_table": [["C0", 21.4, 35.8, 12.5, null, null]],
  "export_dir": "."
}
```

Dự đoán lấy từ job suy luận K21/K22 (`infer/<model>/val/{full,sliced}.bbox.json`), lọc theo các ảnh demo bằng
`scripts/subset_predictions.py`. Bảng AP chỉ chứa số đã đo (nhãn AP-VAL trong `LICH_SU_THUC_NGHIEM.md`).
