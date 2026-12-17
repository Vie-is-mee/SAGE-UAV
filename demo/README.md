# Demo SAGE-UAV V3

## Bản nâng cấp V3 (17/12/2026)

Chạy nhanh từ thư mục gốc repo:

```powershell
powershell -ExecutionPolicy Bypass -File demo\run_streamlit_demo.ps1
```

Ứng dụng có 4 tab tách bạch minh bạch:
1. **So sánh V3 (dự đoán GPU thật):** chế độ ngoại tuyến, đọc trực tiếp `demo/demo_preds/*.json` (`top-500/ảnh` trên 11 ảnh VisDrone VAL mẫu). Hỗ trợ so sánh song song `C0`, `DENS_SF V1`, `HR-DENS 4.854v`, `E206`, `E211`, **`E212` (hard/soft)** và các nhánh âm (`E215`, `E198`, `E196`); tô màu `TP/FP/FN` / kích thước / lớp; toggle trần `@100`; phóng to tự động vùng dày vật `<16 px` nhất; bảng 4 size bins & 10 lớp.
2. **Chạy trực tiếp (CPU):** suy luận thật trên ảnh bất kỳ với các checkpoint FPN gốc (`C0`, `E211 HR-DENS 9.708v`, `SAGE_FINAL_SF V1`). *Không giả lập chạy sống `E212 (FPN_CARAFE_AMP)` vì `mmcv 2.1.0` CPU không có kernel CUDA cho `CARAFE`.*
3. **Kết quả V3, Pareto & Bootstrap:** đọc trực tiếp từ `docs/v3/{stage3_analysis,stage2_analysis,model_cost_table,tv2_ignore_audit,p2_hr_cpu_gate}.json`.
4. **Dữ liệu nền V1:** xem ảnh ghép `A1_1` và hiệu chỉnh nhãn `B1-v2` trên `R1`.

Cập nhật thêm dự đoán mới (ví dụ sau khi xong `E217–E218` seed `2027`): `python demo/subset_v3_preds.py`.

## Ghi chú cài đặt (từ bản V1)

## Demo chính: Streamlit, suy luận trực tiếp trên ảnh tải lên

Tải ảnh drone (hoặc chọn ảnh VAL mẫu) → chạy mô hình cuối `SAGE_FINAL_SF` với cắt lát 2×2 + lọc mép + NMS,
so sánh với baseline C0 (1 lượt toàn ảnh); đếm đúng/báo nhầm/bỏ sót khi có nhãn thật. Tab thứ hai hiển thị
dữ liệu huấn luyện mà hệ thống tạo ra (mosaic, hiệu chỉnh nhãn B1-v2, lịch phối trộn). Chạy được trên CPU.

```bash
# môi trường (Python 3.11, CPU)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu
pip install "numpy<2" "opencv-python-headless<4.11" mmengine==0.10.4
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
pip install mmdet==3.3.0 streamlit pycocotools
streamlit run demo/streamlit_app.py -- --artefacts demo/artefacts.json   # mở http://localhost:8501
```

Thêm vào `demo/artefacts.json`: `ckpt_final` (`iter_4854.pth` từ output kernel `cs331-sage-k40-int-final`),
`ckpt_baseline` (`iter_9708.pth` từ `cs331-sage-k05-c0`), `b1v2_edits` (`b1v2_adjust_full.json`).
Checkpoint không đưa lên Git.

Chạy lệnh từ thư mục gốc repo để Streamlit đọc `.streamlit/config.toml` (giao diện tối, tông tím). Thanh tiến trình
cập nhật sau mỗi lượt mạng (C0: 1 lượt; SAGE-UAV: 5 lượt khi cắt 2×2) và kết quả chỉ hiện khi đã chạy xong 100 %.

Chính sách mặc định (đo trên 11 ảnh VAL, khớp tham lam theo lớp, IoU 0,5):
- Ngưỡng hiển thị 0,40 cho F1 cao nhất của SAGE-UAV: P 0,671 / R 0,482 / F1 0,561. C0 ở cùng ngưỡng: P 0,679 / R 0,319.
- Ảnh nhỏ (thu về 640 px) vẫn nên cắt 2×2: F1 0,487, so với 0,423 khi chạy toàn ảnh.
- Ảnh lớn hơn 2.000 px được đưa về 2.000 px rồi cắt 2×2. Trên 2 ảnh phóng 4K, cách này cho F1 0,581 so với 0,512 của lưới
  4×4 ở độ phân giải gốc, và nhanh gấp khoảng 3 lần.

## Demo phụ: Gradio, từ dự đoán đã lưu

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
