# SAGE-UAV — Luồng chạy chuẩn (09/12/2026)

**Một điểm vào:** `python -m scripts.sage_pipeline --plan PATH.json`. Thêm `--execute` mới thực sự chạy. Mọi bước đều gọi lại mã hiện có, không thay thuật toán đã nghiệm thu. Không dùng tên checkpoint chung hoặc glob mơ hồ ở bước đánh giá. Các JSON kế hoạch là cấu hình mới, không tự nhận tái lập toàn bộ thí nghiệm cũ.

## Sơ đồ chung

VisDrone → prep (COCO, FIT/MONITOR) → chọn vùng và mosaic → Teacher/R0 → audit B1 → lịch phối trộn → GFL → fine-tune lát nếu chọn → suy luận toàn ảnh/cắt lát → COCOeval → demo/báo cáo.

Hai đường nghiên cứu: TV1 dùng A1-1 / DENS_SF / cooloff 12%; TV2 dùng R1 / E3 / SN-SCS 30% / COMB-B. Không tráo manifest giữa các pool. Mô hình hệ thống điểm cao nhất là SAGE_FINAL_SF E030, không phải FINAL đủ bốn cải tiến.

## Chạy và kiểm soát

1. Cài `python -m pip install -e '.[test]'`. GPU dùng môi trường runner Kaggle đã khóa. Các file VisDrone, checkpoint, manifest thật phải đính kèm riêng.
2. Copy `configs/pipeline.example.json` rồi sửa đường dẫn tuyệt đối, SHA256 của checkpoint/COCO nếu có. Không dùng tệp ví dụ như kết quả đã đo. Kế hoạch mẫu chỉ có prepare; các profile khác thêm theo nhu cầu.
3. Kiểm tra lệnh: `python -m scripts.sage_pipeline --plan plan.json`. Thực thi: thêm `--execute`. Runner ghi run_log.json, dừng khi lỗi, từ chối đường dẫn mơ hồ. Không tự chọn checkpoint.
4. Dùng `evaluate` với args `["--models","SAGE_FINAL_SF=/absolute/iter_4854.pth"]` và ann_dir có train_fit/val. Đầu ra infer/<name>/val; bước collect dùng `--ann ... --run SAGE_FINAL_SF=... --out ...` để lấy COCOeval mặc định. Các metrics @100/@500 của runner không phải số E030.
5. `demo` nhận `--artefacts /absolute/artefacts.json` (dự đoán đã lưu, không suy luận live). `test` chạy pytest.

| Profile | Đầu vào / đầu ra |
|---|---|
| prepare | Raw VisDrone → COCO và R1/A1_1/A1_3 |
| teacher | COCO FIT → R0_fit checkpoint |
| predict-monitor | R0 checkpoint → TRAIN-MONITOR errors (EADA) |
| predict-flip | config + Teacher checkpoint + synthetic COCO/images → original/raw-flip predictions (GPU venv) |
| refine | original COCO + label_decisions.csv + images → box-only B1-v2 COCO; keep REVIEW, verify ID/class/geometry |
| mix | full quality manifest → Fixed, quality, tent or cooloff schedule |
| tiles | train COCO → fine-tuning tiles |
| tv2prep | archived exact adjustment/schedule assets → runner-compatible inputs |
| audit | FIT + synthetic COCO + tile manifest + dự đoán gốc/lật (scripts/tv2_predict_flip.py) → audit, quality, decisions |
| fixed-pool | Audit manifest gồm cả synthetic và rejected → Fixed schedule 30% (12×809, batch 8, seed 2026) |
| schedule | FIT + R1 gốc + provenance + quality đầy đủ + Fixed schedule đã khóa → SN-SCS |
| train | --run-name, --synthetic, --tv2-schedule (nếu dùng), --load-from (nếu fine-tune); mặc định FIT, 9708 bước, 2 T4×4 |
| evaluate | checkpoint tuyệt đối + VAL → full/sliced theo E030 |
| collect | bbox JSON + shard metadata + GT → COCO metrics/cost |
| demo | artefacts JSON + ảnh/nhãn/dự đoán đã lưu |
| test | kiểm thử CPU |

B1-v2 E3 phải dùng bảng sửa đã nghiệm thu qua runner tv2prep hoặc profile refine dựng box-only từ các quyết định ADJUST; không dùng pseudo_coco của B1-v1 vốn loại toàn ảnh. Lịch E4 dùng nguyên Fixed ordered real stream. Để tái lập E030 hãy dùng checkpoint đã lưu thay vì train lại; xem reports/group/E030_UAVGEN_COST_COMPARE.md. Lịch 12% và 30% là hai cấu hình riêng. Các notebook snapshot và README lịch sử giữ nguyên để truy vết. Chưa xác minh toàn bộ luồng GPU mới; không phát sinh số liệu.

## Đọc mã khi bảo vệ

- `src/visdrone.py` + `scripts/split_train_fit_monitor.py`: COCO và chống rò rỉ.
- `src/region_scfrs.py` / `src/generator.py`: ứng viên vùng, độ phủ mới, crop/paste, dịch bbox.
- `src/eada.py`: TP/LOC/CLS/FN; làm trơn nhóm lỗi, chia ngân sách.
- `src/sage_uav/labels.py` / `tv2_coco.py`: ghép lớp, IoU/tâm, ảnh lật; B1-v2 giữ nhãn REVIEW.
- `mixing.py`, `mixing_v2.py`, `interop.py`, `tv2_sampler_core.py`, `tv2_mmengine.py`: lịch phối trộn, khóa số lượt, ánh xạ DDP.
- `kaggle/make_config.py`, `runner.py`: GFL/MMDetection, tối ưu, lưu log.
- `src/tiles.py`, `src/sliced_infer.py`, `scripts/e030_collect.py`: fine-tune lát, dịch tọa độ, NMS và chấm COCO.
 
Các profile chạy nối tiếp theo thứ tự kế hoạch. Để tạo Fixed mới cho SN-SCS, dùng profile fixed-pool (hợp nhất synthetic + rejected, không loại ảnh REVIEW); archive E4 đã có lịch Fixed khóa. Dùng schedule với toàn bộ quality manifest gốc. Không coi lịch tái tạo trên tập mosaic mới là lịch E4 lịch sử. Profile collect/predict-flip dùng venv từ env.

## Kế hoạch hoàn chỉnh từ dữ liệu thô

`configs/research_e4.example.json` nối prepare → teacher → predict-flip → audit → refine → fixed-pool → schedule → train → evaluate → collect. Đây là cấu hình nghiên cứu mới, chưa chạy GPU. E4_new dùng nhãn gốc R1; R1_B1v2 được tạo riêng để nghiên cứu E3/COMB-B, không tự thay nhãn của E4. E030 với checkpoint đã đo dùng `configs/e030_eval.example.json`; chạy bản mẫu chỉ sau khi thay đường dẫn và hash. Không chạy nghiên cứu mới chỉ để bảo vệ.
