# TIẾN ĐỘ SAGE-UAV — THÀNH VIÊN 1

Ngày báo cáo: 18/11/2026. Mốc: PHIÊN CPU ĐẦU TIÊN.

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| Kế thừa mã vùng ảnh V1 | VERIFIED_CPU | `src/region_sampler.py`, test cũ |
| ① vùng ảnh: 4 phương pháp | TESTED_CPU | `src/region_v2.py`, `results/member1_cpu_synthetic_regions/` |
| ③ phát hiện lỗi + 3 chính sách chọn | TESTED_CPU | `src/hard_mining.py`, `results/member1_cpu_split_monitor_hardmine/` |
| Tách TRAIN-FIT/TRAIN-MONITOR | TESTED_CPU | `scripts/split_train_fit_monitor.py`, `data/synthetic_unit_case/split/` |
| Kiểm thử tự động | VERIFIED_CPU | `python -m pytest -q tests` → 8 passed |
| VisDrone train/val thật | NOT_AVAILABLE_IN_CURRENT_RUNTIME | Chưa có tệp VisDrone trong gói hiện tại |
| GFL đã huấn luyện, checkpoint | NOT_RUN | Môi trường hiện tại không có CUDA; chưa có log GPU |
| UAVGen FLUX/ControlNet | NOT_RUN | Không triển khai sinh ảnh nặng trong vòng đầu |
| mAP / APs | NOT_MEASURED | Không được suy từ tỷ lệ bao phủ hình học |

## Thí nghiệm CPU đã thực hiện — CHỈ GIẢ LẬP

Bộ kiểm thử tự tạo: **40 bố cục giả lập, 1.400 khung bao, 899 dự đoán giả lập**; 3 vùng 256×256 cho mỗi ảnh, seed 2026. Chỉ số `tiny` dùng max cạnh ≤12 pixel.

| Chính sách | Bao phủ tất cả | Bao phủ tiny | Bao phủ lớp | Tỷ lệ có ngữ cảnh |
|---|---:|---:|---:|---:|
| Random | 46.214% | 52.746% | 88.0% | 91.927% |
| Density | **78.929%** | 78.394% | **100.0%** | 85.544% |
| Scale-only | 75.500% | **86.591%** | 98.5% | 87.569% |
| Scale+context | 75.929% | 86.388% | 98.5% | **89.799%** |

**Diễn giải đúng:** Theo bộ giả lập này, ưu tiên vật thể nhỏ tăng bao phủ tiny nhưng giảm bao phủ tổng thể; thêm ngữ cảnh cải thiện chỉ số ngữ cảnh so với scale-only nhưng không tăng bao phủ tiny. Không khẳng định hiệu quả trên VisDrone hoặc cải thiện mAP.

Mô-đun ③: từ tập 40 ảnh giả lập tách 32 train-fit và 8 train-monitor; với ngân sách 5 ảnh monitor, `hard_only` và `balanced` đều có tổng điểm lỗi 222,6, `random` là 202,875. **Điểm lỗi do chính thuật toán tối ưu; đây không phải thước đo độc lập của chất lượng phát hiện.**

## Việc ưu tiên kế tiếp
1. Chạy cải tiến ① trên nhãn **VisDrone TRAIN thật**, xác minh các thống kê không tăng sai do dữ liệu giả lập.
2. Bàn giao TV2 đường dẫn COCO và thống nhất checkpoint GFL trên TRAIN-FIT.
3. Khi có dự đoán thật trên TRAIN-MONITOR, chạy ③; sau đó cần thí nghiệm GFL downstream để đánh giá APs/mAP.
