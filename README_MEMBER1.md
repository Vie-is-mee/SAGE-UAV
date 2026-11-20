# SAGE-UAV / Thành viên 1 — bàn giao bước 1 (18/11/2026)

**Đây là mã nghiên cứu của nhóm, không phải mã chính thức UAVGen.** Nguồn yêu cầu: `De_cuong_SAGE_UAV_2_thanh_vien_4_cai_tien_21_ngay.docx`. Trách nhiệm: cải tiến **① lựa chọn vùng ảnh** và **③ chọn dữ liệu theo lỗi phát hiện**. Các phần ② hiệu chỉnh nhãn, ④ lịch phối trộn thuộc thành viên 2.

## Đã chạy trong phiên hiện tại

- 8 bài kiểm thử Python đạt: `python -m pytest -q tests`.
- Tạo 40 ảnh/bố cục GIẢ LẬP, gồm 1.400 khung bao và 899 dự đoán GIẢ LẬP. Không phải ảnh/dự đoán VisDrone, chưa có mô hình học sâu.
- So sánh 4 chính sách chọn đúng 3 vùng 256×256 trong mỗi ảnh; kết quả trong `results/member1_cpu_synthetic_regions/`.
- Tạo tập TRAIN-FIT 32 ảnh, TRAIN-MONITOR 8 ảnh giả lập và chọn 5 trường hợp lỗi trên monitor; kết quả trong `results/member1_cpu_split_monitor_hardmine/`.
- Không GPU, không có dữ liệu VisDrone thật trong phiên chạy này, chưa có mAP/APs.

## Hướng ① — chạy ngay bằng CPU trên nhãn VisDrone THẬT

Cài phụ thuộc và chạy kiểm thử tại **thư mục này**:

```bash
python -m pip install -r requirements_cpu.txt
python -m pytest -q tests
```

Tải và giải nén đúng `VisDrone2019-DET-train` từ https://github.com/VisDrone/VisDrone-Dataset, lưu có cấu trúc `images/`, `annotations/`, rồi đổi nhãn:

```bash
python src/visdrone.py --input /DUONG_DAN/VisDrone2019-DET-train --output-root data/VisDroneCOCO --split train
python scripts/compare_regions_v2.py --coco data/VisDroneCOCO/annotations/instances_train.json --max-images 100 --budget 4 --size 256 --out results/visdrone_train_regions100
```

Khi 100 ảnh chạy được, mở rộng bằng `--max-images 6471` (nếu CPU đủ), đo thời gian và ghi tài nguyên. Đầu ra: `summary.json`, `per_image.csv`, `selected_regions.json`. Chỉ số là **độ bao phủ hình học**, không phải AP. Nếu dùng Windows, đường dẫn kiểu `C:\...` có thể thay cho `/DUONG_DAN/...`.

Chính sách: `random`, `density`, `scale_only` và `scale_context` (① đầy đủ). `tiny` là cạnh lớn nhất ≤12 điểm ảnh, **định nghĩa riêng**; không đồng nhất với APs của COCO.

## Hướng ③ — phải có checkpoint TRAIN-FIT để cho ra kết quả thật

Tách riêng từ COCO TRAIN, **không dùng official VAL/TEST** để đào lỗi và chọn ảnh sinh:

```bash
python scripts/split_train_fit_monitor.py --coco-train data/VisDroneCOCO/annotations/instances_train.json --out data/train_split --monitor-fraction .15 --seed 2026
```

Với dữ liệu ảnh liên tiếp từ cùng video, truyền thêm `--group-regex '(...)'` có nhóm bắt đúng ID chuỗi video để các khung hình liên quan không bị rơi hai tập. Nếu không biết mẫu tên video, phải kiểm tra thủ công; script mặc định chia ngẫu nhiên theo ảnh **không bảo đảm cách ly theo video**.

Sau đó, Thành viên 2/agent GPU huấn luyện **GFL chỉ trên TRAIN-FIT** (không trên toàn TRAIN), xuất dự đoán dạng COCO sang `predictions_train_monitor.json` cho đúng tập TRAIN-MONITOR; ghi ID checkpoint.

```bash
python scripts/mine_train_monitor.py \
  --coco data/train_split/instances_train_monitor.json \
  --predictions predictions_train_monitor.json \
  --monitor-ids data/train_split/monitor_ids.txt \
  --source-split train-monitor --checkpoint-id R0_FIT_v1 \
  --budget 100 --out results/visdrone_train_hardmine
```

Đầu ra: `selection.json` (3 chính sách), `hard_requests.json` để chuyển cho TV2. Chỉ chạy câu lệnh này khi có dự đoán **thật** từ checkpoint chưa học ảnh monitor. Trong file, `selected_score_sum` là chỉ số mục tiêu của thuật toán; nó không chứng minh tăng mAP.

## Nếu cần kiểm tra nhanh không có VisDrone/GPU

```bash
python -m scripts.build_synthetic_cpu_case
python scripts/compare_regions_v2.py --coco data/synthetic_unit_case/coco_train_synthetic.json --max-images 40 --budget 3 --size 256 --out results/member1_cpu_synthetic_regions
python scripts/split_train_fit_monitor.py --coco-train data/synthetic_unit_case/coco_train_synthetic.json --out data/synthetic_unit_case/split --monitor-fraction .20
python scripts/mine_train_monitor.py --coco data/synthetic_unit_case/split/instances_train_monitor.json --predictions data/synthetic_unit_case/predictions_synthetic.json --monitor-ids data/synthetic_unit_case/split/monitor_ids.txt --source-split train-monitor --synthetic-predictions --budget 5 --out results/member1_cpu_split_monitor_hardmine
```

Chỉ dùng các số liệu giả lập để xác thực lập trình. Không trích vào phần so sánh mAP của đồ án.

## Cần GPU ở bước nào?

- TV1 ① và công cụ ③: **CPU chạy được**.
- Để ③ có đầu vào lỗi thực: cần checkpoint GFL từ R0, dự đoán trên TRAIN-MONITOR.
- Để chứng minh hai cải tiến tốt hơn về phát hiện: cần huấn luyện GFL bằng bộ ảnh bổ sung và đánh giá trên official VisDrone VAL với cùng seed/budget/step. Có thể nhờ TV2 chạy detector hoặc dùng Kaggle/Colab.
- Không yêu cầu huấn luyện FLUX ngay; nếu chưa có bộ sinh ảnh tin cậy, dùng Copy-Paste có kiểm tra nhãn để làm đối chứng **và gọi rõ là phương án thay thế, không phải tái hiện UAVGen**.

## Cấu trúc và giới hạn

- `src/region_sampler.py`: thuật toán chọn vùng phiên bản đầu tiên (gói đã có).
- `src/region_v2.py`: cải tiến ① tách phương pháp và chỉ số.
- `src/hard_mining.py`: cải tiến ③, phân tích lỗi đơn giản bằng phép ghép IoU một–một.
- `scripts/compare_regions_v2.py`: chạy A1 trên COCO TRAIN.
- `scripts/split_train_fit_monitor.py`: tạo hai tập không trùng ID, cần kiểm tra nhóm video.
- `scripts/mine_train_monitor.py`: chạy A2 trên dự đoán, chỉ chấp nhận `--source-split train-monitor` và cần `--checkpoint-id` khi chạy thật.
- `docs/ownership/TV1_TV2_INTERFACE.md`: giao thức bàn giao TV2.
- `STATUS_TV1.md`: báo cáo trung thực phần đã kiểm chứng và phần chưa có.

Thí nghiệm tuần tiếp theo phải ghi cấu hình, seed, ngân sách ảnh và số lượt cập nhật GFL để so sánh công bằng. Không kết luận vượt UAVGen khi chưa tái hiện điều kiện công bố tương ứng.
