> **Bản phân công mới cho THÀNH VIÊN 1 (① + ③): đọc `README_MEMBER1.md` và `STATUS_TV1.md` trước.**
> Tài liệu này thuộc gói khởi động V1 trước đó và vẫn được giữ để tham khảo; kết quả cũ là giả lập, không phải mAP.

# Gói bắt đầu thực nghiệm UAVGen / GFL–ResNet50

Đây là **mã nghiên cứu tự viết**, KHÔNG phải mã chính thức của UAVGen. Gói gồm thuật toán chọn vùng ảnh, kiểm thử tọa độ khung bao, bộ đổi nhãn VisDrone→COCO, cấu hình nền MMDetection GFL và sổ tay chạy trên GPU.

## Đã chạy và kiểm chứng

- `python -m pytest -q tests` → 3 bài kiểm thử đạt.
- `python scripts/demo_cpu.py --n-scenes 30 --budget 4 --seed 2026 --out results/cpu_pilot` → sinh 30 bố cục giả lập, so 3 cách chọn vùng.
- Kết quả nằm trong `results/cpu_pilot/summary.json` và `per_scene.csv`.
- **Chưa có GPU, chưa huấn luyện GFL, chưa sinh ảnh bằng FLUX/ControlNet, chưa có mAP trên VisDrone.**

## Chạy trên máy cá nhân (CPU)

```bash
python -m pip install -r requirements_cpu.txt
python -m pytest -q tests
python scripts/demo_cpu.py --n-scenes 30 --budget 4 --seed 2026 --out results/cpu_pilot
```

Mỗi cách chọn đúng 4 vùng ảnh 256×256. Chỉ số gồm tỷ lệ đối tượng được chứa nguyên vẹn, tỷ lệ đối tượng cực nhỏ được chứa và tỷ lệ nhóm đối tượng được bao phủ. Đây là **chỉ số hình học**, không phải độ chính xác mô hình phát hiện.

## Chuẩn bị dữ liệu VisDrone

Tải `VisDrone2019-DET-train` và `VisDrone2019-DET-val` từ trang chính thức https://github.com/VisDrone/VisDrone-Dataset. Giải nén thành các thư mục có `images/` và `annotations/`.

```bash
python src/visdrone.py --input /path/VisDrone2019-DET-train --output-root ./data/VisDroneCOCO --split train
python src/visdrone.py --input /path/VisDrone2019-DET-val --output-root ./data/VisDroneCOCO --split val
```

Mặc định liên kết thư mục ảnh (không chép lại 1,44GB). Nếu cần di chuyển tập đã đổi nhãn sang máy khác, thêm `--copy-images` để tạo bản sao đầy đủ.

**Cấu trúc sau đổi nhãn**:

```
data/VisDroneCOCO/
  images/train/ (liên kết đến ảnh thật)
  images/val/
  annotations/instances_train.json
  annotations/instances_val.json
```

**Tập nhỏ thử lỗi:**

```bash
python scripts/make_coco_subset.py --input-root ./data/VisDroneCOCO --output-root ./data/VisDroneSmoke --split train --max-images 64
python scripts/make_coco_subset.py --input-root ./data/VisDroneCOCO --output-root ./data/VisDroneSmoke --split val --max-images 16
```

## Chạy GFL trên máy có GPU

Hướng dẫn đầy đủ: `notebooks/VisDrone_GFL_Colab.ipynb` (mở bằng Google Colab). Việc cài MMDetection/MMCV có thể cần điều chỉnh theo phiên bản CUDA và PyTorch hiện có; các lệnh dưới đây là điểm xuất phát và **chưa được xác nhận chạy trên môi trường GPU của bạn**.

Bộ cài đặt đề xuất tham khảo từ tài liệu chính thức https://mmdetection.readthedocs.io/en/latest/get_started.html:

```bash
bash scripts/quickstart_gpu.sh
python scripts/make_gfl_config.py --mmdet ./mmdetection --dataset-root ./data/VisDroneCOCO --batch-size 2 --epochs 12
cd mmdetection
python tools/train.py configs/custom/gfl_r50_visdrone.py --work-dir work_dirs/uavgen_e0
```

Không nên bật huấn luyện 12 vòng trước khi cấu hình chạy thử thành công với 64 ảnh. Có thể phải giảm `batch_size`, `num_workers` và chỉnh lịch học theo tài nguyên. Cấu hình đang dùng tự động nhân tỷ lệ tốc độ học theo tổng kích thước lô so với 16 ảnh; không tự nhận là giống hệt bài UAVGen.

## Cách gửi lỗi để xử lý tiếp

Gửi 4 thông tin: (1) ảnh màn hình hoặc nội dung lỗi đầy đủ; (2) `torch.__version__` và `torch.cuda.is_available()`; (3) tên GPU và dung lượng bộ nhớ; (4) lệnh đã chạy. Không gửi mật khẩu hoặc mã truy cập.

## Các tệp quan trọng

- `PLAN_THUC_NGHIEM.md`: lộ trình, ma trận đối chứng, điều kiện nghiệm thu, mục tiêu công trình mới.
- `src/region_sampler.py`: ba chính sách chọn vùng ảnh (ngẫu nhiên, tham lam mật độ, có trọng số kích thước/độ hiếm).
- `src/visdrone.py`: chuyển nhãn VisDrone chuẩn sang COCO.
- `scripts/demo_cpu.py`: chạy thí nghiệm giả lập, xuất CSV, JSON và ảnh minh họa.
- `scripts/make_coco_subset.py`: tạo tập nhỏ để chạy thử GPU nhanh.
- `scripts/make_gfl_config.py`: tạo cấu hình GFL với 10 lớp VisDrone.
- `tests/test_core.py`: kiểm thử mã hình học và chuyển nhãn.
- `results/cpu_pilot/`: kết quả đo đã chạy trong môi trường hiện tại.

## Đo chính sách chọn vùng trên nhãn VisDrone thật (không cần GPU)

Sau khi chuyển train sang COCO, chạy:

```bash
python scripts/evaluate_regions_visdrone.py \
  --coco ./data/VisDroneCOCO/annotations/instances_train.json \
  --max-images 100 --patch-size 256 --budget 4 \
  --out results/real_annotation_coverage
```

Lệnh dùng **chỉ train**; val/test để dành đánh giá detector, không dùng chọn thiết kế. Báo cáo trong `summary.json` là tỷ lệ **bao phủ hình học**, **KHÔNG** phải mAP.
