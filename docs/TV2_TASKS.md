> **CẬP NHẬT 02/12/2026:** Các câu “chưa có GFL” bên dưới mô tả mốc TV2 ngày 21/11, không phản ánh toàn kho. TV1 đã có [báo cáo GFL trên VisDrone](../reports/tv1/RESULTS.md). **TV2 vẫn chưa có kết quả B1/B2 trên VisDrone**. Mã kết nối COCO + bộ lấy mẫu GFL được mô tả trong [TV2_INTEGRATION_20261202.md](TV2_INTEGRATION_20261202.md), nhánh chưa gộp.
 
# Thành viên 2 — B1 (②) và B2 (④)

**Trạng thái:** Mã nguyên mẫu được kiểm thử với **dữ liệu mô phỏng**; chưa huấn luyện GFL, chưa có mAP/APs, chưa kiểm định trên VisDrone. Bản đối chứng `lr_proxy` **không phải** bản tái hiện chính xác thuật toán LR trong UAVGen.

## B1: kiểm tra và hiệu chỉnh nhãn ảnh sinh

Đầu vào JSON: `layout` (nhãn bố cục), `predictions` (khung mô hình dự đoán trên ảnh gốc), `flipped_predictions_raw` và `image_width` (để đưa khung của ảnh lật về hệ gốc). Tọa độ theo `xyxy` pixel ảnh gốc; lớp 1..10; mỗi dự đoán cần `confidence`.

Lệnh (ở thư mục gốc của nhánh TV2):

```bash
python -m pip install -e '.[test]'
python -m sage_uav.tv2_cli refine --input demo/tv2/label_cases.json --out experiments/B1/demo_run --mode all
```

4 đối chứng cùng dữ liệu: `lr_proxy` (IoU), `scale_only` (IoU + tâm chuẩn hóa theo kích thước), `stability_only` (IoU + nhất quán sau lật), `full` (kết hợp). Quyết định: **KEEP / ADJUST / REVIEW**. Dự đoán không khớp không được tự động thêm vào nhãn huấn luyện. Các ca REVIEW cần con người xác minh.

Đầu ra: `comparison.csv`, `<mode>/label_decisions.csv`, `decisions.json`, `reference_eval.json` khi có chuẩn. Trong demo dùng `reference_boxes` do nhóm **mô phỏng**, không phải nhãn thật. Khi có 100 ảnh sinh được kiểm tra độc lập, đổi thành `human_verified_boxes`, lưu bản gốc và các bất đồng gán nhãn, chạy lại cùng mô hình và cùng ảnh cho cả bốn chế độ.

**Lưu ý:** Cải tiến kích thước có thể sửa nhầm, kiểm tra độ ổn định có thể chuyển ca đó sang REVIEW nhưng cũng làm giảm số nhãn tự động chấp nhận. Vì thế phải báo cáo cả Precision, Recall, F1, tỷ lệ sửa sai và tỷ lệ REVIEW.

## B2: điểm chất lượng và lịch phối trộn

```bash
python -m sage_uav.tv2_cli mix --input demo/tv2/mix_manifest.json --out experiments/B2/demo_run --mode all --epochs 6 --steps 10 --batch-size 4 --seed 42 --demo
```

Mỗi ảnh sinh cần `image_id`, `origin=synthetic`, `source_split=train` và `source_image_ids`. Chỉ sử dụng `--demo` với `demo_train`; dữ liệu từ val/test bị từ chối. Ba chỉ số đầu vào đều phải **được đo** trên ảnh sinh, nằm trong [0,1]: `label_quality`, `consistency`, `class_balance`.

Điểm khởi tạo có thể điều chỉnh sau đối chứng:

`q = 0.50 * label_quality + 0.35 * consistency + 0.15 * class_balance`

Ngưỡng thử `q >= 0.65`, đây là giả thuyết chứ không phải thông số tối ưu đã được chứng minh. Đối chứng gồm `fixed`, `quality_only`, `curriculum_only`, `full`. Lịch có tổng **số bước cập nhật và số lượt lấy ảnh sinh bằng nhau** giữa bốn phương pháp. Phương pháp có lọc có thể lấy lặp ảnh đạt chuẩn để giữ ngân sách: phải báo cáo rõ.

Đầu ra: `comparison.csv`, `<mode>/schedule.csv`, `quality_weights.csv`, `schedule.json`. Những giá trị `sample_weight` trong JSON mới là **đề xuất cho trình lấy mẫu**, chưa được áp dụng vào hàm mất mát GFL. Chưa có phần kết nối trình nạp dữ liệu của MMDetection. `APs`/`mAP` để trống cho đến khi có huấn luyện thật.

## Nhiệm vụ thật phải tiếp tục

1. Chốt R0/R1 GFL–ResNet50 và dữ liệu VisDrone train/val đúng giao thức.
2. TV1 bàn giao `synthetic_manifest.json` của ảnh Copy-Paste hoặc VPC-DM, không nhận ảnh có nguồn từ validation/test.
3. Xuất dự đoán trên ảnh gốc/lật từ bộ phát hiện đã huấn luyện; không lấy chính ảnh kiểm tra để gian lận đánh giá.
4. Kiểm tra độc lập **ít nhất 100 ảnh sinh**; lập bảng nhãn đúng/sai của B1.
5. Kết nối lịch B2 vào **bộ nạp dữ liệu** của MMDetection, giữ nguyên số lần cập nhật; sau đó đo APs/mAP trên val cố định.
6. Lưu log, commit, seed, GPU, ảnh minh họa và ca thất bại vào `PROJECT_NOTES.txt`.

## Gợi ý slide

- Trang 9: vẽ hai khối **② nhãn và độ ổn định** → **④ điểm chất lượng và lịch học**. Giải thích lý do một vật thể 8x8 lệch 2 pixel có IoU = 0,6.
- Trang 10: bảng bốn chế độ đối chứng của B1 và B2, giữ cấu hình công bằng.
- Trang 11: phân biệt rõ **kiểm thử mô phỏng** với **VisDrone thật**; không viết tăng APs khi chưa có log GPU.
