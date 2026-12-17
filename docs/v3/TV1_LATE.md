# TV1 · Gộp dự đoán trên VisDrone VAL

Seed 2026, 548 ảnh, sliced 2×2, tối đa 100 box/ảnh. HR hai cỡ dùng cùng checkpoint HR-DENS ở 1333×800 và 2000×1200. P2RB và DCN dùng cỡ chuẩn. Từng nguồn đã lọc NMS và giới hạn 500 box. Các phép gộp này chỉ thay bước cuối. Không phục hồi được box đã bị loại trong mỗi nguồn.

| Phương án | AP | AP50 | AP75 | APs | APm | APl | ARs |
|---|---:|---:|---:|---:|---:|---:|---:|
| HR lớn | 27.57 | 44.60 | 29.22 | 20.84 | 36.80 | 40.16 | 29.65 |
| HR hai cỡ, NMS | 27.91 | 44.82 | 29.85 | 20.53 | 37.60 | 47.63 | 29.30 |
| HR hai cỡ, DIoU-NMS | 27.89 | 44.79 | 29.85 | 20.51 | 37.60 | 47.64 | 29.29 |
| HR hai cỡ, Soft-NMS | 28.68 | 46.53 | 30.50 | 21.34 | 38.15 | 48.46 | 31.04 |
| HR lớn + P2RB, NMS | 27.81 | 44.41 | 29.72 | 20.50 | 37.30 | 44.13 | 29.41 |
| HR lớn + P2RB, Soft-NMS | 28.33 | 45.84 | 30.06 | 21.05 | 37.65 | 44.02 | 30.72 |
| HR lớn + DCN, Soft-NMS | 28.27 | 46.02 | 29.86 | 20.89 | 37.80 | 40.46 | 30.29 |
| HR hai cỡ + P2RB, Soft-NMS | 28.52 | 46.15 | 30.34 | 21.15 | 37.89 | 47.43 | 31.03 |

[Soft-NMS](https://arxiv.org/abs/1704.04503) Gaussian sigma 0,5 giảm điểm theo độ chồng lấp. [DIoU-NMS](https://arxiv.org/abs/1911.08287) tính thêm khoảng cách tâm, ngưỡng 0,6 giữ như NMS dự án. [TPH-YOLOv5](https://arxiv.org/abs/2108.11539) có thực nghiệm ensemble trên VisDrone. Nhóm thử gộp khác backbone hoặc khác tầng đặc trưng, dùng NMS và Soft-NMS thay cho WBF của tác giả.

Thời gian hai lượt HR đã đo riêng là 290,9 và 504,5 giây trên Kaggle, chưa tính gộp. Hai nguồn dùng 10 lượt dự đoán mỗi ảnh, ba nguồn dùng 15. Đây là khảo sát trên VAL đã dùng chọn phương án. So sánh cùng đầu vào để tách đóng góp hậu xử lý, không quy toàn bộ chênh lệch với K30 cho kiến trúc. Cần seed độc lập và test-dev sau khi khóa.

Chạy từ sage-uav trong môi trường e155 theo thứ tự hr_multiscale.py, hr_late.py, soft_pairs.py, late_report.py trong kaggle/v3.
