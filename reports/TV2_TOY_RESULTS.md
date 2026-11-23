# TV2 — Kết quả mô phỏng CPU, không phải kết quả VisDrone

**Ngày thực hiện:** 21/11/2026. **Tình trạng:** Gói mã TV2 cục bộ đã chạy `pytest` **23/23 đạt**. Mã trên GitHub được chuyển qua công cụ kết nối dưới dạng tệp văn bản riêng; chỉ được coi là đã xác minh trên GitHub khi các kiểm thử ở nhánh đó chạy thành công.

## B1: đối chứng trên chuẩn mô phỏng (ba nhãn, một dự đoán dư)

| Phương pháp | KEEP | ADJUST | REVIEW | F1 (dữ liệu mô phỏng) |
|---|---:|---:|---:|---:|
| lr_proxy | 1 | 1 | 3 | 0,8000 |
| scale_only | 1 | 2 | 1 | 0,6667 |
| stability_only | 1 | 1 | 3 | 0,8000 |
| full | 1 | 1 | 2 | 0,8000 |

Một dự đoán sai được chế độ `scale_only` chấp nhận; chế độ `full` đưa về REVIEW. Không suy ra phương pháp `full` tốt hơn thật vì bộ dữ liệu quá nhỏ và mô phỏng.

## B2: 4 ảnh sinh mô phỏng, 4 ảnh thật giả lập

- 6 epoch, 10 step/epoch, 4 ảnh/step → **60 bước cập nhật dự kiến**, 240 lượt ảnh.
- Tất cả 4 cách `fixed/quality_only/curriculum_only/full` có **72 lượt ảnh sinh**, nhằm đảm bảo ngân sách so sánh.
- 3/4 ảnh sinh mô phỏng đạt điểm chất lượng ≥0,65.
- `full`: lịch tỷ lệ ảnh sinh từng epoch **17,5% → 30% → 42,5% → 42,5% → 30% → 17,5%**.
- Chưa có trình nạp dữ liệu GFL dùng lịch và chưa huấn luyện mô hình. **APs/mAP: chưa đo.**

Cần chạy tiếp trên 100 ảnh sinh được người xác minh, sau đó R0/R1/B1/B2 trên GFL để có kết quả khoa học.
