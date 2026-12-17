# TV1 V3 · Detector vật thể nhỏ trên VisDrone · 15/12/2026

Đây là thử nghiệm điều chỉnh hướng, chưa đổi đề cương chính thức. Hai thành viên cần thống nhất với thầy nếu thay paper chính. Dừng mở rộng AnyDoor. Phiếu select1-5088c5a7f9f4 có 4/45 mẫu đạt cả sáu mục ở mỗi nhánh, một người chấm. Không kết luận đồng thuận hai người.

## Căn cứ ưu tiên

- [TPH-YOLOv5, bảng 2](https://openaccess.thecvf.com/content/ICCV2021W/VisDrone/papers/Zhu_TPH-YOLOv5_Improved_YOLOv5_Based_on_Transformer_Prediction_Head_for_Object_ICCVW_2021_paper.pdf#page=7) trên VisDrone2021 testset-dev, thêm P2 cho YOLOv5 đưa AP 28,88 lên 31,03. Nhóm chỉ kế thừa ý tưởng thêm đầu dự đoán stride 4 trên GFL.
- [QueryDet, phương trình 5 và bảng 2–3](https://arxiv.org/pdf/2103.09136#page=5). RetinaNet 26,21 lên 28,32 AP trên VisDrone với cả QueryDet và CSQ. Trên COCO, riêng HR giảm 37,46 xuống 36,10, HR kèm cân bằng loss đạt 38,11. Thử tách hai hiệu ứng. Dùng dải VisDrone 1 đến 2,6 tuyến tính cho 6 tầng, cùng nhân QFL, GIoU và DFL theo từng tầng trước khi cộng. Đây là chuyển kỹ thuật sang GFL, không có QueryHead, CSQ hay cam kết tăng tốc. Hệ số tuyệt đối cũng ảnh hưởng độ lớn gradient.
- [SAHI](https://arxiv.org/pdf/2202.06934#page=4) đánh giá AP50. V1 dùng GFL và lưới 2×2 chồng 20%, khác detector, cách lấy lát và lịch của tác giả. [Mô phỏng ATSS](../v2/evidence/atss_p2_sim_20261210.json) trên 300 ảnh FIT cho thấy cơ hội cải thiện gán mẫu nhỏ, chưa đo được AP.

## Đối chứng khóa trước khi có AP V3

K09 A1_1 seed 2026, train_fit + train_monitor + A1_1 + TILES, 6.198 lát với 116.917 nhãn dương, 4.854 bước, batch 4 × 2 T4. Giữ ATSS và cấu hình suy luận K25. P2 phải có 10 lớp và sáu stride 4 đến 128. Chuyển tham số theo stride, riêng P2 khởi tạo mới. So sánh lịch sử cần kiểm lại môi trường và dữ liệu trước khi quy nguyên nhân.

| Nhánh | Full VAL AP / APs @100 | Sliced VAL AP / APs @100 | Mục đích |
|---|---|---|---|
| K25 SF_T P3 | 23,08 / 13,97 | 25,82 / 18,21 | Đối chứng trực tiếp |
| P2-SF | chờ | chờ | Thêm P2 |
| P2RB-SF | chờ | chờ | Tác động cân bằng loss so với P2 |
| DENS_SF V1 seed 2026 | xem E020 | 26,38 / 18,78 | Mốc mạnh của TV1, khác chọn lát |

Tiêu chí nội bộ đề xuất để gọi là cải thiện lớn, không lấy từ paper. Trên VAL sliced @100 trung bình hai seed, yêu cầu ít nhất +3 AP và +4 APs so với DENS_SF (26,29 / 18,90), cả hai seed cùng tăng, kiểm thêm test-dev sau khi chốt. Báo cả full, @500, AP50, AP75, APm, APl, theo lớp, thời gian, VRAM. Không chuyển cột để tìm chiến thắng. Chưa so hơn tác giả nếu không trùng split, detector, metric và ngân sách. Mức thấp hơn chỉ là kết quả ablation. P2 có chi phí cao, cần lượng hóa đánh đổi.

## Lộ trình

1. 15–17/12 kiểm tra cấu hình, chuyển trọng số, chạy hai nhánh. Nếu lỗi kỹ thuật thì sửa và chạy lại đúng nhánh. Đếm đủ ảnh, kiểm checkpoint, loss, log, báo cáo cả hai chế độ.
2. 18–20/12 nếu tăng rõ cả AP lẫn APs so với K25, xác nhận trên DENS_SF bằng cùng cơ chế chọn lát và đối chứng P3. Nếu cả hai giảm, dừng mở rộng P2, xem lỗi theo kích thước và chi phí, bảo toàn kết quả V1. Không tự động tăng ngân sách tìm hyperparameter.
3. 21–23/12 kiểm tra seed 2027, bootstrap theo ảnh ghép cặp với detector đối chứng, khóa cấu hình trước test-dev. Đối chiếu nguồn dữ liệu vì test-dev V1 đã từng được xem.
4. 24–29/12 hoàn thiện demo ảnh thật có ground truth, lỗi bỏ sót/phát hiện nhầm, slide chi phí và giới hạn. Không yêu cầu mọi biến thể thắng.

## Kiểm tra độc lập ngày 15/12 · 548 ảnh VAL

Chạy kaggle/v3/size_baseline.py bằng môi trường e155, đọc lại dự đoán gốc của K25 và K30, cắt 100 dự đoán điểm cao nhất mỗi ảnh trước COCOeval. Cả hai AP tổng trùng báo cáo tới 0,01. Khoảng theo căn diện tích hộp gốc, đóng bên trái, mở bên phải. Đây là phân tích lỗi bổ sung của nhóm trên 10 lớp, không thay APs chuẩn. Không trung bình các AP theo số hộp.

| Kích thước | GT không crowd | AP K25 | AP K30 | Recall@IoU 0,50 trung bình lớp K30 |
|---|---:|---:|---:|---:|
| dưới 8 px | 2.342 | 4,16 | 4,55 | 15,56 |
| 8 tới dưới 16 px | 9.608 | 12,20 | 13,30 | 37,63 |
| 16 tới dưới 32 px | 14.625 | 23,27 | 23,76 | 53,98 |
| từ 32 px | 12.184 | 36,56 | 36,95 | 68,18 |
| Chung | 38.759 | 25,82 | 26,38 | 53,94 |

[SF_T](SF_T_size.json) và [DENS_SF](DENS_SF_size.json). 24.233/38.759 hộp nằm trong khoảng 8 đến dưới 32 px. Đây là nhóm cần xem kỹ khi phân tích P2. Mô phỏng ATSS riêng trên FIT 8–16 px có 716/2.846 hộp thiếu mẫu dương ở P3 và 102/2.846 với P2. Điều này chỉ hỗ trợ quyết định thử nghiệm. Với P2, 90.862/121.445 positive nằm ở tầng đầu tiên. Cần đo cả chi phí và độ chính xác trên vật lớn.

Kiểm thử CPU qua kaggle/v3/check_model.py dùng hai tensor ảnh ngẫu nhiên 128×128 và hộp giả lập, không ghi điểm AP. Kiểm tra đúng 10 lớp, nạp state_dict từ GFL-P3 vừa khởi tạo theo stride, đúng năm tensor chỉ có ở P2, sáu mức đầu ra, loss hữu hạn và gradient khác 0 ở lateral C2 cho cả hai đầu GFL. Hai nhánh có cùng 32.935.060 tham số. Tệp warm.json trên máy huấn luyện mới xác minh checkpoint K09 thực tế. Khi hoàn thành, dùng compare.py trước rồi size_baseline.py p2 hoặc p2rb để đối chiếu.

## 15/12 20:17 · V3 nhánh DENS

Giữ GFL R50 P3–P7, K09 A1_1 seed 2026, 4.854 bước AMP 2×4, lấy lát mật độ như K30 (6.471 lát, 193.220 positive). K20 NWD đã giảm 0,1 APs, không quét lại. Đối chứng gốc K30 VAL sliced @100 cùng seed 26,38/18,78. Cần kiểm lại nguồn K09 của K30 trước khi quy mọi chênh lệch cho kiến trúc.

- DCN-DENS áp dụng [DCNv2](https://arxiv.org/pdf/1811.11168) vào 13 conv 3×3 ở C3–C5. [GFL, bảng 4](https://arxiv.org/pdf/2006.04388#page=8) có thử DCN trên backbone lớn hơn ở COCO. Chỉ kế thừa kỹ thuật tích chập biến dạng, không dùng feature mimicking. Kiểm config CPU 33.150.450 tham số.
- HR-DENS giữ conv thường, train 2000×1200 thay cho 1333×800, giữ tỷ lệ. [QueryDet, hình 4](https://arxiv.org/pdf/2103.09136#page=6) khảo sát độ phân giải trên VisDrone. Hệ số 1,5 là lựa chọn kỹ thuật của nhóm. Kiểm config CPU 32.279.187 tham số.
- Cả hai chấm full và sliced tại hai mức resize. So sánh chính với K30 ở standard sliced @100. Large đo đánh đổi tốc độ/độ phân giải trên cùng checkpoint. Không gọi chênh lệch large so standard là gain kiến trúc. Hai nhánh thay đổi hai yếu tố khác nhau, không dùng chênh lệch trực tiếp giữa chúng để tách riêng DCN.
- Chỉ xem xét khóa đề tài và chia hai thành viên khi đạt ngưỡng đã nêu, kiểm chứng hai seed và kiểm tra tổng quát hóa. Modal được phép cho thử nghiệm tốn thời gian trên Kaggle, không gửi trùng.
