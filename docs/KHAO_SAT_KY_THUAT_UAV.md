# Khảo sát kỹ thuật phát hiện vật nhỏ trong ảnh UAV (21/11/2026)

Mục đích: chọn cải tiến **có cơ sở từ paper + chẩn đoán trên dữ liệu của mình**, thay vì thử nghiệm GPU mò.
Số liệu trong bảng dưới là **số tác giả công bố** (PAPER-REF), khác giao thức, không so trực tiếp với số của nhóm.

## 1. Chẩn đoán trên dữ liệu của mình (CPU, không tốn GPU)

Đo trên `instances_val.json` (548 ảnh, 38.759 vật):

| Chỉ số | Giá trị | Ý nghĩa |
|---|---|---|
| Vật trung bình / ảnh | 70,7 (p90 = 125, max = 317) | VisDrone rất đông |
| Ảnh có > 100 vật | 107 ảnh, chứa **38,6%** tổng số vật | xem mục 2 |
| Kích thước ảnh VAL (trung vị) | 1360×765 → hệ số resize ≈ 0,98 | train scale 1333×800 gần như không thu nhỏ VAL |
| Vật có sqrt(area) < 16 px | 30,8% | rất nhỏ (AI-TOD gọi là "tiny") |
| Vật có sqrt(area) < 32 px | 68,6% | đa số là small theo COCO |

Kết luận chẩn đoán:
- APs kẹt 13,0–13,2 ở mọi biến thể dữ liệu sinh (C0 → A3) ⇒ nút thắt không nằm ở dữ liệu sinh.
- 30,8% vật < 16 px: IoU rất nhạy với lệch vài pixel ở vật nhỏ ⇒ gán nhãn (ATSS trong GFL) dễ bỏ sót mẫu dương cho vật tí hon.
- `max_per_img=100` trong khi 107/548 ảnh có > 100 vật ⇒ trần recall do giao thức COCO; toolkit VisDrone dùng maxDets 500. Đây là **phát hiện giao thức**, báo riêng, không tính là cải tiến mô hình.

## 2. Nhóm kỹ thuật từ paper (PAPER-REF)

| Nhóm | Paper | Ý tưởng chính | Số tác giả báo | Chi phí áp dụng cho nhóm |
|---|---|---|---|---|
| A. Độ đo/gán nhãn cho vật nhỏ | NWD (arXiv 2110.13389) | Mô hình hoá box thành Gaussian 2D, dùng khoảng cách Wasserstein chuẩn hoá thay IoU trong gán nhãn/NMS/loss | +6,7 AP trên AI-TOD | Thấp: đổi hàm tương đồng trong ATSS assigner |
| | NWD-RKA (arXiv 2206.13996) | NWD + gán nhãn theo xếp hạng (ranking-based) | có báo trên VisDrone | Trung bình |
| | RFLA (arXiv 2208.08738) | Gán nhãn theo receptive field Gaussian | cải thiện AI-TOD | Trung bình |
| B. Cắt ảnh/zoom | SAHI (arXiv 2202.06934) | Suy luận + fine-tune theo lát cắt chồng lấn, gộp kết quả | cải thiện AP vật nhỏ trên VisDrone | Thấp: chỉ suy luận trên checkpoint có sẵn |
| | CZDet (CVPRW 2023) | Cắt vùng dày đặc rồi phát hiện lại ở độ phân giải cao | ~+3 AP small | Cao |
| | UFPMP-Det (AAAI 2022) | Gom vùng tiền cảnh thành mosaic để phát hiện lần 2 | cải thiện VisDrone | Cao |
| C. Kiến trúc/hiệu năng | CEASC (CVPR 2023) | Sparse conv thích nghi theo ngữ cảnh trên head | GFL VisDrone 27,8 → 29,1 | Cao (cần CUDA op) |
| | SR-TOD (ECCV 2024) | Tự tái tạo ảnh để làm nổi vật tí hon | cải thiện AI-TOD/VisDrone | Cao |
| D. Dữ liệu | AD-Det (Remote Sensing 2025) | Copy-paste cân bằng lớp + zoom | 37,5 AP VisDrone | Đã làm tương tự (①③) – bão hoà |
| | AeroGen (CVPR 2025) | Sinh ảnh có điều kiện bố cục bằng diffusion | tăng dữ liệu | Rất cao |

Lưu ý: số trên đo theo giao thức của từng paper (backbone, scale, maxDets khác), **không so trực tiếp** với 21,7 mAP của nhóm.

## 3. Chọn hướng (có cơ sở) và tiêu chí đăng ký trước

Đối chiếu chẩn đoán (mục 1) với chi phí (mục 2):

1. **Ưu tiên 1 – NWD trong ATSS assigner của GFL (biến đổi phương pháp có sẵn).**
   - Lý do: 30,8% vật < 16 px; với box 8×8, lệch 2 px làm IoU giảm từ 1 xuống ~0,39 trong khi NWD giảm mượt ⇒ ngưỡng thích nghi mean+std của ATSS loại oan nhiều anchor của vật tí hon. NWD sửa đúng chỗ này.
   - Cách làm: đăng ký `iou_calculator` mới (NWD) qua `custom_imports`, chỉ thay trong `train_cfg.assigner`; giữ nguyên loss/NMS để cô lập tác động. Hằng số C lấy từ kích thước tuyệt đối trung bình của tập train (tính trên CPU).
   - Tiêu chí (đăng ký trước): so với A1-1 cùng dữ liệu/T/seed: **thắng nếu APs ≥ +0,5 và mAP không giảm quá 0,2**; nếu thắng thì chạy seed 2 trước khi kết luận.
   - Ngân sách: 1 run GPU (1 account), không quét tham số.
2. **Ưu tiên 2 – SAHI suy luận cắt lát trên checkpoint A1-1** (không train lại): đo APs khi cắt 2×2 chồng lấn 20%. Tiêu chí: APs ≥ +1,0. Chi phí: 1 job suy luận.
3. **Báo riêng – giao thức maxDets**: chấm lại A1-1 với `max_per_img=500` + AR@500 để mô tả trần recall; ghi là phát hiện giao thức, không phải cải tiến.

Loại bỏ: CEASC/SR-TOD/AeroGen (chi phí cao, rủi ro op CUDA, không kịp hạn 08/12); tiếp tục tinh chỉnh dữ liệu sinh (đã bão hoà, E011–E012).
