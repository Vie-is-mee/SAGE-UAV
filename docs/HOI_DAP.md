# Ngân hàng hỏi đáp — phần TV1 (① chọn vùng, ③ phân bổ theo lỗi)

Mục tiêu: trả lời được câu hỏi bất kỳ của thầy về lý thuyết và về lựa chọn thiết kế. Mỗi câu trả lời ngắn, có lý do và có số liệu khi đã có. Bổ sung dần sau mỗi thực nghiệm (mục tiêu ≥ 40 câu trước 05/12).

## A. Bài toán và dữ liệu

**A1. Vì sao phát hiện vật thể nhỏ trong ảnh UAV khó?**
- Vật nhỏ chỉ chiếm vài chục pixel. Qua backbone stride 8–32, đặc trưng của vật gần như biến mất ở các tầng sâu.
- Ảnh UAV có mật độ cao, che khuất và nền phức tạp. Lớp mất cân bằng mạnh (car, pedestrian chiếm phần lớn).
- Chỉ số IoU nhạy với lệch vài pixel khi khung nhỏ, nên cùng sai số định vị thì AP vật nhỏ giảm nhiều hơn.

**A2. "Vật nhỏ" định nghĩa thế nào trong đồ án?**
- Theo COCO: APs tính cho vật có diện tích < 32² px (đo ở ảnh gốc).
- Trong ① và ③ nhóm dùng s = √(diện tích): tiny là s < 16, và chia ô kích thước <8 / 8–16 / 16–32 / ≥32.
- Bản code bước 1 dùng "cạnh lớn ≤ 12 px". Đã đổi sang √a vì nhất quán với APs của COCO và không bị lệch khi khung dài, mảnh.

**A3. Vùng ignore và lớp "others" của VisDrone xử lý thế nào? Vì sao?**
- VisDrone đánh dấu vùng không gán nhãn (lớp 0) và vật không thuộc 10 lớp (lớp 11).
- Code cũ bỏ hẳn, nên khi chấm, detector phát hiện đúng một chiếc xe trong vùng không gán nhãn vẫn bị tính là FP.
- Nhóm ghi các vùng này thành `iscrowd = 1`, nhân bản cho cả 10 lớp. COCOeval khi đó bỏ qua dự đoán rơi vào vùng crowd, gần với bộ chấm chính thức của VisDrone. Lúc huấn luyện, MMDetection coi crowd là ignore, không dùng làm mẫu dương.

**A4. Vì sao chia TRAIN-FIT/MONITOR theo chuỗi video mà không theo ảnh?**
- Ảnh VisDrone cắt từ video; các frame liền nhau gần như giống nhau.
- Chia theo ảnh thì MONITOR chứa frame "anh em" của ảnh đã học. Lỗi đo trên đó bị lạc quan, nên ③ ưu tiên sai ô.
- Tên file `0000002_00005_d_0000014.jpg` có 7 chữ số đầu là mã chuỗi. Nhóm gom theo mã này (regex `^(\d{7})_`), kiểm chứng ở D0.

## B. Detector GFL

**B1. GFL khác FCOS/ATSS ở đâu?**
- GFL dùng ATSS để gán mẫu (ngưỡng IoU thích nghi theo thống kê từng vật).
- **Quality Focal Loss (QFL):** gộp điểm phân loại và chất lượng định vị (IoU) thành một nhãn mềm liên tục. Nhờ vậy điểm dùng để xếp hạng lúc NMS khớp với lúc huấn luyện.
- **Distribution Focal Loss (DFL):** biểu diễn mỗi cạnh của khung bằng một phân bố rời rạc thay vì một số thực, rồi tập trung xác suất quanh giá trị đúng. Cách này hợp với biên mờ của vật nhỏ.

**B2. Vì sao chọn GFL-R50 làm baseline?**
- UAVGen báo cáo kết quả với GFL-R50 trên VisDrone (24,5 → 25,9 mAP), nên chọn cùng detector giúp so sánh được về phương pháp.
- Mô hình vừa với Kaggle T4.
- Cấu hình test (1333×800, max_per_img = 100) giữ mặc định của MMDetection.

## C. Cải tiến ① SC-FRS

**C1. ① khác FRE-DP của UAVGen ở đâu?**
- FRE-DP chọn vùng có nhiều vật (mật độ). Mỗi vật có giá trị như nhau.
- ① cho mỗi vật một trọng số theo độ nhỏ liên tục T(a), độ hiếm lớp R(c) và lề ngữ cảnh ctx.
- ① cộng thưởng cho lớp mới xuất hiện, phạt vùng trùng vùng đã chọn và phạt vùng cắt ngang khung (cut). Khung bị cắt sẽ thành nhãn hỏng khi crop.
- Ablation tách từng phần: A1-1 (mật độ), A1-2 (+ độ nhỏ) và A1-3 (đầy đủ).

**C2. Vì sao dùng thuật toán tham lam? Có bảo đảm gì không?**
- Hàm f(S) = Σ trọng số các vật được phủ (đếm mỗi vật một lần) cộng số lớp được phủ là hàm phủ có trọng số, nên **monotone submodular**: thêm vùng vào tập lớn hơn thì lợi ích biên không tăng.
- Với ràng buộc số phần tử K, tham lam đạt ≥ (1 − 1/e) ≈ 63% giá trị tối ưu (Nemhauser, Wolsey, Fisher 1978).
- Hai số hạng phạt overlap và cut làm mất tính chất này. Đó là đánh đổi có chủ ý và được đo riêng bằng ablation.
- Nhóm dùng **lazy greedy** (Minoux 1978): lợi ích biên chỉ giảm dần, nên chỉ tính lại khi phần tử đứng đầu hàng đợi đã cũ. Kết quả giống tham lam thường nhưng nhanh hơn nhiều.

**C3. Vì sao độ hiếm lớp dùng "effective number" (Cui et al., CVPR 2019)?**
- Trọng số 1/n quá cực đoan với lớp rất hiếm.
- Effective number E_n = (1 − βⁿ)/(1 − β) tính đến việc mẫu thêm vào trùng lặp thông tin. Trọng số (1 − β)/(1 − βⁿ) mượt hơn và có tham số β điều chỉnh (β → 0 cho trọng số đều, β → 1 cho 1/n).

**C4. Vì sao ghép mosaic 3×5 ô 256 px?**
- Ảnh ghép 768×1280 gần với kích thước detector resize (1333×800), hệ số khoảng 1,04.
- Nhờ vậy vật dán vào giữ nguyên kích thước thật. Nếu ghép 2×2 (512×512) thì detector phóng to khoảng 1,56 lần, làm lệch phân bố kích thước so với ảnh test. Đây cũng là lý do APs có thể không tăng dù thêm nhiều vật nhỏ.

**C5. Các chỉ số Cov_tiny, Cov_all có phải bằng chứng không?**
- Chỉ là bằng chứng hình học: vùng chọn phủ được bao nhiêu vật. **Không phải AP.**
- Bằng chứng chính là AP/APs trên VAL sau khi fine-tune, so với R1 (ngẫu nhiên) và A1-1 (mật độ) cùng giao thức.

## D. Cải tiến ③ EADA

**D1. Vì sao lỗi phải đo trên TRAIN-MONITOR, không đo trên VAL?**
- Đo trên VAL rồi sinh dữ liệu theo lỗi VAL là dùng tập đánh giá để huấn luyện (rò rỉ). Kết quả VAL khi đó không còn khách quan.
- Đo trên chính ảnh đã học thì lỗi rất thấp, không phản ánh khả năng tổng quát.
- Vì vậy R0_fit chỉ học TRAIN-FIT, và lỗi đo trên MONITOR là lỗi ngoài mẫu.

**D2. Công thức làm mượt e_g có ý nghĩa gì?**
- e_g = (FN + 0,5·LOC + CLS + k·ē)/(N + k): đây là kỳ vọng hậu nghiệm của tỷ lệ lỗi với tiên nghiệm Beta có trung bình ē (lỗi chung) và độ mạnh k = 10 "mẫu ảo".
- Ô ít mẫu bị kéo về ē, nên không phóng đại ô chỉ có 2–3 vật.
- LOC tính nửa trọng số vì vật vẫn được phát hiện, chỉ lệch khung.

**D3. Vì sao giữ ρ = 25% phân bố tự nhiên và có trần cap?**
- Chỉ dồn vào ô khó (giống OHEM) dễ làm lệch phân bố, quá khớp vào vài ô và làm giảm AP ở các ô khác.
- ρ giữ đa dạng (khám phá); cap ngăn một ô chiếm quá nhiều ngân sách.
- Ablation A2-1 (chỉ ô khó, ρ = 0) và A2-2 (đầy đủ) kiểm chứng điều này.

**D4. "Tổng điểm lỗi của ảnh được chọn tăng" có chứng minh ③ tốt không?**
- Không. Đó chính là hàm mục tiêu mà thuật toán tối đa, nên tăng là đương nhiên.
- Bằng chứng là recall/AP trên VAL ở các ô được ưu tiên tăng, các ô khác không giảm quá mức, và APs/mAP tổng tăng so với A2-0.

## E. Giao thức thực nghiệm

**E1. Vì sao cần đối chứng C0?**
- Mọi biến thể đều fine-tune thêm T bước từ R0_fit. Nếu không có C0 (fine-tune cùng T bước nhưng chỉ ảnh thật), không biết AP tăng nhờ dữ liệu sinh hay chỉ nhờ học thêm.

**E2. Vì sao không dùng FLUX/ControlNet như UAVGen?**
- FLUX khoảng 12 tỷ tham số, không chạy được trong ngân sách T4 16 GB và 30 giờ GPU/tuần.
- Nhóm thay bằng Copy-Paste có kiểm soát và ghi rõ đây là bộ sinh thay thế. Đóng góp của nhóm nằm ở **chọn vùng (①) và phân bổ (③)**, và hai phần này độc lập với loại bộ sinh.
