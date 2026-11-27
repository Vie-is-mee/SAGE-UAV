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
- Mọi biến thể train từ đầu với cùng số bước T = 9.708. C0 cùng T bước nhưng chỉ ảnh thật. Không có C0 thì không biết AP tăng nhờ dữ liệu sinh hay nhờ điều gì khác (seed, lịch học).
- Ban đầu kế hoạch là fine-tune từ R0_fit; đã đổi sang train từ đầu (20/11) để giống giao thức UAVGen và loại nghi vấn "tăng do học thêm".

**E3. Vì sao ảnh tổng hợp "thay" lượt xem ảnh thật chứ không cộng thêm bước?**
- Số bước cố định nên mọi run tốn cùng chi phí tính toán. Nếu cộng thêm bước cho run có dữ liệu sinh thì không tách được hiệu ứng "nhiều dữ liệu hơn" với "học lâu hơn".

**E4. Nhiễu seed lớn cỡ nào và nhóm xử lý ra sao?**
- A1-1: seed 2026 → 21,8, seed 2027 → 21,6 mAP (APs đều 13,1). A1-3: 21,7 cả hai seed. Chênh giữa hai seed cùng cấu hình ≈ 0,2 mAP.
- Vì vậy luật đặt trước: chênh < 0,5 AP thì phải chạy seed thứ 2 rồi mới kết luận. A3 (③ v2) +0,2 ở seed 1 nhưng seed 2 không lặp lại → kết luận là nhiễu (E012).

**E5. Tiêu chí "thắng" được đặt khi nào? Vì sao quan trọng?**
- Ghi vào nhật ký *trước* khi chạy (APs ≥ +0,5 và mAP không giảm quá 0,2 so với R1 và A1-1). Đặt sau khi xem số thì dễ chọn ngưỡng có lợi cho mình (HARKing).
- Chọn cấu hình chỉ trên VAL; test-dev chỉ chạy một lần ở cuối, báo cáo đủ mọi mô hình.

## F. Kết quả và bài học (kể cả kết quả âm)

**F1. Dữ liệu sinh có giúp không?**
- Có, nhưng ít: C0 21,4 / APs 12,5 → A1-1 21,8 / APs 13,1 (+0,4 mAP, +0,6 APs, AP-VAL). Chọn vùng ngẫu nhiên (R1) gần như không giúp (21,3 / 12,7). Vậy cách chọn vùng có ý nghĩa, đúng hướng của UAVGen.

**F2. ① SC-FRS có hơn chọn theo mật độ (A1-1 ≈ FRE-DP) không?**
- Không, trong sai số seed: A1-3 21,7 (cả hai seed) so với A1-1 21,8/21,6; APs 13,0 so với 13,1.
- Giải thích có cơ sở: ① phủ thêm vật tí hon về hình học (bằng chứng GEOMETRY), nhưng vật < 16 px sau khi dán vẫn chỉ còn vài pixel trên P3 (stride 8). Nút thắt là độ phân giải đặc trưng, không phải *số lượng* vật nhỏ được thấy. Cùng một lượng dữ liệu, cách chọn vùng nào cũng chạm trần này.

**F3. ③ (phân bổ theo lỗi) có giúp không?**
- v1 (A2-2): 21,2, kém R1. v2 (A3, chọn vùng theo trọng số lỗi): +0,2 ở seed 1 nhưng không lặp lại ở seed 2. Tăng liều lên 1.400 ảnh (D1400) cũng không đạt.
- Bài học: lỗi đo trên MONITOR tập trung ở ô vật tí hon và lớp hiếm; đổ thêm mẫu vào đúng các ô đó vẫn không vượt được giới hạn độ phân giải ở F2. Đây là kết quả âm có giả thuyết giải thích (kiểm chứng tiếp ở mục H bằng suy luận cắt lát).

**F4. Vì sao báo cáo kết quả âm?**
- Thầy chấm "biến đổi cái có sẵn và hiểu sâu". Một cải tiến không đạt nhưng có giả thuyết, tiêu chí đặt trước, seed lặp và phân tích nguyên nhân cho thấy hiểu bài toán hơn một con số tăng 0,1 không kiểm chứng.

## G. NWD trong bộ gán nhãn ATSS (E013)

**G1. NWD là gì?**
- Wang et al. 2021 (arXiv 2110.13389): mô hình hoá khung (cx, cy, w, h) thành Gaussian 2D N([cx, cy], diag(w²/4, h²/4)). Khoảng cách Wasserstein-2 giữa hai Gaussian: W₂² = Δcx² + Δcy² + (Δw² + Δh²)/4. NWD = exp(−√W₂² / C).
- Khác IoU: thay đổi mượt khi lệch vài pixel và khác 0 kể cả khi hai khung không chồng nhau. Ví dụ khung 8×8 lệch 2 px: IoU 0,39 nhưng NWD 0,90.

**G2. Nhóm thay ở đâu, vì sao chỉ ở đó?**
- Chỉ thay `iou_calculator` trong ATSS assigner (chọn anchor dương). Loss, nhãn chất lượng của QFL và NMS vẫn dùng IoU, để cô lập tác động của *gán nhãn*.
- C = 28 = √diện tích trung bình của vật train ở độ phân giải huấn luyện (đo trên CPU, không dò trên VAL).

**G3. Kết quả và vì sao không tăng?**
- K20: 21,9 mAP / APs 13,0 so với A1-1 21,8 / 13,1 → không đạt tiêu chí (cần APs ≥ +0,5).
- ATSS vốn đã đặt ngưỡng theo thống kê *từng vật* (mean + std của IoU các anchor ứng viên), nên vật nhỏ không bị loại bởi ngưỡng cố định như ở RetinaNet. Bài báo NWD báo cáo mức tăng lớn chủ yếu trên tập AI-TOD (vật trung bình 12,8 px) với các bộ gán dựa trên ngưỡng IoU; VisDrone ở 1333×800 có vật trung bình 28 px. Rủi ro này đã được ghi trước khi chạy.

**E2. Vì sao không dùng FLUX/ControlNet như UAVGen?**
- FLUX khoảng 12 tỷ tham số, không chạy được trong ngân sách T4 16 GB và 30 giờ GPU/tuần.
- Nhóm thay bằng Copy-Paste có kiểm soát và ghi rõ đây là bộ sinh thay thế. Đóng góp của nhóm nằm ở **chọn vùng (①) và phân bổ (③)**, và hai phần này độc lập với loại bộ sinh.

## H. Suy luận cắt lát (SAHI) và giao thức maxDets (E014)

**H1. Vì sao chuyển sang suy luận cắt lát sau khi các thay đổi phía train đều kẹt?**
- Năm biến thể train (dữ liệu sinh, ① , ③ v1/v2, liều lượng, NWD) đều cho APs ≈ 13 ± 0,2. Khi nhiều can thiệp khác nhau cùng chạm một trần, nhiều khả năng nút thắt nằm ở chỗ chúng *không* đụng tới: độ phân giải.
- Ảnh VisDrone ~1360–2000 px bị resize về 1333×800. Một vật 12 px còn ~8 px, tức ~1 ô trên P3 (stride 8): gần như không còn đặc trưng để phân loại. D0 cho thấy test-dev có 13,0 % vật < 8 px (VAL 6,0 %).
- Kiểm tra giả thuyết này rẻ: chỉ cần suy luận lại các checkpoint đã có, không train.

**H2. SAHI làm cụ thể những gì?**
- Akyon et al. 2022 (arXiv 2202.06934). Nhóm cài lại trong `src/sliced_infer.py`, không dùng thư viện sahi.
- Mỗi ảnh chạy 5 lượt: 1 lượt toàn ảnh (giữ vật lớn) + lưới 2×2 lát chồng lấn 20 %. Mỗi lát (~800 px) đi qua cùng pipeline test 1333×800 nên được phóng ~1,8× ⇒ vật nhỏ có gấp ~3 lần số pixel.
- Bỏ box của lát chạm mép lát nằm *bên trong* ảnh (vật bị cắt cụt). Dời toạ độ về ảnh gốc, gộp bằng NMS theo lớp IoU 0,6 (cùng ngưỡng với test_cfg GFL), giữ top-500.

**H3. Kết quả?**
- VAL, A1-1, @100: mAP 21,79 → 22,51, APs 13,10 → **15,40 (+2,30)**. Seed 2027: +2,36 APs. Gấp > 10 lần nhiễu seed ⇒ đạt tiêu chí đặt trước (APs ≥ +1,0, mAP không giảm quá 0,2).
- Test-dev (chạy một lần): mAP 17,65 → 19,50, APs 8,81 → 11,76 (+2,95). Tăng mạnh hơn VAL, đúng như dự đoán từ D0 vì test-dev nhiều vật cực nhỏ hơn.
- Áp dụng cho cả 6 mô hình đều tăng ⇒ đây là hiệu ứng của phương pháp, không phải may của một checkpoint.

**H4. Mặt trái là gì?**
- APl giảm 2–4 điểm và APm giảm ~1,3. *Giả thuyết* (chưa kiểm chứng riêng): vật lớn bị lát cắt nên sinh box cụt; box cụt chưa chạm mép lọt qua bộ lọc, và NMS IoU 0,6 không gộp được box cụt với box đầy đủ (IoU giữa chúng thấp) ⇒ thêm false positive.
- Hướng sửa: chỉ nhận box từ lát cho vật nhỏ (gộp theo kích thước), hoặc dùng NMM (gộp box thay vì xoá) như SAHI gốc. Chưa làm, ghi là hạn chế.
- FP tăng mạnh ở vật nhỏ: trên 11 ảnh demo, FP 8–32 px tăng 627 → 1.429 (trùng ở vùng chồng lấn, nền phóng to). Nhầm van/car và people/pedestrian cũng tăng.
- Vật < 8 px: FN chỉ giảm 14 % (8–16 px giảm 37 %), nên phóng 1,8× chưa đủ với vật vài pixel.
- Chi phí: thời gian suy luận ≈ 1,9–2,6×.

**H5. maxDets 100 và 500 khác nhau thế nào? Có phải "ăn gian" không?**
- COCOeval mặc định chỉ chấm 100 box/ảnh. VAL có trung bình 70,7 vật/ảnh và 107/548 ảnh có > 100 vật ⇒ trần 100 chặn recall. Toolkit chính thức của VisDrone chấm 500.
- Chỉ đổi giao thức (không đổi mô hình) đã +1,8 mAP. Vì thế khi so với bài báo dùng toolkit VisDrone phải nêu rõ giao thức; nhóm giữ @100 làm bảng chính (chuẩn COCO, khớp mọi số trước đó) và báo @500 song song.
- Chi tiết kỹ thuật: maxDets của COCOeval tính theo *từng ảnh × từng lớp*, còn `max_per_img` của MMDetection tính theo ảnh. Nhóm cắt top-K mỗi ảnh trước rồi mới chấm. `summarize()` của pycocotools cứng 100 ở các dòng AP, nên AP được tính trực tiếp từ mảng `precision`.

**H6. Đóng góp của ① còn ý nghĩa khi SAHI mạnh hơn nhiều không?**
- Có, nhưng nhỏ và phải nói thật. Trong chế độ cắt lát, A1-1 vẫn hơn C0 +0,28 mAP / +0,55 APs (VAL), +0,37 / +0,51 (test-dev): hai hướng *cộng dồn* chứ không triệt tiêu nhau.
- Giữa các cách chọn vùng (A1-1, A1-3 ①, COMB-A) chênh ≤ 0,35 APs, nằm trong nhiễu seed ⇒ không tuyên bố cách nào thắng.
- Cấu hình chốt của TV1 = A1-1 + SAHI 2×2/20 %, chọn chỉ dựa trên VAL.

**H7. Vì sao SAHI không phải là "biến đổi cái có sẵn" hời hợt?**
- Nhóm không gọi thư viện mà tự cài lại và chỉnh hai điểm: (a) lọc box chạm mép trong, (b) cắt top-K sau khi gộp để chấm đúng giao thức.
- Việc chọn SAHI được *suy ra* từ phân tích lỗi (D0 + 5 kết quả âm) chứ không chọn ngẫu nhiên; đồng thời phát hiện vấn đề giao thức maxDets.
- Hạn chế được phân tích bằng cơ chế (box cụt, IoU thấp), có hướng sửa cụ thể.

**H8. Nhóm có thử sửa việc APl giảm khi cắt lát không?**
- Có (E015): gộp theo kích thước, nghĩa là box ≥ 32 px lấy từ lượt toàn ảnh, box nhỏ lấy từ lát.
- Trên VAL (A1-1), APl hồi phục +2,7 mà APs giữ nguyên. Nhưng 5/6 mô hình giảm nhẹ mAP, và trên test-dev cả 6 giảm 0,7–1,0 mAP ⇒ không chấp nhận.
- Lý do: trên test-dev, cắt lát còn *tăng* APm (27,6 → 28,3) vì ảnh bay cao hơn và vật nhỏ hơn. Ngưỡng cứng theo pixel đã vứt bỏ đúng các box vừa có ích.
- Bài học: ranh giới nơi cắt lát có lợi phụ thuộc độ cao bay. Hướng đúng là ngưỡng thích nghi theo ảnh, hoặc gộp mềm (NMM/WBF).

**H9. Vì sao không chọn T = 64 dù nó có mAP VAL cao nhất?**
- T = 32 được ghi là cấu hình chính *trước* khi chạy; T = 64 và 96 chỉ để xem độ nhạy. Chọn T sau khi xem số VAL là dò tham số trên tập đánh giá, khiến số báo cáo bị lạc quan.
- Test-dev cho thấy mọi ngưỡng cứng đều có vấn đề, nên việc giữ kỷ luật này là đúng.

**H10. Phóng to hơn nữa (lưới 3×3) có tốt hơn không?**
- Không. E016 trên VAL (A1-1): APs 15,4 (2×2) → 12,3 (3×3), mAP 22,5 → 19,6, cả hai seed. Đã kiểm tra cửa sổ và số lượt chạy để loại trừ lỗi code.
- Đường cong theo hệ số phóng: 1× cho APs 13,1, ~1,8× cho 15,4, ~2,6× cho 12,3. Có điểm tối ưu.
- Giả thuyết: detector chỉ học ở thang ~1×. Phóng 2,6× làm vật quá to, mờ và mất ngữ cảnh so với lúc train, nên recall vật nhỏ còn giảm (ARs 24,3 → 21,4). Muốn phóng mạnh phải train trên lát cùng thang đo.

**H11. Fine-tune trên ảnh lát (E017) tách tác dụng của lát khỏi "học thêm vòng" thế nào, và kết quả test-dev ra sao?**
- Nhóm chạy hai nhánh cùng khởi điểm `A1-1` (2 seed `k09` & `k13`), cùng fine-tune 4.854 vòng, cùng lịch học: `SF_T` thêm ~6.198 lát 2×2/20 % (`TILES`), còn đối chứng `SF_C` không có lát.
- Trên VAL `@100` (TB 2 seed), `SF_C` cắt lát đạt `23,85 / 16,65`; `SF_T` cắt lát đạt **`25,82 / 18,27`** — tăng ròng **`+1,97 mAP / +1,62 APs`** (> 3× ngưỡng +0,5), đồng thời gỡ tụt `APm`/`APl` (`APm 35,6`, `APl 40,6`) và giảm `19,5 %` FP trên 11 ảnh demo (`1.711 → 1.378`).
- Trên `test-dev @100` (chạy 1 lần cho cả 4 checkpoint), TB 2 seed `SF_T` đạt **`21,24 mAP / 12,69 APs`** vs `SF_C` `20,07 / 12,29` (**`+1,17 mAP / +0,40 APs / +1,76 APm / +4,57 APl`**; tổng cộng **`+3,75 mAP / +4,25 APs`** so với `C0` toàn ảnh).

**H12. Vì sao nhóm dùng `NMS 0,6 + lọc mép trong` thay cho `GreedyNMM` mặc định của SAHI hay `WBF`? (E019)**
- Nhóm đo ablation đủ 2 seed trên `SF_T` (VAL `@100`, `K27`):
  - **Tắt `keep_mask_internal_edge`** làm tụt đều cả 2 seed **`−0,46 mAP / −0,30 APs`** (`25,82 → 25,36`), chứng minh bộ lọc mép trong tự thiết kế chặn box cụt dọc 4 đường cắt nội bộ có ích rõ rệt (> 2× nhiễu seed).
  - **SAHI `GreedyNMM` (union box)** tụt nặng **`−3,10 mAP / −1,90 APs`** (`25,82 → 22,72`), riêng `AP75` sụt tới **`−4,95` điểm** (`27,17 → 22,22`), vì phép lấy hộp bao ngoài làm phình box khi hai dự đoán vùng chồng lấn hơi lệch hoặc vật xếp sát nhau trong cảnh UAV dày đặc.
  - **`WBF`** chỉ nhỉnh `+0,09 mAP` (`25,91`) và `APs` không nhất quán 2 seed (`−0,04` / `+0,18`), không đạt ngưỡng đăng ký trước `+0,3` ⇒ giữ `NMS 0,6 + lọc mép 2 px`.

**H13. Biến đổi riêng của TV1 trên SAHI-SF (`SAGE-SF`, `DENS-SF` và ablation nhãn biên `SF_NAIVE`, E018 & E020) cho thấy điều gì trên cả 2 seed?**
- **Chọn lát không đồng đều có khám phá `ρ=0,25` thắng SAHI-SF ngẫu nhiên trên cả 2 seed (VAL `@100` sliced):** `SF_T` (ngẫu nhiên) đạt `25,82 / 18,27`; **`SAGE_SF` (①+③)** đạt **`26,26 / 18,87`** (`+0,44 mAP / +0,61 APs`); **`DENS_SF` (mật độ thuần)** đạt **`26,29 / 18,90`** (`+0,47 mAP / +0,63 APs`) — cùng 4.854 vòng và cùng thời gian train (~2.830 s), nhờ loại ~273 lát rỗng và tăng `+65 %` lượng box dương (`+86–93 %` vật tiny `< 16 px`).
- **Vì sao `SAGE_SF` và `DENS_SF` ngang nhau (`26,26` vs `26,29`)?** Vì trong lưới 2×2 chỉ có 4 góc/ảnh nên góc đông nhất và góc có điểm ①+③ cao nhất trùng nhau tới **87,2 %** số ảnh. Quy luật này khớp hoàn toàn với vòng Copy-Paste 1× (`A1-1 ≈ A1-3 > R1`): chọn vùng theo mật độ là động lực chính, nên theo *Occam's razor*, `DENS_SF` tinh giản hơn (không cần bảng lỗi phụ `R0_fit`) mà đạt cùng hiệu năng đỉnh.
- **Nhãn biên `iscrowd` bị bác trên cả 2 seed VAL (`SF_NAIVE > SF_T`), nhưng không cộng dồn khi ghép vào `DENS_SF`:** `SF_NAIVE` (`min_vis=0,1`) đạt TB VAL `26,18 / 18,63` (`+0,36 / +0,37`) vì `keep_mask_internal_edge` (E019a, `+0,46 mAP`) đã chặn mọi box cụt lúc suy luận, tuy nhiên trên `test-dev`, `SF_NAIVE` tụt `APl` (`35,26` vs `37,55` của `DENS_SF`).

**H14. Vì sao `DENS_NAIVE` (E021) bão hòa, và vì sao chênh lệch `DENS_SF` vs `SF_T` trên `test-dev` nhỏ hơn trên VAL?**
- **Về bão hòa E021 (`DENS_NAIVE` TB VAL `26,23 / 18,83` vs `DENS_SF` `26,29 / 18,90`):** ở chọn lát ngẫu nhiên (`SF_T → SF_NAIVE`), box bị cắt chiếm `7,1 %` nên giữ chúng tăng `+5,8 %` lượng giám sát (`116,9k → 123,7k`). Còn ở `DENS_SF`, lượng box dương vốn đã đạt `193,2k` (`+65 %`) và box cắt chỉ còn `4,2 %`, nên thêm `~6k` mảnh cắt không tạo tín hiệu mới (bão hòa) ⇒ nhóm khóa thí nghiệm tại `DENS_SF` theo đúng tiêu chí đăng ký trước.
- **Về VAL vs `test-dev`:** trên VAL, `DENS_SF` vượt `SF_T` tới `+0,47 mAP / +0,63 APs`; trên `test-dev`, chênh mAP/APs hẹp hơn (`+0,07 / +0,11`, `21,31 / 12,80` vs `21,24 / 12,69`) nhưng **`APl` vẫn tăng mạnh `+1,62`** (`35,93 → 37,55`). Nguyên nhân khớp thống kê D0: VAL đông vật (`70,7` vật/ảnh) gần với lát dày đặc mà `DENS_SF` ưu tiên hơn `test-dev` (`46,6` vật/ảnh, bay cao hơn, 13 % vật `< 8 px`). Tính tổng thể so với `C0`, `DENS_SF` vẫn đạt mức tăng mạnh nhất trên cả 2 tập (`+4,91 / +6,38` VAL; `+3,82 / +4,36` test-dev).

## I. Độ đo và tính chặt chẽ của kết luận

**I1. AP của COCO được tính thế nào?**
- Với mỗi lớp và mỗi ngưỡng IoU, sắp xếp dự đoán theo điểm rồi ghép tham lam với GT (mỗi GT ghép tối đa một lần). Từ đó dựng đường precision–recall, làm đơn điệu precision, rồi lấy trung bình tại 101 mức recall 0; 0,01; …; 1.
- mAP là trung bình theo 10 lớp và 10 ngưỡng IoU 0,50:0,05:0,95. AP50 chỉ dùng IoU 0,5.
- APs, APm, APl chỉ xét GT trong dải diện tích tương ứng: < 32², 32²–96², > 96².

**I2. Vì sao báo cả mAP và AP50?**
- AP50 đo "có tìm thấy vật không". mAP thưởng thêm cho định vị chính xác.
- Với vật nhỏ, lệch 2 px đã làm IoU tụt mạnh, nên khoảng cách giữa AP50 và mAP cho biết lỗi chủ yếu là bỏ sót hay định vị.
- Trong E014, cắt lát tăng AP50 nhiều hơn AP75 (36,5 → 37,5 so với 22,6 → 23,2), tức tăng chủ yếu nhờ tìm thêm vật.

**I3. Kết quả có ý nghĩa thống kê không, khi chỉ có 2 seed?**
- 2 seed không đủ cho kiểm định chính thức. Nhóm dùng quy tắc thận trọng: chênh lệch phải lớn hơn hẳn nhiễu seed đo được (~0,2) và cùng chiều ở cả hai seed.
- Cắt lát +2,3 APs (> 10 lần nhiễu) và tăng ở 6/6 mô hình, nên đáng tin.
- Các chênh ≤ 0,3 giữa các cách chọn vùng (①, ③, A1-1) được ghi là "không phân biệt được", không tuyên bố thắng.

**I4. Vì sao kết quả test-dev thấp hơn VAL nhiều (≈ 4 mAP)?**
- Test-dev khác phân bố: nhiều vật < 8 px hơn (13,0 % so với 6,0 %), ít vật/ảnh hơn và độ cao bay khác (D0).
- Đây là lý do nhóm chỉ chọn trên VAL và chạy test-dev một lần: kết quả test-dev phản ánh khả năng tổng quát sang phân bố khác.
- E015 cho thấy một thay đổi tốt trên VAL có thể hại trên test-dev.
