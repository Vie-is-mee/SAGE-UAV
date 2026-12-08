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
- FRE-DP (UAVGen mục 3.3, Eq. 10–11): K-means trên tâm các hộp → với mỗi tâm cụm $m_k$, chọn cửa sổ cố định cỡ **chứa $m_k$** và **chứa trọn vẹn nhiều hộp nhất**. Mỗi vật có giá trị như nhau (= 1).
- **A1-1 của nhóm (mốc "mật độ") không phải FRE-DP nguyên bản**, chỉ giữ ý chính "đếm số hộp nằm trọn trong cửa sổ cố định 256×256" (`src/region_scfrs.py`, `region_gain` nhánh `density`). Khác ở 3 điểm:
  1. ứng viên là lưới bước 128 px + cửa sổ đặt tâm tại từng vật (`make_candidates`), **không dùng K-means**;
  2. chọn bằng tham lam toàn cục có **phủ**: vật đã nằm trong vùng chọn trước thì không được đếm lại, nên vùng sau tự né vùng trước (FRE-DP chọn độc lập mỗi cụm);
  3. ngân sách tổng 750 ảnh mosaic × 15 vùng, tối đa 4 vùng/ảnh (FRE-DP: K vùng/ảnh, bài không cho K).
  Vì vậy trong báo cáo gọi là "**chọn theo mật độ (ý tưởng FRE-DP)**", không gọi là tái lập FRE-DP.
- ① cho mỗi vật một trọng số theo độ nhỏ liên tục T(a), độ hiếm lớp R(c) và lề ngữ cảnh ctx.
- ① cộng thưởng cho lớp mới xuất hiện, phạt vùng trùng vùng đã chọn và phạt vùng cắt ngang khung (cut). Khung bị cắt sẽ thành nhãn hỏng khi crop.
- Ablation tách từng phần: A1-1 (mật độ), A1-2 (+ độ nhỏ) và A1-3 (đầy đủ).

**C2. Vì sao dùng thuật toán tham lam? Có bảo đảm gì không?**
- Hàm f(S) = Σ trọng số các vật được phủ (đếm mỗi vật một lần) cộng số lớp được phủ là hàm phủ có trọng số, nên **monotone submodular**: thêm vùng vào tập lớn hơn thì lợi ích biên không tăng.
- Với **chỉ** ràng buộc số phần tử K, tham lam đạt ≥ (1 − 1/e) ≈ 63% giá trị tối ưu (Nemhauser, Wolsey, Fisher 1978).
- **Nói chính xác:** code còn có trần 4 vùng/ảnh (`max_per_image`). Ngân sách tổng + trần theo ảnh là một matroid (laminar); khi đó tham lam chỉ bảo đảm **≥ 1/2** (Fisher, Nemhauser, Wolsey 1978, phần II).
- Bảo đảm chỉ đúng cho A1-1 (mật độ) và A1-2 (+ độ nhỏ) vì đó là hàm phủ có trọng số. Ở A1-3, `ctx(i,r)` phụ thuộc vùng phủ và hai số hạng phạt overlap/cut làm mất tính submodular → tham lam là heuristic. Đó là đánh đổi có chủ ý và được đo riêng bằng ablation (A1-2 vs A1-3).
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

**F2. ① SC-FRS có hơn chọn theo mật độ (A1-1, ý tưởng FRE-DP) không?**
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
- UAVGen chưa công bố mã/trọng số/dữ liệu sinh; bản thân bài train FLUX.1-dev + ControlNet trên GPU A800 — vượt ngân sách T4 16 GB và 30 giờ GPU/tuần. (Không nêu số tham số FLUX vì bài UAVGen không ghi.)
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
- Hướng sửa: chỉ nhận box từ lát cho vật nhỏ (gộp theo kích thước), hoặc dùng NMM (gộp box thay vì xoá) như mặc định thư viện sahi. Chưa làm, ghi là hạn chế.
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
- Lý do: trên test-dev, cắt lát còn *tăng* APm (27,6 → 28,3) vì test-dev có nhiều vật rất nhỏ hơn (13,0 % < 8 px so với 6,0 %). Ngưỡng cứng theo pixel đã vứt bỏ đúng các box vừa có ích.
- Bài học: ranh giới nơi cắt lát có lợi phụ thuộc phân bố kích thước vật của tập. Hướng đúng là ngưỡng thích nghi theo ảnh, hoặc gộp mềm (NMM/WBF).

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

**H12. Vì sao nhóm dùng `NMS 0,6 + lọc mép trong` thay cho `GreedyNMM` (mặc định thư viện sahi; bài SAHI gộp bằng NMS) hay `WBF`? (E019)**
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
- **Về VAL vs `test-dev`:** trên VAL, `DENS_SF` vượt `SF_T` tới `+0,47 mAP / +0,63 APs`; trên `test-dev`, chênh mAP/APs hẹp hơn (`+0,07 / +0,11`, `21,31 / 12,80` vs `21,24 / 12,69`) nhưng **`APl` vẫn tăng mạnh `+1,62`** (`35,93 → 37,55`). Nguyên nhân khớp thống kê D0: VAL đông vật (`70,7` vật/ảnh) gần với lát dày đặc mà `DENS_SF` ưu tiên hơn `test-dev` (`46,6` vật/ảnh, 13 % vật `< 8 px`). Tính tổng thể so với `C0`, `DENS_SF` vẫn đạt mức tăng mạnh nhất trên cả 2 tập (`+4,91 / +6,38` VAL; `+3,82 / +4,36` test-dev).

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
- Test-dev khác phân bố: nhiều vật < 8 px hơn (13,0 % so với 6,0 %), ít vật/ảnh hơn (D0). VisDrone không công bố độ cao bay nên nhóm không kết luận về độ cao.
- Đây là lý do nhóm chỉ chọn trên VAL và chạy test-dev một lần: kết quả test-dev phản ánh khả năng tổng quát sang phân bố khác.
- E015 cho thấy một thay đổi tốt trên VAL có thể hại trên test-dev.


## J. Cải tiến ② (Hiệu chỉnh nhãn), ④ (Lịch phối trộn) của TV2 & Tích hợp TV1 + TV2

**J1. Vì sao B1-v1 của TV2 loại sạch 750/750 ảnh mosaic khi chạy thực tế trên VisDrone?**
- Do ba nguyên nhân cấu trúc chồng lên nhau: (1) mỗi mosaic `R1` chứa trung bình `135,9` vật thể dương (`101.956` hộp/750 ảnh), nhưng detector giáo viên GFL mặc định chỉ xuất tối đa `top-100` dự đoán/ảnh (`75.000` hộp); (2) ở ngưỡng tin cậy `min_conf = 0,7`, chỉ còn `24,5` dự đoán/ảnh đạt ngưỡng (`18.386` hộp), khiến `87.249` hộp GT không có dự đoán khớp và bị đưa vào `REVIEW`; (3) luật loại nguyên ảnh (`n_review == 0`) khiến chỉ cần 1 hộp chưa khớp là loại cả ảnh.
- Nhóm đã chạy thêm phép quét độ nhạy hạ `min_conf` xuống `0,5` và `0,3`: vẫn `0/750` ảnh đạt `n_review == 0`, và ngưỡng chất lượng cũ `q ≥ 0,65` chỉ có `0–1/750` ảnh đạt — chứng minh lỗi nằm ở thiết kế luật loại nguyên ảnh, không phải do chọn sai một ngưỡng.

**J2. Cổng ổn định lật ngang (flip-stability) trong ② có chứng cứ định lượng thật nào không, hay chỉ là lý thuyết?**
- Có bằng chứng định lượng rõ rệt trên 750 mosaic thật (`tv3ddd`): chế độ `scale_only` (chưa bật lọc lật) chấp nhận `8.558` hộp `ADJUST` với dịch chuyển tâm cực biên tới `78,7 px` (nhiều ca dịch nhầm sang vật bên cạnh).
- Khi bật cổng ổn định lật (`full`: `6.874` hộp `ADJUST`), hệ thống chặn được `2.228` dự đoán không ổn định sau lật, cắt một nửa các ca chỉnh nhiễu trên vật siêu nhỏ `tiny` (`218 → 107`, `−50,9 %`) và giảm lệch cực biên hơn một nửa (`78,7 px → 37,6 px`).

**J3. B1-v2 sửa nhãn kiểu gì để tránh lỗi 0/750 ảnh, và kết quả GPU thật ra sao?**
- `B1-v2` giữ nguyên đủ `750` ảnh, toàn bộ `101.956` hộp dương và `35.712` hộp `crowd`, **không tự thêm hộp giả và không xóa hộp chưa xác nhận**, chỉ cập nhật tọa độ hình học cho đúng các hộp `ADJUST` đã qua kiểm định (`6.874` hộp ở `full`, `8.508` hộp ở `lr_proxy`).
- Trên cùng lịch `fixed` 30% và cùng seed 2026 (`E023`, VAL full `@100`), so với `original` (`K34`: `18,98 mAP / 11,38 APs / 19,26 AP75 / 30,06 APl`):
  - **`B1-v2 full` (`K38`):** **`19,23 mAP (+0,25) / 11,87 APs (+0,49★) / 19,72 AP75 (+0,46★) / 31,24 APl (+1,18★)`** — tăng đồng loạt cả 6/6 chỉ số COCO!
  - **`B1-v2 lr_proxy` (`K39`):** **`19,35 mAP (+0,37★) / 11,71 APs (+0,33) / 19,60 AP75`**, và `sliced 2×2` đạt `19,70 / 13,54`.
- Kết luận trung thực về đánh đổi *precision vs coverage*: `full` thắng về định vị chặt (`AP75`) và vật nhỏ (`APs` trên ảnh đầy đủ), còn `lr_proxy` nhỉnh nhẹ `mAP` tổng (`+0,12`, trong nhiễu 1 seed) do chỉnh nhiều hơn `1.634` hộp.

**J4. Vì sao `quality_only` và `full` của B2-v1 sụp đổ tới `−2,13` đến `−2,20 mAP` trên GPU thật (`E022`)?**
- Có hai cơ chế cộng hưởng đã được kiểm toán phát hiện trước cả khi chạy GPU:
  1. **Thiên lệch chọn mẫu ngược:** `label_quality = n_accept / (n_accept + n_review)` chia cho tổng số vật thể trong ảnh, trong khi giáo viên bị trần `top-100`. Ảnh ít vật và vật to tự động đạt `q` cao: nhóm **Top-25% (`188` ảnh, `q ≥ 0,480`)** chỉ có trung bình `108,3` vật/ảnh (`67,8%` vật nhỏ), trong khi **Bottom-75% bị loại (`562` ảnh)** giàu vật nhỏ hơn hẳn (`145,2` vật/ảnh, `78,7%` vật nhỏ)!
  2. **Lặp quá mức 4×:** Giữ nguyên ngân sách `23.299` lượt ảnh sinh nhưng chỉ rút từ `188` ảnh khiến mỗi mosaic bị lặp tới `91–160` lần (so với `16–51` lần ở `750` ảnh), gây quá khớp nặng (`APs` tụt `11,38 → 9,68 / 9,46`).

**J5. Vì sao `curriculum_only` (lịch lều) ở B2-v1 vẫn kém `fixed` (`18,37` vs `18,98`) nhưng nhóm lại nói nó gợi ý ra thiết kế `B2-v2`?**
- Nhìn sâu vào bảng phân rã theo kích thước của `E022`: ở giữa kỳ (ep 6–8, ngay trước khi hạ `LR ×0,1`), lịch lều đẩy tỷ lệ mosaic lên tới `46,7%`, làm `mAP` giảm `−0,61`; **nhưng** ở cuối kỳ (ep 11–12), việc hạ tỷ lệ mosaic xuống `13,3%` **đều đặn phục hồi `APl`** trên cả hai cặp có kiểm soát: `+0,88 APl` (`curriculum` `30,94` vs `fixed` `30,06`) và `+2,45 APl` (`full` `30,71` vs `quality_only` `28,26`).
- Cộng thêm thực tế tỷ lệ `30%` cắt mất `30%` lượt học ảnh thật so với `R0_fit` (`19,80`), nhóm rút ra ngay thiết kế **`B2-v2 cooloff`**: bỏ lọc Top-25% bị thiên lệch, hạ ngân sách về `12%` với lấy mẫu ảnh thật cân bằng không hoàn lại, và dùng lịch hạ nhiệt đơn điệu (`18%` mosaic ở ep 1–8 khi LR cao → **`0%` mosaic / 100% ảnh thật sạch** ở ep 9–12 sau khi hạ LR).

**J6. Khi kết hợp ② `B1-v2 full` + ④ `B2-v2 cooloff` thành `TV2_COMB_B` (`K41`), kết quả có vượt mốc thuần ảnh thật `R0_fit` không?**
- **Có — vượt đồng thời cả 6 / 6 chỉ số COCO** trên cùng tập `TRAIN-FIT` (5.474 ảnh, 9.708 vòng):
  - `R0_fit` thuần ảnh thật: `19,80 mAP / 33,30 AP50 / 20,40 AP75 / 11,40 APs / 29,90 APm / 34,40 APl`.
  - **`TV2_COMB_B` (`K41`):** **`19,95 mAP / 33,86 AP50 / 20,44 AP75 / 11,64 APs / 30,41 APm / 34,53 APl`** (`+0,97 mAP / +4,47 APl` so với `B2-v1 fixed` `18,98 / 30,06`, và `+3,10 mAP / +1,96 APs` so với `B2-v1 quality` `16,85 / 9,68`!).
- Nhóm báo cáo trung thực biên độ vượt trên `R0_fit` là `+0,15 mAP / +0,24 APs` (mức tăng vừa phải ở 1 seed trên tập `R1` ngẫu nhiên), trong khi bước nhảy sửa lỗi từ `B2-v1 → COMB-B` đạt `+0,97..+3,10 mAP` và phục hồi hoàn toàn `APl` (`+4,47`).

**J7. Thành viên 1 và Thành viên 2 tích hợp thực sự vào chung một mô hình như thế nào?**
- Hai phần ghép nối mượt qua đúng một codebase `sage-uav` và một pipeline huấn luyện MMEngine/MMDetection (`K40`):
  1. **Giai đoạn 1 (`SAGE_INT_B2v2_A1_1`):** dùng `750` mosaic hướng mật độ `A1-1` (TV1 ①) trộn cùng `6.471` ảnh `train` bằng lịch hạ nhiệt `B2-v2 cooloff` `18% → 0%` qua `TV2ScheduleSampler` (TV2 ④) trong `9.708` vòng.
  2. **Giai đoạn 2 (`SAGE_FINAL_SF`):** khởi tạo từ trọng số Giai đoạn 1, fine-tune thêm `4.854` vòng trên lát hướng mật độ `TILES_DENS` (`ρ = 0,25`, `iscrowd 0,5`, TV1) và suy luận `sliced 2×2` (NMS `0,6` + lọc mép trong `2 px`, TV1).
- **Kết quả VAL của `SAGE_FINAL_SF` (`K40`):**
  - Toàn ảnh `full @100` (không cắt lát): `23,22 mAP / 14,11 APs / 40,87 APl` (`+1,84 mAP / +1,59 APs` so với `C0`).
  - Cắt lát `2×2 @100`: **`26,29 mAP / 42,67 AP50 / 27,92 AP75 / 18,77 APs`** (ngang đỉnh 2 seed `DENS_SF`, nhỉnh hơn về `AP75 27,92` và `APm 36,02`).
  - Cắt lát `2×2 @500` (trần 500 hộp/ảnh như bộ chấm VisDrone): `29,92 mAP / 50,93 AP50 / 22,61 APs` (`+6,86 mAP / +8,59 APs` so với `C0` `@500`) — số cao nhất đo được nhưng **1 seed**, ngang `DENS_SF` (TB 2 seed `29,66`) trong biên nhiễu.

**J8. Nếu thầy hỏi: "Cả TV1 và TV2 đều có nhiều thí nghiệm âm — vậy đồ án có bị coi là thất bại không?"**
- Hoàn toàn ngược lại: mọi kết quả âm đều được **đăng ký tiêu chí trước**, **chẩn đoán cơ chế định lượng**, và **dẫn trực tiếp đến vòng cải tiến thứ 2 thành công**:
  - TV1: ①/③ v1–v2 và NWD âm trên toàn ảnh (do nút cổ chai độ phân giải `1333×800`) ⇒ mở hướng cắt lát + fine-tune lát mật độ `DENS_SF` + lọc mép trong `2 px` ⇒ tăng **`+4,91 mAP / +6,38 APs`** trên VAL (`+3,82 / +4,36` trên `test-dev`).
  - TV2: `B1-v1` (0/750) và `B2-v1` (`16,85–18,98`) âm do luật loại nguyên ảnh, trần `top-100`, quá liều 30% và thiên lệch chọn mẫu ⇒ sửa thành **`B1-v2`** (`+0,49 APs / +0,46 AP75`) và **`B2-v2 cooloff` + `COMB-B`** (`19,95 mAP`, vượt `R0_fit` cả 6/6 chỉ số) ⇒ tích hợp **`SAGE_FINAL_SF`** đạt đỉnh **`29,92 mAP / 22,61 APs` (`@500`)**!

## K. Công bằng so sánh & đối chiếu bài báo gốc (rà soát 07/12/2026)

**K1. Baseline C0 của nhóm (21,4) thấp hơn baseline UAVGen (24,5) tới 3 điểm. Có phải nhóm train sai không?**
- Phần lớn khoảng cách là do **cách chấm**, không phải do mô hình. Nhóm cắt top-100 hộp mỗi ảnh *tính chung cho 10 lớp* rồi mới chấm.
- pycocotools (và MMDetection `CocoMetric`) áp `maxDets = 100` *cho từng lớp* trong mỗi ảnh. UAVGen cho mô hình xuất tới 3000 hộp/ảnh, nên thực tế gần như không bị cắt.
- Chấm lại đúng file dự đoán cũ của C0 theo cách của bài báo: **21,38 → 23,03 mAP** (AP50 35,8 → 39,9; APs 12,5 → 14,0). Khoảng cách còn **1,5 mAP**.
- Đã thử thêm NMS 0,5 như bài báo: thay đổi −0,1, không đáng kể. Không ảnh nào chạm trần 500 hộp (trung bình 272 hộp/ảnh), nên ở chế độ toàn ảnh trần 3000 của bài báo cũng không tạo khác biệt. E030 chạy lại trên GPU đúng NMS 0,5 + trần 3000 hộp/ảnh: C0 toàn ảnh **23,04 / APs 14,02** (khớp). Chế độ cắt lát thì khác: 453–523/548 ảnh vượt 500 hộp, nên số cắt lát đúng giao thức lấy ở `reports/group/E030_UAVGEN_COST_COMPARE.md`.
- Phần còn lại nằm ở phía train. Nhóm đã kiểm nghi vấn learning rate (bài báo 0,005 @ batch 16, nhóm 0,005 @ batch 8, gấp đôi tính trên mỗi ảnh): chạy lại C0 với đúng LR mỗi ảnh của bài báo (`C0_PLR`, E029) cho **21,11**, tức còn **giảm 1,93** [KTC 95 % −2,21; −1,67]. LR không phải nguyên nhân.
- Seed thứ hai của C0 cho 23,09 (lệch 0,06 so với seed đầu), nên baseline nhóm ổn định ở **23,06**. Nhóm thừa nhận **chưa tái lập được 24,5**; ứng viên chưa kiểm: batch 16 trên 8 GPU, cách xử lý vùng ignore/crowd, và tập chấm của bài (1.580 ảnh, trùng số ảnh test-challenge).

**K1b. Nhóm có thử làm "UAVGen" trong cùng điều kiện không? Kết quả thế nào?**
- Có, ở dạng "UAVGen-lite" (`LITE_DENS`, E028/E029): giữ ý tưởng *phóng to vùng trọng tâm dày vật* của FRE-DP nhưng thay ảnh sinh bằng FLUX bằng lát cắt từ ảnh thật; train từ đầu, cùng 9.708 vòng, cùng một lượt suy luận như bài báo.
- Kết quả VAL (giao thức bài báo): **23,41 mAP**, +0,35 so với trung bình 2 seed C0 (bootstrap +0,38 [0,08; 0,65]); APs chỉ +0,15 (KTC chứa 0). Tiêu chí đăng ký trước là ≥ +1,0 mới coi là ngang UAVGen, < +0,5 là âm ⇒ **kết quả âm**. Test-dev: +0,11 [−0,10; 0,30].
- Quan sát hậu kiểm (không phải tiêu chí): cùng mô hình đó suy luận cắt lát 2×2 đạt 28,00, hơn C0 cắt lát **+2,80** [2,44; 3,18]. Nghĩa là dữ liệu lát chỉ có ích khi thang đo lúc suy luận khớp lúc train. Đổi lại tốn 5 lượt suy luận, nên không so được với Bảng 1 của bài báo.

**K2. Vậy "+4,91 mAP so với C0" có phải là thành quả phương pháp của em không?**
- Không phải toàn bộ. Đó là mức tăng của **cả hệ thống**, tách thành 5 bước (VAL, @100):
  - C0 → A1-1 (mosaic theo mật độ, ý tưởng FRE-DP của UAVGen): **+0,31**;
  - → cắt lát khi suy luận (SAHI): **+0,80**;
  - → train thêm 4.854 vòng (đối chứng SF_C): **+1,36**;
  - → fine-tune trên lát ngẫu nhiên (SAHI-SF): **+1,97**;
  - → chọn lát theo mật độ (TV1): **+0,47**.
- Phần em tự thiết kế đo được là +0,47 (chọn lát) và +0,46 (lọc mép, đo trên SF_T). Trên test-dev, phần chọn lát chỉ còn +0,07.
- Hệ thống chốt cũng tốn hơn C0: 1,5× số bước train và khoảng 2× thời gian suy luận.

**K3. Hai cải tiến ① và ③ trong đề cương có tốt hơn cái có sẵn không?**
- **Không.** Ở cùng ngân sách, cả hai ngang cách chọn theo mật độ (A1-1, theo ý tưởng FRE-DP của UAVGen): A1-3 21,70 và COMB-A 21,77 so với A1-1 21,79 / 21,59 (2 seed).
- Mật độ thì thắng ngẫu nhiên (A1-1 > R1).
- Giải thích: thêm *số lượng* vật nhỏ không bù được việc *mỗi vật quá ít pixel* ở tầng P3 (stride 8). Kết quả âm này là lý do nhóm chuyển sang phóng ảnh bằng cắt lát.

**K4. Em có tái lập được UAVGen không?**
- **Bộ sinh VPC-DM thì không.** Tác giả chưa công bố mã và dữ liệu sinh (repo GitHub `Sirius-Li/UAVGen` mới có README). Mô hình dựa trên FLUX.1-dev, train trên 1 GPU A800 (mục 4.1 ghi 60K bước, Phụ lục A.1 ghi 30k).
- **Phần tái lập được:**
  1. Giao thức detector và giao thức chấm (K1);
  2. Bước chọn vùng FRE-DP, dùng bộ sinh Copy-Paste thay thế;
  3. Đặt kết quả của nhóm cạnh Bảng 1 của bài báo, so **mức tăng tương đối** dưới cùng giao thức.
- Trong Bảng 1 của chính bài báo, CopyPaste làm *giảm* 0,9 mAP so với ảnh thật. Với Copy-Paste chọn vùng ngẫu nhiên (R1), nhóm đo được −0,01; chọn theo mật độ (A1-1) thì +0,42 (TB 2 seed), ngang mức AeroGen (+0,4) nhưng thấp hơn UAVGen (+1,4).

**K5. Chênh lệch nhỏ như +0,47 có ý nghĩa thống kê không?**
- Nhóm dùng hai lớp kiểm tra:
  1. Lặp 2 seed huấn luyện;
  2. Bootstrap ghép cặp theo ảnh (1.000 lần lấy mẫu lại tập đánh giá, cùng tập ảnh cho cả hai mô hình) để lấy khoảng tin cậy 95 %.
- Bootstrap chỉ đo sai số do chọn ảnh, không đo dao động do seed. Vì thế một chênh lệch chỉ được coi là thật khi khoảng tin cậy không chứa 0 **và** cùng chiều ở cả 2 seed. Kết quả cụ thể ở mục 4.5-C của báo cáo.

**K6. So sánh GreedyNMM trong E019 có công bằng với SAHI không?**
- Chưa hoàn toàn. Nhóm cài lại GreedyNMM theo đúng ngữ nghĩa (gộp thành hộp bao ngoài) nhưng dùng IoU ≥ 0,6; SAHI mặc định dùng IOS ≥ 0,5. Kết luận chỉ áp dụng cho bản cài lại.
- Lọc box chạm đường cắt nội bộ là thủ thuật khá phổ biến khi suy luận ảnh lớn theo ô. Nhóm không nhận là phát minh; đóng góp là cài đặt và đo tác dụng (+0,46 mAP, 2 seed).

## L. Câu hỏi kiến thức nền — đã đối chiếu nguồn gốc (07/12/2026)

> Mỗi câu ghi nguồn. Không nói gì vượt ra ngoài nguồn ghi ở đây.

**L1. VPC-DM của UAVGen hoạt động thế nào?** *(UAVGen mục 3.2, Eq. 3–9, Phụ lục A.1)*
- Chọn "nguyên mẫu thị giác" (visual prototype) cho mỗi lớp theo 2 tiêu chí: detector huấn luyện sẵn (Faster R-CNN) phát hiện đúng (IoU với nhãn ≥ ngưỡng, điểm ≥ phân vị α của lớp), rồi giữ mẫu có latent VAE gần tâm lớp.
- Điều kiện đa nguồn: dán nguyên mẫu đúng vị trí hộp lên nền trống → VAE → gộp bằng 3D conv; text toàn cảnh + text từng vật nối Fourier embedding vị trí → MLP → gated attention (ý tưởng từ GLIGEN). Bơm qua ControlNet; loss khuếch tán tăng trọng số vùng vật (w = 2).
- Nền FLUX.1-dev đóng băng, chỉ train ControlNet + bộ mã hóa bố cục; Adam lr 1e-5, batch 8, 512×512, 1 GPU A800. Mục 4.1 ghi 60K vòng, Phụ lục A.1 ghi 30k bước.

**L2. FRE-DP và Label Refinement làm gì?** *(UAVGen mục 3.3, Eq. 10–16; Table 3–4)*
- FRE-DP: K-means trên tâm hộp → mỗi tâm cụm chọn cửa sổ cố định cỡ chứa tâm đó và chứa trọn nhiều hộp nhất; sinh trên vùng rồi ghép lại ảnh gốc. Vùng 256 tốt nhất (25,9 > 25,6 > 25,3).
- LR: chạy detector trên ảnh sinh, ghép IoU với nhãn bố cục; bỏ nhãn "sinh thiếu", thêm hộp "sinh thừa" điểm cao, thay hộp lệch bằng hộp dò điểm cao (ngưỡng theo phân vị α, β, γ từng lớp).
- Table 3: chỉ thêm ảnh sinh (chưa có thành phần nào) 23,8 < baseline 24,5; đủ VPC-DM 25,2; đủ cả FRE-DP 25,9.

**L3. "pycocotools cắt 100 hộp mỗi ảnh" đúng không?** *(`pycocotools/cocoeval.py`, hàm `evaluateImg(imgId, catId, aRng, maxDet)`)*
- Không. `maxDets` áp cho **mỗi (ảnh, lớp)**. Bảng chính của nhóm cắt 100 hộp/ảnh **gộp mọi lớp** (như `max_per_img=100` của MMDetection) — đó là nguồn của chênh `21,38` vs `23,03` (E027).
- Bộ chấm chính thức VisDrone (MATLAB, `utils/calcAccuracy.m`) lấy 500 dòng đầu mỗi ảnh gộp lớp, nội suy kiểu VOC, không có APs/APm/APl. `@500` của nhóm chỉ cùng **trần** 500 hộp/ảnh, không phải cùng bộ chấm.

**L4. ResNet ra đời để chữa vanishing gradient?** *(He et al., CVPR 2016, mục 1 và 4.1)*
- Không nên nói vậy. Bài nói về *degradation*: mạng thường sâu hơn có **sai số huấn luyện** cao hơn; tác giả viết khó khăn này "unlikely to be caused by vanishing gradients" vì đã có BatchNorm. Residual giúp tối ưu dễ hơn (học phần dư gần 0).

**L5. Tham lam của ① có bảo đảm (1 − 1/e) không?** *(Nemhauser–Wolsey–Fisher 1978; Fisher–Nemhauser–Wolsey 1978 phần II; `src/region_scfrs.py`)*
- (1 − 1/e) chỉ đúng khi chỉ giới hạn tổng số vùng. Code có thêm trần 4 vùng/ảnh → ràng buộc matroid (laminar) → bảo đảm ≥ 1/2. Chỉ áp dụng cho biến thể mật độ/độ nhỏ/err (hàm phủ có trọng số); A1-3 có ctx phụ thuộc vùng + hai phạt nên là heuristic.

**L6. VAL có bị rò rỉ từ train không?** *(đếm từ tên file, `d0_stats.json`)*
- Tập chính thức của VisDrone: train và val **trùng 24 mã chuỗi video** (7 chữ số đầu tên file); train và test-dev trùng 0. Đây là đặc điểm của benchmark, ảnh hưởng mọi phương pháp như nhau. Phần nhóm tự chia FIT/MONITOR trùng 0 chuỗi.
- Vì vậy test-dev (chấm 1 lần) là bằng chứng tổng quát hóa sạch hơn VAL.

**L7. Vùng ignore của VisDrone được chấm thế nào?** *(`src/visdrone.py`; `cocoeval.py`)*
- Lớp 0 (ignored regions) và 11 (others) → hộp `iscrowd=1`, **nhân cho cả 10 lớp** (test-dev: 2.445 vùng × 10 = 24.450 hộp). Dự đoán rơi vào đó bị bỏ qua, không thành FP. Với crowd, pycocotools tính giao / diện tích **hộp dự đoán**.

**L8. Bài SAHI và thư viện sahi khác nhau chỗ nào?** *(Akyon et al., ICIP 2022, mục 3–4; `sahi/predict.py` bản 0.14.2)*
- Bài: gộp kết quả lát bằng **NMS** (T_m = 0,5); SF dùng patch cỡ ngẫu nhiên 480–640 px (VisDrone) + ảnh gốc; số liệu là **AP50**, test-dev, maxDets 500.
- Thư viện: mặc định `postprocess_type="GREEDYNMM"`, so khớp `IOS`, ngưỡng 0,5; hộp gộp là hộp hợp (`get_merged_bbox`).

**L9. NWD có giúp detector của nhóm không, và bài NWD nói gì?** *(Wang et al. 2021, Table 4; E013)*
- Bài NWD trên AI-TOD: Faster R-CNN +6,7 AP nhưng **ATSS chỉ +0,7**. GFL dùng ATSS để gán mẫu; E013 của nhóm cũng không thấy lợi (APs −0,1). Hai kết quả cùng chiều.

**L10. FCOS tính điểm lúc suy luận thế nào?** *(Tian et al., ICCV 2019, mục 3.3)*
- Điểm xếp hạng = điểm phân loại × centerness. Căn bậc hai nằm trong **định nghĩa đích** centerness = sqrt(min(l,r)/max(l,r) · min(t,b)/max(t,b)).

**L11. Faster R-CNN dùng RoIAlign?** *(Ren et al., NeurIPS 2015)*
- Bài gốc dùng **RoI pooling** và 300 đề xuất/ảnh khi kiểm thử. RoIAlign là của Mask R-CNN (2017); MMDetection hiện dùng RoIAlign.
