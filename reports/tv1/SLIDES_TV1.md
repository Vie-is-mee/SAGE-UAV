# Nội dung slide phần TV1 (6 slide, ~6 phút)

*Dùng để ghép vào bộ slide chung 14–16 trang. Mỗi slide gồm: chữ trên slide (giữ ngắn), hình, lời nói (~1 phút), nguồn ghi ở chân slide. Mọi số là số nhóm tự đo; số bài báo chỉ để tham chiếu.*

---

## Slide T1 — Vì sao vật nhỏ là nút thắt của ảnh UAV

**Trên slide**
- VisDrone2019-DET: 10 lớp, trung bình 70,7 vật/ảnh (VAL)
- 60–68 % vật có √diện tích < 32 px; test-dev có 13 % vật < 8 px (VAL 6 %)
- Baseline nhóm tự train (GFL-R50-FPN): mAP 21,4 nhưng **APs chỉ 12,5**

**Hình:** `figs/d0_size_bins.png` (histogram √diện tích theo tập).

**Lời nói.** UAV dùng cho cứu hộ, giao thông, giám sát, nhưng camera bay cao nên phần lớn vật chỉ vài chục pixel. Bảng thống kê D0 nhóm tự tính cho thấy hơn 60 % vật là "nhỏ" theo chuẩn COCO, và test-dev còn khó hơn VAL vì tỉ lệ vật dưới 8 px gấp đôi. Baseline nhóm tự huấn luyện có APs thấp hơn mAP gần 9 điểm, nên mọi cải tiến của TV1 đều nhắm vào APs.

**Nguồn:** VisDrone (Zhu et al., TPAMI 2021); GFL (Li et al., NeurIPS 2020); thống kê D0 của nhóm.

---

## Slide T2 — Cái có sẵn và TV1 đổi gì

**Trên slide**

| Có sẵn | Hạn chế quan sát | TV1 đổi |
|---|---|---|
| FRE-DP (UAVGen): chọn vùng theo **mật độ** | mật độ ≠ giá trị học; không phạt cắt khung, trùng lặp | **① SC-FRS**: trọng số cộng: độ nhỏ T(a) + độ hiếm R(c) + ngữ cảnh, phạt trùng & cắt, lazy greedy |
| Sinh đồng loạt, không phản hồi lỗi | phí ngân sách vào ô đã làm tốt | **③ EADA**: đo lỗi trên TRAIN-MONITOR theo ô (lớp × kích thước), làm mượt Beta, giữ 25 % phân bố tự nhiên |
| SAHI: cắt lát + NMS | APl giảm; phóng quá thì hại | đo đường cong hệ số phóng; thử gộp theo kích thước; fine-tune trên lát |

**Hình:** công thức ① (khớp `src/region_scfrs.py`):
- `Score(r|S) = Σ_{i∈F(r)} w_i + λ_div·|lớp mới| − λ_ov·max_{s∈S} IoU(r,s) − λ_cut·cut(r)`
- `w_i = 1 + λ_tiny·T(a_i) + λ_rare·R(c_i) + λ_ctx·ctx(i,r)`, với `T(a) = min(1, 16/√a)`, R theo effective number (β = 0,999)
- A1-1 (≈ FRE-DP) là trường hợp riêng `w_i = 1`, không phạt.

**Lời nói.** Khung trình bày của nhóm là: cái có sẵn, hạn chế nhóm quan sát được, nhóm đổi chính xác cái gì, và đo được gì. UAVGen chọn vùng mẫu theo mật độ; TV1 thay bằng điểm có trọng số theo độ nhỏ và độ hiếm, giải bằng lazy greedy — phần phủ là submodular nên có bảo đảm 1 − 1/e, hai số hạng phạt phá bảo đảm này một cách có chủ ý. Biến đổi ③ cho bộ sinh nghe phản hồi từ lỗi của detector.

**Nguồn:** UAVGen (Li et al., CVPR 2026); SAHI (Akyon et al., ICIP 2022); effective number (Cui et al., CVPR 2019); Copy-Paste (Ghiasi et al., CVPR 2021).

---

## Slide T3 — Kết quả phía huấn luyện: chọn vùng có ý nghĩa, nhưng APs kẹt ở 13

**Trên slide** (VAL, @100, cùng 9.708 vòng, cùng seed)

| Run | mAP | APs |
|---|---|---|
| C0 baseline | 21,4 | 12,5 |
| R1 vùng ngẫu nhiên | 21,3 | 12,7 |
| A1-1 vùng mật độ (≈ FRE-DP) | 21,8 | 13,1 |
| A1-3 **①** | 21,7 | 13,0 |
| COMB-A **① + ③** | 21,8 | 13,2 |

- Nhiễu seed đo được ~0,2 ⇒ ① ngang A1-1, **không thắng**
- Giả thuyết: vật < 16 px chỉ còn ~1 ô trên P3 ⇒ nút thắt là **độ phân giải**, không phải dữ liệu

**Lời nói.** Mỗi run chỉ đổi một yếu tố, tiêu chí thắng ghi trước khi chạy. Chọn vùng theo mật độ tốt hơn ngẫu nhiên — xác nhận lập luận của UAVGen. Nhưng ① và ③ không vượt A1-1; nhóm báo cáo thẳng kết quả này. Năm hướng phía train đều cho APs quanh 13, từ đó nhóm đặt giả thuyết rằng vấn đề nằm ở số pixel trên mỗi vật.

**Nguồn:** nhật ký thực nghiệm E005–E013 của nhóm.

---

## Slide T4 — Kiểm chứng giả thuyết: suy luận cắt lát

**Trên slide**
- 1 lượt toàn ảnh + 4 lát 2×2 (chồng lấn 20 %), mỗi lát phóng ~1,8×; lọc box chạm mép trong; NMS theo lớp 0,6
- Không train lại; cổng tái lập: số toàn ảnh khớp MMDetection ±0,1
- A1-1, VAL: mAP 21,8 → **22,5**, APs 13,1 → **15,4** (seed 2027: +2,4)
- Test-dev (chạy 1 lần): mAP 17,7 → **19,5**, APs 8,8 → **11,8**
- Cả 6 mô hình đều tăng; cái giá: APl −2…−5, thời gian ×1,9–2,6

**Hình:** `figs/e014_aps_sliced.png`.

**Lời nói.** Để kiểm giả thuyết độ phân giải mà không tốn GPU train, nhóm cài lại suy luận cắt lát theo SAHI. APs tăng 2,3 trên VAL, lớn hơn mười lần nhiễu seed, và tăng nhiều hơn trên test-dev — đúng như dự đoán vì test-dev có nhiều vật tí hon hơn. Đóng góp phía train vẫn cộng dồn: ở chế độ cắt lát A1-1 vẫn hơn C0.

**Nguồn:** SAHI (Akyon et al., ICIP 2022); E014.

---

## Slide T5 — Giới hạn của cắt lát & đột phá khớp thang đo (E015–E017)

**Trên slide**
- Lưới 3×3 (~2,6×): APs **giảm** 15,4 → 12,3, mAP 22,5 → 19,6 (cả 2 seed) — E016
- Gộp theo kích thước (`T = 32`): hồi APl trên VAL nhưng test-dev −0,8 mAP ⇒ loại — E015
- **Fine-tune trên lát (`SF_T`, E017 — 2 seed 2026 & 2027, VAL @100):** cùng +4.854 vòng từ `A1-1`
  - Đối chứng `SF_C` (không lát) + cắt lát: **23,85 mAP / 16,65 APs** (TB 2 seed; APm 33,2, APl 36,4)
  - **`SF_T` (có ~6.198 lát) + cắt lát:** **25,82 mAP (+1,97)** / **18,27 APs (+1,62)**; **APm 35,6, APl 40,6**
  - Cơ chế đo được (11 ảnh demo): giữ nguyên recall nhưng **giảm 19,5 % FP** (`1.711 → 1.378`, vật `<8 px` giảm 54 % FP)
  - Đạt vượt tiêu chí cả 2 seed (`APs ≥ +0,5`), đang chạy test-dev 1 lần + E018 `SAGE-SF`

**Hình:** `figs/zoom_curve.png` (APs và mAP theo hệ số phóng 1× / 1,8× / 2,6× kèm `SF_C` và `SF_T`).

**Lời nói.** Phóng to không tốt đơn điệu: 1,8× giúp, 2,6× làm hại vì lệch thang đo lúc train. Thử gộp cứng theo kích thước thì ổn trên VAL nhưng hỏng trên test-dev — giao thức chọn trên VAL, kiểm tra 1 lần trên test-dev đã chặn thay đổi xấu này. Thay vào đó, nhóm kiểm chứng giả thuyết khớp thang đo bằng fine-tune trên chính ảnh lát 2×2 có nhánh đối chứng cùng số bước: `SF_T` vượt `SF_C` tới +1,94 mAP và +1,64 APs, đồng thời giữ được cả APm và APl.

**Nguồn:** E015, E016, E017.

---

## Slide T6 — Kết luận phần TV1

**Trên slide**
- Cấu hình đã chốt 2 seed + test-dev: **A1-1 + cắt lát 2×2** — VAL 22,5 / APs 15,4; test-dev 19,5 / APs 11,8
- **Nâng cấp khớp thang đo (`SF_T` + cắt lát 2×2, E017):** VAL **25,8 / APs 18,2** (+4,4 mAP / +5,7 APs so với C0; chờ xác nhận seed 2027 & test-dev)
- Thắng: chọn vùng mật độ > ngẫu nhiên; cắt lát +2,3…+3,0 APs; fine-tune trên lát (+1,94 mAP / +1,64 APs ròng so với `SF_C`) và gỡ đánh đổi APl
- Thua (báo cáo đủ): ①, ③, NWD không vượt A1-1; 3×3 và gộp theo kích thước đều kém
- Bài học: nút thắt vật nhỏ là độ phân giải & thang đo; luôn cần đối chứng cùng chi phí và lặp seed
- Hướng tiếp: bộ sinh khuếch tán cho ①③; gộp mềm (WBF/NMM); thang đo lát thích nghi theo ảnh

**Lời nói.** Tóm lại, chuỗi kết quả âm ở phía chọn vùng Copy-Paste đã giúp TV1 loại trừ đúng nguyên nhân và tìm ra nút thắt độ phân giải – thang đo. Chỉ bằng Kaggle 2×T4 không cần FLUX/A800, suy luận cắt lát kết hợp fine-tune trên lát đã tạo bước nhảy lớn nhất cho vật nhỏ, đi kèm đối chứng công bằng và báo cáo đầy đủ cả ca thắng lẫn ca thua.

**Nguồn:** RESULTS.md, LICH_SU_THUC_NGHIEM.md.
