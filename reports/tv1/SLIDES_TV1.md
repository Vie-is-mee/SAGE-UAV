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

## Slide T5 — Giới hạn của cắt lát & đột phá khớp thang đo (E015–E019)

**Trên slide**
- Lưới 3×3 (~2,6×): APs **giảm** 15,4 → 12,3 (cả 2 seed, E016); gộp cứng `T = 32`: test-dev −0,8 mAP ⇒ loại (E015)
- **Fine-tune trên lát (`SF_T`, E017 — TB 2 seed, cùng +4.854 vòng từ `A1-1`):**
  - VAL `@100`: đối chứng `SF_C` `23,85 / 16,65` → **`SF_T` `25,82 (+1,97) / 18,27 (+1,62)`**; `APm 35,6`, `APl 40,6`
  - Test-dev `@100` (chạy 1 lần): `SF_C` `20,07 / 12,29` → **`SF_T` `21,24 (+1,17) / 12,69 (+0,40)`** (`APl +4,57`; vs `C0`: **`+3,75 / +4,25`**)
  - Cơ chế (11 ảnh demo): giữ nguyên recall nhưng **giảm 19,5 % FP** (`1.711 → 1.378`, `<8 px` giảm 54 % FP)
- **Ablation biến đổi riêng TV1 (TB 2 seed, VAL `@100`):**
  - Lọc mép trong (`keep_mask_internal_edge`, E019): **`+0,46 mAP`**; `NMS` thắng SAHI `GreedyNMM` **`+3,10 mAP`** (`AP75 +4,95`), ngang `WBF` (`−0,09`)
  - **Chọn lát hướng mật độ (`DENS_SF`, E020) & `SAGE_SF` (①+③, E018):** **`26,29 / 18,90`** & **`26,26 / 18,87`** (**`+0,47 mAP / +0,63 APs`** so với SAHI-SF ngẫu nhiên, cùng 4.854 vòng; `DENS ≈ SAGE` do trùng 87,2 % lát)
  - Nhãn biên `naive` 0,1 (`SF_NAIVE`): **`26,18 / 18,63`** (`+0,36 / +0,37` so với `iscrowd` 0,5) ⇒ bác giả thuyết ban đầu nhờ lọc mép lúc test

**Hình:** `figs/zoom_curve.png` (APs và mAP theo hệ số phóng 1× / 1,8× / 2,6× kèm `SF_C` và `SF_T`) + `figs/sf_ablation_2seed.png` (bảng cột ablation 2 seed E017–E020).

**Lời nói.** Phóng to không tốt đơn điệu: 1,8× giúp, 2,6× làm hại vì lệch thang đo lúc train. Fine-tune khớp thang đo trên ảnh lát (`SF_T`) vượt đối chứng cùng số bước trên cả VAL (+1,97 mAP) lẫn test-dev (+1,17 mAP, APl +4,57) nhờ giảm gần 20 % FP. Khi tách biến trên 2 seed, TV1 chứng minh 3 điều: bộ lọc mép trong cứu +0,46 mAP và NMS thắng GreedyNMM của SAHI +3,10 mAP; thay chọn lát ngẫu nhiên bằng chọn lát hướng mật độ có khám phá 25 % (`DENS_SF`/`SAGE_SF`) tăng thêm +0,47 mAP / +0,63 APs miễn phí; còn giữ nhãn biên `naive` lại thắng `iscrowd` vì bộ lọc mép lúc test đã chặn hết box cụt.

**Nguồn:** E015–E020.

---

## Slide T6 — Kết luận phần TV1

**Trên slide**
- **Cấu hình đã chốt đủ 2 seed VAL + test-dev:** **`SF_T` + cắt lát 2×2 (NMS 0,6 + lọc mép 2 px)** — VAL **`25,82 / 18,27`**, test-dev **`21,24 / 12,69`** (`+3,75 / +4,25` vs `C0`)
- **Nâng cấp đã xác nhận 2 seed VAL (đang chạy test-dev 1 lần):** **`DENS_SF`** **`26,29 / 18,90`** (`@500`: `29,66 / 22,41`, **`+4,91 mAP / +6,38 APs`** vs `C0`) & **`SAGE_SF`** `26,26 / 18,87`
- **Quy luật thống nhất (1× và 1,8×):** chọn vùng/lát hướng mật độ luôn thắng chọn ngẫu nhiên (`A1-1 > R1`; `DENS_SF > SF_T`), còn trọng số ①③ phức tạp hơn nằm trong nhiễu seed so với mật độ
- Thua (báo cáo đủ): ①/③/NWD ở 1× không vượt A1-1; 3×3, gộp theo kích thước, SAHI `GreedyNMM` (`−3,10 mAP`), và giả thuyết `iscrowd` biên lát (bị `SF_NAIVE` bác trên cả 2 seed)
- Bài học: nút thắt vật nhỏ là độ phân giải & thang đo; mọi tuyên bố phải qua đối chứng cùng chi phí, lặp 2 seed và kiểm 1 lần trên test-dev

**Lời nói.** Tóm lại, chuỗi kết quả âm ở vòng Copy-Paste 1× đã giúp TV1 loại trừ đúng nguyên nhân và tìm ra nút thắt độ phân giải – thang đo. Chỉ bằng Kaggle 2×T4 không cần FLUX/A800, TV1 tạo ra chuỗi nâng cấp có tách biến chặt trên 2 seed từ 21,4 / 12,5 lên 26,3 / 18,9 trên VAL (+4,9 mAP / +6,4 APs) và 21,2 / 12,7 trên test-dev (đang hoàn tất test-dev cho `DENS_SF`/`SAGE_SF`), báo cáo trung thực cả ca thắng lẫn ca thua.

**Nguồn:** RESULTS.md, LICH_SU_THUC_NGHIEM.md.
