# TV1 — Kết quả detector (GFL-R50-FPN, 1333×800, T = 9708 vòng)

Số đo của nhóm (AP-VAL / AP-TESTDEV), không phải số bài báo. Chấm COCO; @100 là bảng chính, @500 theo toolkit VisDrone.
Nhiễu seed đo được ≈ 0,2 mAP/APs (hai seed của A1-1, A1-3, A3).

## VAL (548 ảnh) — dùng để chọn cấu hình

| Mô hình | full@100 mAP / APs | + cắt lát@100 mAP / APs | full@500 mAP / APs | + cắt lát@500 mAP / APs |
|---|---|---|---|---|
| C0 (baseline) | 21,38 / 12,52 | 22,23 / 14,85 | 23,06 / 14,02 | 25,32 / 17,87 |
| R1 (vùng ngẫu nhiên) | 21,32 / 12,69 | 22,42 / 15,34 | 23,05 / 14,20 | 25,61 / 18,52 |
| A1-1 (vùng theo mật độ) | 21,79 / 13,10 | **22,51 / 15,40** | 23,61 / 14,56 | 25,77 / 18,62 |
| A1-1 seed 2027 | 21,59 / 13,09 | 22,46 / 15,45 | 23,33 / 14,64 | 25,48 / 18,54 |
| A1-3 (① SC-FRS) | 21,70 / 12,99 | 22,54 / 15,50 | 23,47 / 14,54 | 25,72 / 18,65 |
| COMB-A (① + ③ v1) | 21,77 / 13,20 | 22,65 / 15,75 | 23,54 / 14,69 | 25,80 / 18,88 |

Kết quả âm đã ghi (VAL @100): ③ v1 21,2 / 12,6; ③ v2 (A3) và liều lượng D1400 không đạt tiêu chí; NWD trong ATSS 21,9 / 13,0.

## Test-dev (1610 ảnh) — chạy một lần, báo cáo đủ

| Mô hình | full@100 mAP / APs | + cắt lát@100 mAP / APs | full@500 mAP / APs | + cắt lát@500 mAP / APs |
|---|---|---|---|---|
| C0 | 17,49 / 8,44 | 19,13 / 11,25 | 18,32 / 9,18 | 20,69 / 12,73 |
| R1 | 17,41 / 8,49 | 19,29 / 11,57 | 18,27 / 9,25 | 20,90 / 13,02 |
| A1-1 | 17,65 / 8,81 | **19,50 / 11,76** | 18,49 / 9,56 | 21,13 / 13,30 |
| A1-1 seed 2027 | 17,51 / 8,62 | 19,45 / 11,63 | 18,35 / 9,38 | 21,03 / 13,12 |
| A1-3 | 17,64 / 8,66 | 19,35 / 11,60 | 18,51 / 9,42 | 21,00 / 13,13 |
| COMB-A | 17,56 / 8,61 | 19,44 / 11,77 | 18,43 / 9,36 | 21,09 / 13,28 |

## Gộp theo kích thước (E015, kết quả âm)

Box toàn ảnh nếu √(w·h) ≥ 32, box từ lát nếu nhỏ hơn, rồi NMS. Chạy trên CPU từ file dự đoán sẵn có (`src/size_gated_merge.py`).

| A1-1, @100 | mAP | APs | APm | APl |
|---|---|---|---|---|
| VAL cắt lát → gộp | 22,51 → 22,57 | 15,40 → 15,38 | 31,59 → 31,44 | 33,31 → 36,04 |
| Test-dev cắt lát → gộp | 19,50 → 18,66 | 11,76 → 11,46 | 28,28 → 26,80 | 29,78 → 30,30 |

- Trên VAL, 5/6 mô hình giảm nhẹ mAP; trên test-dev, cả 6 giảm 0,7–1,0 mAP ⇒ không chấp nhận.
- Nguyên nhân đo được: trên test-dev, cắt lát *tăng* APm (vật bay cao hơn), nên ngưỡng cứng 32 px vứt bỏ các box vừa có ích.

## Lưới 3×3 (E016, kết quả âm)

A1-1 trên VAL @100: lưới 2×2 cho 22,51 / APs 15,40; lưới 3×3 cho 19,63 / 12,30 (seed 2027: 19,86 / 12,97). Phóng ~2,6× vượt khỏi thang đo lúc train.

## Fine-tune trên ảnh lát — SF (E017, ĐẠT CẢ 2 SEED trên VAL; đang chạy test-dev)

Cùng xuất phát từ checkpoint `A1-1` (`k09` seed 2026 / `k13` seed 2027), fine-tune thêm 4.854 vòng (1/2 lịch gốc), khác duy nhất ở tập ~6.198 lát `TILES` (2×2 chồng lấn 20 %, box còn thấy < 50 % gán `iscrowd`).

| VAL (`SF_C` đối chứng vs `SF_T` có lát) | full@100 mAP / APs / APm / APl | + cắt lát@100 mAP / APs / APm / APl | + cắt lát@500 mAP / AP50 / APs |
|---|---|---|---|
| `SF_C` seed 2026 (đối chứng) | 22,97 / 14,15 / 34,44 / 36,81 | 23,88 / 16,57 / 33,44 / 34,86 | 27,12 / 47,05 / 19,84 |
| **`SF_T` seed 2026 (fine-tune có lát)** | **23,08 / 13,97 / 34,93 / 41,89** | **25,82 / 18,21 / 35,64 / 41,02** | **29,24 / 50,06 / 21,86** |
| `SF_C` seed 2027 (đối chứng) | 22,69 / 14,11 / 34,09 / 39,79 | 23,82 / 16,72 / 32,98 / 38,02 | 27,03 / 46,95 / 20,02 |
| **`SF_T` seed 2027 (fine-tune có lát)** | **23,07 / 14,03 / 35,05 / 42,48** | **25,82 / 18,32 / 35,47 / 40,17** | **29,18 / 49,96 / 21,79** |
| **Chênh ròng TB 2 seed (`SF_T − SF_C`, cắt lát)** | — | **+1,97 mAP / +1,62 APs / +2,35 APm / +4,16 APl** | **+2,14 mAP / +3,01 AP50 / +1,90 APs** |

- **Đạt tiêu chí đăng ký trước trên cả 2 seed** (cần `APs ≥ +0,5`, mAP giảm ≤ 0,2 so với `SF_C` cắt lát): vượt > 3 lần ngưỡng và đồng thời giải quyết việc tụt `APm`/`APl` của SAHI thông thường. Đang chạy test-dev một lần (`K27`) cho cả 2 seed.

## Kết luận

- Cấu hình chốt trước E017 (đủ 2 seed + test-dev): **A1-1 + cắt lát 2×2, chồng lấn 20 %** (VAL 22,51 / 15,40; test-dev 19,50 / 11,76).
- **Nâng cấp đã đạt cả 2 seed trên VAL (E017):** **SF_T + cắt lát 2×2** đạt trung bình 2 seed **25,82 mAP / 18,27 APs** trên VAL @100 (+4,44 mAP / +5,75 APs so với C0; +1,97 mAP / +1,62 APs ròng so với đối chứng `SF_C`), chờ số test-dev một lần (`K27`) và kết quả ablation/mở rộng E018–E019.
- Cắt lát tăng APs +2,3 (VAL) / +3,0 (test-dev) cho mọi mô hình không fine-tune; đổi lại APl giảm 2–4 và thời gian suy luận ≈ 2×. Fine-tune trên lát (`SF_T`) giữ được `APm` và `APl` đồng thời đẩy mạnh `APs`.
- Phía train chọn vùng (750 mosaic) cộng dồn với cắt lát nhưng nhỏ (+0,3 mAP / +0,5 APs so với C0); các cách chọn vùng khác nhau nằm trong nhiễu seed.
- Tái lập: `python -m kaggle.runner --stages env,infer --models NAME=glob --infer-splits val,testdev --infer-modes full,sliced`.
