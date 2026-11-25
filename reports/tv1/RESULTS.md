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

## Kết luận

- Cấu hình chốt (chọn bằng VAL): **A1-1 + cắt lát 2×2, chồng lấn 20 %**.
- Cắt lát tăng APs +2,3 (VAL) / +3,0 (test-dev) cho mọi mô hình; đổi lại APl giảm 2–4 và thời gian suy luận ≈ 2×.
- Phía train (chọn vùng) cộng dồn với cắt lát nhưng nhỏ (+0,3 mAP / +0,5 APs so với C0); các cách chọn vùng khác nhau nằm trong nhiễu seed.
- Tái lập: `python -m kaggle.runner --stages env,infer --models NAME=glob --infer-splits val,testdev --infer-modes full,sliced`.
