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

## Fine-tune trên ảnh lát — SF (E017, ĐẠT CẢ 2 SEED trên VAL và xác nhận trên test-dev)

Cùng xuất phát từ checkpoint `A1-1` (`k09` seed 2026 / `k13` seed 2027), fine-tune thêm 4.854 vòng (1/2 lịch gốc), khác duy nhất ở tập ~6.198 lát `TILES` (2×2 chồng lấn 20 %, box còn thấy < 50 % gán `iscrowd`).

### VAL (548 ảnh)

| VAL (`SF_C` đối chứng vs `SF_T` có lát) | full@100 mAP / APs / APm / APl | + cắt lát@100 mAP / APs / APm / APl | + cắt lát@500 mAP / AP50 / APs |
|---|---|---|---|
| `SF_C` seed 2026 (đối chứng) | 22,97 / 14,15 / 34,44 / 36,81 | 23,88 / 16,57 / 33,44 / 34,86 | 27,12 / 47,05 / 19,84 |
| **`SF_T` seed 2026 (fine-tune có lát)** | **23,08 / 13,97 / 34,93 / 41,89** | **25,82 / 18,21 / 35,64 / 41,02** | **29,24 / 50,06 / 21,86** |
| `SF_C` seed 2027 (đối chứng) | 22,69 / 14,11 / 34,09 / 39,79 | 23,82 / 16,72 / 32,98 / 38,02 | 27,03 / 46,95 / 20,02 |
| **`SF_T` seed 2027 (fine-tune có lát)** | **23,07 / 14,03 / 35,05 / 42,48** | **25,82 / 18,32 / 35,47 / 40,17** | **29,18 / 49,96 / 21,79** |
| **Chênh ròng TB 2 seed (`SF_T − SF_C`, cắt lát)** | — | **+1,97 mAP / +1,62 APs / +2,35 APm / +4,16 APl** | **+2,14 mAP / +3,01 AP50 / +1,90 APs** |

### Test-dev (1.610 ảnh — chạy một lần, báo cáo đủ cả 4 mô hình)

| Test-dev (`SF_C` vs `SF_T`) | full@100 mAP / APs / APm / APl | + cắt lát@100 mAP / AP50 / APs / APm / APl | + cắt lát@500 mAP / AP50 / APs |
|---|---|---|---|
| `SF_C` seed 2026 | 18,17 / 9,14 / 28,51 / 33,17 | 20,00 / 34,37 / 12,22 / 29,07 / 31,56 | 21,62 / 38,50 / 13,76 |
| **`SF_T` seed 2026** | **18,60 / 9,19 / 29,29 / 39,46** | **21,21 / 36,39 / 12,69 / 30,82 / 35,17** | **22,84 / 40,47 / 14,27** |
| `SF_C` seed 2027 | 18,27 / 9,26 / 28,51 / 34,07 | 20,13 / 34,56 / 12,35 / 29,17 / 31,16 | 21,77 / 38,69 / 13,90 |
| **`SF_T` seed 2027** | **18,57 / 9,07 / 29,11 / 39,10** | **21,26 / 36,46 / 12,68 / 30,94 / 36,69** | **22,89 / 40,64 / 14,31** |
| **Chênh ròng TB 2 seed (`SF_T − SF_C`, cắt lát)** | **+0,37 mAP / +5,66 APl** | **+1,17 mAP / +1,96 AP50 / +0,40 APs / +1,76 APm / +4,57 APl** | **+1,17 mAP / +1,96 AP50 / +0,46 APs** |

- **Xác nhận hoàn toàn trên cả VAL lẫn test-dev (2 seed):** so với `C0` toàn ảnh (`17,49 / 8,44`), `SF_T + cắt lát` đạt TB **`21,24 mAP / 12,69 APs`** (**`+3,75 mAP / +4,25 APs`**); so với `A1-1 + cắt lát` (`19,50 / 11,76`), tăng tiếp **`+1,74 mAP / +0,93 APs / +2,60 APm / +6,15 APl`**.

## Ablation suy luận: lọc mép trong & NMS vs NMM vs WBF (E019, VAL `@100`, 2 seed `SF_T`)

| Chế độ suy luận (`SF_T`, VAL `@100`) | Seed 2026 mAP / AP50 / AP75 / APs | Seed 2027 mAP / AP50 / AP75 / APs | TB 2 seed (mAP / APs) | Δ vs mặc định |
|---|---|---|---|---|
| **`sliced` (NMS 0,6 + lọc mép 2 px) [mặc định]** | **25,82 / 42,18 / 27,19 / 18,21** | **25,82 / 42,21 / 27,15 / 18,32** | **25,82 / 18,27** | — |
| `sliced_noedge` (tắt `keep_mask_internal_edge`) | 25,37 / 41,43 / 26,76 / 17,89 | 25,35 / 41,42 / 26,49 / 18,05 | 25,36 / 17,97 | **−0,46 mAP / −0,30 APs** |
| `sliced_nmm` (SAHI GreedyNMM union) | 22,67 / 40,49 / 22,15 / 16,15 | 22,76 / 40,44 / 22,28 / 16,59 | 22,72 / 16,37 | **−3,10 mAP / −1,90 APs (−4,95 AP75)** |
| `sliced_wbf` (Weighted Boxes Fusion) | 25,88 / 42,24 / 27,08 / 18,17 | 25,93 / 42,38 / 27,10 / 18,50 | 25,91 / 18,34 | +0,09 mAP / +0,07 APs (trong nhiễu) |

- Lọc mép trong (`keep_mask_internal_edge`, biến đổi riêng của nhóm) đóng góp rõ ràng **`+0,46 mAP / +0,30 APs`** nhất quán cả 2 seed.
- `GreedyNMM` (union box) làm phình hộp khi vật xếp sát nhau nên tụt mạnh `AP75` (`−4,95`); `WBF` không đạt ngưỡng `+0,3` ⇒ giữ mặc định `NMS 0,6 + lọc mép 2 px`.

## Biến đổi trên SF: `SAGE-SF` (①+③ chọn lát) & nhãn biên `SF_NAIVE` (E018 seed 2026 VAL; đang lặp seed 2027 & tách biến `DENS_SF` E020)

| Mô hình (seed 2026, VAL) | Lát / Dương | full@100 mAP / APs / APl | sliced@100 mAP / AP50 / AP75 / APs / APm / APl | sliced@500 mAP / AP50 / APs |
|---|---|---|---|---|
| `SF_T` (random, `iscrowd` 0,5) | 6.198 / 116.917 | 23,08 / 13,97 / 41,89 | 25,82 / 42,18 / 27,19 / 18,21 / 35,64 / 41,02 | 29,24 / 50,06 / 21,86 |
| `SF_NAIVE` (random, `naive` 0,1) | 6.252 / 123.718 | 23,32 / 14,10 / 44,24 | 26,15 / 42,62 / 27,37 / 18,46 / 35,69 / 43,28 | 29,56 / 50,55 / 21,97 |
| **`SAGE_SF` (①+③, `iscrowd` 0,5, `ρ=0,25`)** | **6.471 / 190.060** | **23,42 / 14,08 / 44,78** | **26,26 / 42,73 / 27,66 / 18,63 / 35,92 / 42,63** | **29,69 / 50,60 / 22,32** |

- `SAGE_SF` đạt tiêu chí đăng ký trước ở seed 2026 (`+0,44 mAP / +0,42 APs` so với `SF_T`) ⇒ đang chạy lặp seed 2027 (`K29`) cùng đối chứng mật độ thuần `DENS_SF` 2 seed (`K30`, E020) trước khi chốt test-dev một lần.
- Giả thuyết ban đầu về nhãn biên `iscrowd` (`SF_T > SF_NAIVE`) bị bác trên seed 2026 (`SF_NAIVE` nhỉnh hơn `+0,33 mAP / +2,26 APl`), đang kiểm chứng lặp lại trên seed 2027 (`K29`).

## Kết luận

- **Cấu hình chốt đủ 2 seed + test-dev của TV1 (E017 + E019):** **`SF_T + cắt lát 2×2` (NMS 0,6 + lọc mép trong 2 px)** — TB 2 seed đạt **VAL `25,82 mAP / 18,27 APs`** (`@500`: `29,21 / 21,83`) và **test-dev `21,24 mAP / 12,69 APs`** (`@500`: `22,87 / 14,29`), vượt baseline `C0` tới **`+4,44 / +5,75`** (VAL) và **`+3,75 / +4,25`** (test-dev), và vượt đối chứng cùng số bước `SF_C` ròng **`+1,97 / +1,62`** (VAL) và **`+1,17 / +0,40`** (test-dev, `APl +4,57`).
- **Ứng viên nâng cấp đang hoàn tất 2 seed (E018 + E020):** **`SAGE_SF`** đã đạt **`26,26 mAP / 18,63 APs`** (`@500`: `29,69 / 22,32`) trên VAL seed 2026 (`+0,44 / +0,42` so với `SF_T`), đang chờ seed 2027 (`K29`) và nhánh tách biến mật độ `DENS_SF` (`K30`).
- Cắt lát không fine-tune (E014) tăng `APs` `+2,3` (VAL) / `+3,0` (test-dev) nhưng làm tụt `APl` 2–4 điểm; fine-tune trên lát (`SF_T`) giữ được cả `APm` và `APl` đồng thời giảm `19,5 %` FP (đo trên 11 ảnh demo).
- Phía train chọn vùng Copy-Paste 1× (750 mosaic) cộng dồn với cắt lát nhưng nhỏ (`+0,3 mAP / +0,5 APs` so với `C0`); các cách chọn vùng khác nhau ở thang 1× nằm trong nhiễu seed.
- Tái lập: `python -m kaggle.runner --stages env,infer --models NAME=glob --infer-splits val,testdev --infer-modes full,sliced`.
