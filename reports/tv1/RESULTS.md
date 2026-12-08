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
- Nguyên nhân đo được: trên test-dev, cắt lát *tăng* APm (test-dev nhiều vật nhỏ hơn), nên ngưỡng cứng 32 px vứt bỏ các box vừa có ích.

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

## Biến đổi trên SF: `SF_NAIVE` (E018a), `SAGE_SF` (E018b), `DENS_SF` (E020) & `DENS_NAIVE` (E021) — CHỐT ĐỦ 2 SEED VAL & TEST-DEV

Cùng xuất phát `A1-1` (`k09` s2026 / `k13` s2027), +4.854 vòng, chấm `sliced 2×2` (NMS 0,6 + lọc mép 2 px):

### VAL (548 ảnh, TB 2 seed)

| Mô hình (`VAL`) | Seed 2026 `@100` mAP / AP50 / AP75 / APs / APm / APl | Seed 2027 `@100` mAP / AP50 / AP75 / APs / APm / APl | **TB 2 seed `@100` (mAP / APs)** | **Δ vs `SF_T`** | **TB 2 seed `@500` (mAP / AP50 / APs)** |
|---|---|---|---|---|---|
| `SF_C` (đối chứng, không lát) | 23,88 / 39,37 / 25,08 / 16,57 / 33,44 / 34,86 | 23,82 / 39,38 / 24,70 / 16,72 / 32,98 / 38,02 | 23,85 / 16,65 | −1,97 / −1,62 | 27,08 / 47,00 / 19,93 |
| `SF_T` (random, `iscrowd` 0,5) | 25,82 / 42,18 / 27,19 / 18,21 / 35,64 / 41,02 | 25,82 / 42,21 / 27,15 / 18,32 / 35,47 / 40,17 | 25,82 / 18,27 | — | 29,21 / 50,01 / 21,83 |
| `SF_NAIVE` (random, `naive` 0,1) | 26,15 / 42,62 / 27,37 / 18,46 / 35,69 / 43,28 | 26,21 / 42,75 / 27,50 / 18,80 / 35,57 / 40,42 | 26,18 / 18,63 | +0,36 / +0,37 | 29,50 / 50,42 / 22,07 |
| `SAGE_SF` (①+③, `iscrowd` 0,5, `ρ=0,25`) | 26,26 / 42,73 / 27,66 / 18,63 / 35,92 / 42,63 | 26,25 / 42,71 / 27,73 / 19,11 / 35,55 / 42,15 | 26,26 / 18,87 | +0,44 / +0,61 | **29,67 / 50,58 / 22,50** |
| **`DENS_SF` (`density`, `iscrowd` 0,5, `ρ=0,25`) ★** | **26,38 / 42,83 / 27,89 / 18,78 / 36,00 / 42,06** | **26,20 / 42,84 / 27,60 / 19,01 / 35,50 / 41,20** | **26,29 / 18,90** | **+0,47 / +0,63** | 29,66 / 50,65 / 22,41 |
| `DENS_NAIVE` (`density` + `naive` 0,1, E021) | 26,34 / 42,80 / 27,82 / 18,78 / 35,85 / 41,92 | 26,12 / 42,56 / 27,63 / 18,88 / 35,39 / 40,08 | 26,23 / 18,83 | +0,41 / +0,57 | 29,67 / 50,53 / 22,41 |

### Test-dev (1.610 ảnh — chạy một lần duy nhất cho mọi biến thể đạt VAL, `K27`, `K31`, `K32`)

| Mô hình (`test-dev`, `sliced 2×2`) | Seed 2026 `@100` mAP / AP50 / APs / APm / APl | Seed 2027 `@100` mAP / AP50 / APs / APm / APl | **TB 2 seed `@100` (mAP / APs / APl)** | **TB 2 seed `@500` (mAP / AP50 / APs)** |
|---|---|---|---|---|
| `SF_C` (đối chứng, không lát) | 20,00 / 34,37 / 12,22 / 29,07 / 31,56 | 20,13 / 34,56 / 12,35 / 29,17 / 31,16 | 20,07 / 12,29 / 31,36 | 21,70 / 38,60 / 13,83 |
| `SF_T` (random, `iscrowd` 0,5) | 21,21 / 36,39 / 12,69 / 30,82 / 35,17 | 21,26 / 36,46 / 12,68 / 30,94 / 36,69 | 21,24 / 12,69 / 35,93 | 22,87 / 40,56 / 14,29 |
| `SF_NAIVE` (random, `naive` 0,1) | 21,17 / 36,28 / 12,79 / 30,73 / 36,19 | 21,41 / 36,64 / 12,81 / 31,15 / 34,33 | 21,29 / 12,80 / 35,26 | 22,92 / 40,54 / 14,41 |
| `SAGE_SF` (①+③, `iscrowd` 0,5, `ρ=0,25`) | 21,29 / 36,60 / 12,94 / 31,09 / 37,10 | 21,26 / 36,55 / 12,74 / 30,90 / 37,23 | 21,28 / 12,84 / 37,17 | 22,92 / 40,70 / 14,47 |
| **`DENS_SF` (`density`, `iscrowd` 0,5, `ρ=0,25`) ★** | **21,34 / 36,54 / 12,86 / 31,07 / 37,39** | **21,27 / 36,50 / 12,73 / 30,94 / 37,71** | **21,31 / 12,80 / 37,55** | **22,94 / 40,67 / 14,40** |

- **Chọn lát hướng mật độ (`DENS_SF` & `SAGE_SF`) thắng chọn lát ngẫu nhiên (`SF_T`) trên cả 2 seed VAL (`+0,44…+0,47 mAP`, `+0,61…+0,63 APs`) và tiếp tục nhỉnh nhất trên `test-dev` (`21,31 mAP / 12,80 APs / 37,55 APl`, riêng `APl +1,62` so với `SF_T`).**
- **Tách biến E020:** `SAGE_SF` (`26,26 / 18,87` VAL; `21,28 / 12,84` test-dev) và `DENS_SF` (`26,29 / 18,90` VAL; `21,31 / 12,80` test-dev) hoàn toàn ngang nhau do trùng 87,2 % lát chọn trong lưới 2×2 — khớp quy luật vòng Copy-Paste 1× (`A1-1 ≈ A1-3 > R1`). Chọn `DENS_SF` theo nguyên lý tinh giản (không cần bảng lỗi phụ `R0_fit`).
- **Kết quả bão hòa E021 (`DENS_NAIVE`):** ghép `density` + `naive 0,1` cho TB VAL `26,23 / 18,83` (không vượt `DENS_SF` `26,29 / 18,90`, không đạt ngưỡng `+0,25`), vì tập lát mật độ đã tăng `+65 %` box dương nên tỷ lệ box cắt biên chỉ còn 4,2 % (không chạy test-dev).

## Kết luận (KHÓA THÍ NGHIỆM TV1 — 27/11/2026)

- **Cấu hình chốt cuối cùng của TV1 (đủ 2 seed VAL + test-dev, E017–E021):** **`DENS_SF + cắt lát 2×2` (NMS 0,6 + lọc mép 2 px)** — xuất phát từ `A1-1` (FRE-DP xấp xỉ 1×), fine-tune 4.854 vòng với 1 lát hướng mật độ/ảnh (`ρ = 0,25`, `iscrowd` 0,5):
  - **VAL `@100`:** **`26,29 mAP / 18,90 APs`** (`+4,91 mAP / +6,38 APs` vs `C0`; `+2,44 / +2,25` ròng vs `SF_C`; `+0,47 / +0,63` vs `SF_T`); **`@500`:** **`29,66 mAP / 50,65 AP50 / 22,41 APs`**.
  - **Test-dev `@100`:** **`21,31 mAP / 12,80 APs / 37,55 APl`** (`+3,82 mAP / +4,36 APs` vs `C0`; `+1,24 / +0,51` ròng vs `SF_C`, `APl +6,19`); **`@500`:** **`22,94 mAP / 40,67 AP50 / 14,40 APs`**.
- Cắt lát không fine-tune (E014) tăng `APs` `+2,3` (VAL) / `+3,0` (test-dev) nhưng tụt `APl` 2–4 điểm; fine-tune trên lát gỡ đánh đổi `APm`/`APl` và giảm mạnh FP.
- Phía train chọn vùng Copy-Paste 1× (750 mosaic) cộng dồn với cắt lát nhưng nhỏ (`+0,3 mAP / +0,5 APs` so với `C0`); các cách chọn vùng phức tạp hơn ở cả 1× lẫn 1,8× đều nằm trong nhiễu seed so với chọn theo mật độ (`A1-1`, `DENS_SF`).
- Tái lập: `python -m kaggle.runner --stages env,infer --models NAME=glob --infer-splits val,testdev --infer-modes full,sliced`.

## Đối chiếu giao thức bài báo UAVGen (E027, 07/12/2026)

**Khác biệt giao thức chấm.**
- Nhóm cắt top-K hộp mỗi ảnh *chung cho 10 lớp* rồi chấm (`src/eval_maxdets.py`).
- UAVGen cho mô hình xuất tới 3000 hộp/ảnh (NMS 0,5, score 0,05) và chấm COCO mặc định, tức `maxDets = 100` *cho từng lớp*.
- Chấm lại đúng các file dự đoán cũ (≤ 500 hộp/ảnh, không ảnh nào chạm trần) bằng COCOeval mặc định. Script: `eval_paper_protocol.py`, lưu ở scratchpad phiên 07/12.

| VAL, toàn ảnh | Giao thức nhóm `@100` mAP / AP50 / APs | Giao thức bài báo mAP / AP50 / AP75 / APs / APm / APl |
|---|---|---|
| UAVGen "Real only" (PAPER-REF) | — | 24,5 / 42,1 / 24,5 / 15,4 / 36,1 / 37,9 |
| C0 | 21,38 / 35,77 / 12,52 | 23,03 / 39,93 / 23,28 / 14,00 / 34,31 / 42,26 |
| R1 | 21,32 / 35,87 / 12,69 | 23,02 / 40,08 / 22,84 / 14,16 / 34,19 / 38,65 |
| A1-1 | 21,79 / 36,50 / 13,10 | 23,59 / 40,87 / 23,85 / 14,53 / 35,14 / 38,47 |
| A1-1 s2027 | 21,59 / 36,40 / 13,09 | 23,30 / 40,59 / 23,56 / 14,61 / 34,59 / 40,60 |
| A1-3 (①) | 21,70 / 36,31 / 12,99 | 23,45 / 40,52 / 23,59 / 14,52 / 34,85 / 37,84 |
| COMB-A (①+③) | 21,77 / 36,48 / 13,20 | 23,50 / 40,82 / 23,66 / 14,66 / 34,91 / 41,26 |

| Test-dev, toàn ảnh | Giao thức nhóm `@100` mAP / APs | Giao thức bài báo mAP / AP50 / APs |
|---|---|---|
| C0 | 17,49 / 8,44 | 18,28 / 32,54 / 9,13 |
| R1 | 17,41 / 8,49 | 18,23 / 32,42 / 9,21 |
| A1-1 | 17,65 / 8,81 | 18,45 / 32,77 / 9,52 |
| A1-1 s2027 | 17,51 / 8,62 | 18,32 / 32,56 / 9,34 |
| A1-3 | 17,64 / 8,66 | 18,47 / 32,84 / 9,39 |
| COMB-A | 17,56 / 8,61 | 18,39 / 32,85 / 9,32 |

- Thứ hạng 6 mô hình trên VAL giống hệt nhau ở hai giao thức. Chỉ mức tuyệt đối dịch lên khoảng +1,7.
- Thêm NMS 0,5 như bài báo: C0 VAL 22,92 (−0,1).
- **Mức tăng tương đối nhờ dữ liệu (giao thức bài báo, VAL):**
  - Nhóm: R1 −0,01; A1-1 +0,42 (TB 2 seed); A1-3 +0,42; COMB-A +0,47.
  - Bài báo: CopyPaste −0,9; GLIGEN +0,3; GeoDiffusion +0,2; AeroGen +0,4; UAVGen +1,4.

## Phân rã mức tăng của hệ thống chốt (giao thức nhóm `@100`, TB 2 seed khi có)

| Bước | VAL mAP / APs | Test-dev mAP / APs | Nguồn gốc |
|---|---|---|---|
| C0 → A1-1 | +0,31 / +0,58 | +0,09 / +0,28 | FRE-DP (UAVGen), bộ sinh Copy-Paste |
| → cắt lát 2×2 khi suy luận | +0,80 / +2,33 | +1,90 / +2,98 | SAHI; lọc mép của nhóm đóng góp +0,46 (VAL, đo trên SF_T) |
| → SF_C (+4.854 vòng ảnh toàn cảnh) | +1,36 / +1,22 | +0,59 / +0,59 | chỉ do train thêm |
| → SF_T (fine-tune lát ngẫu nhiên) | +1,97 / +1,62 | +1,17 / +0,40 | SAHI-SF |
| → DENS_SF (chọn lát mật độ) | +0,47 / +0,63 | +0,07 / +0,11 | TV1 |
| **Tổng** | **+4,91 / +6,38** | **+3,82 / +4,36** | chi phí 1,5× bước train, ~2× suy luận |
