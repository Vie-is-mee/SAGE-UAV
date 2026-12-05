# TV2 & Tích hợp TV1+TV2 — Kết quả thực nghiệm GPU thật (GFL–ResNet50–FPN, 2×T4, 05/12/2026)

Số liệu trích xuất trực tiếp từ `metrics.json` các kernel Kaggle 2×T4 (`00B`, `tv3ddd`, `K33`–`K42b`, commit `85cf647`). Toàn bộ thực nghiệm TV2 chạy trên cùng bản chia `TRAIN-FIT` (`5.474` ảnh, SHA256 `a1223037...`) + `R1` (`750` mosaic, SHA256 `af124161...`), `9.708` vòng, global batch `8` (`TV2ScheduleSampler`), seed `2026`. Không so trực tiếp với `PAPER-REF` (`24,5 → 25,9`).

## 1. Kiểm toán thực tế B1-v1 (`tv3ddd`) & Quét độ nhạy `min_conf`

- Giáo viên `R0_fit` (TV2, `nguyenminhtric/notebook84851b1886`, `TRAIN-FIT` 5.474 ảnh): **VAL full `@100` = `19,80 mAP / 33,30 AP50 / 20,40 AP75 / 11,40 APs / 29,90 APm / 34,40 APl`**.
- **Kết quả âm B1-v1:** Luật loại nguyên ảnh (`n_review == 0`) loại `750/750` ảnh do `R1` trung bình `135,9` vật/ảnh trong khi GFL bị trần `top-100` (`24,5` dự đoán/ảnh ≥ `0,7`). Quét thêm `min_conf = 0,5` và `0,3` vẫn cho **`0/750`** ảnh đạt `n_review == 0` và chỉ `0–1/750` ảnh đạt ngưỡng cũ `q ≥ 0,65`.
- **Bằng chứng định lượng cổng ổn định lật ngang (②):** Chế độ `scale_only` chấp nhận 8.558 ca `ADJUST` có lệch tâm cực biên tới **`78,7 px`**; bật cổng ổn định lật (`full`: 6.874 ca `ADJUST`) chặn **2.228** dự đoán bất ổn, cắt **`−50,9 %`** ca chỉnh nhiễu vật `tiny` (`218 → 107`) và giảm **`−52,2 %`** độ lệch cực biên (`78,7 → 37,6 px`).
- **Thiên lệch chọn mẫu ẩn của lọc Top-25% B2 (`q ≥ 0,480178`, `188/750` ảnh):** Nhóm Top-25% trung bình chỉ `108,3` vật/ảnh (`67,8 %` vật nhỏ `< 32 px`, TB ảnh `66,5 %`), còn Bottom-75% bị loại giàu vật nhỏ hơn hẳn (`145,2` vật/ảnh, `78,7 %` vật nhỏ, TB ảnh `77,5 %`).

## 2. Kết quả GPU thật TV2 (E022 B2-v1 · E023 B1-v2 · E024 COMB-B) — VAL (548 ảnh) & Test-dev 1 lần (1.610 ảnh)

| Kernel / Mô hình (`TRAIN-FIT + R1`, 9.708v) | Chính sách | **VAL full `@100`** (`mAP/AP50/AP75/APs/APm/APl`) | **VAL sliced `@100`** (`mAP/APs`) | **Test-dev full `@100`** (`mAP/AP75/APs/APl`) | **Test-dev sliced `@100`** (`mAP/APs/APl`) |
|---|---|---|---:|---:|---:|
| `R0_fit` (TV2 thuần ảnh thật) | 0 % ảnh sinh | `19,80 / 33,30 / 20,40 / 11,40 / 29,90 / 34,40` | — | — | — |
| `K37` `TV2_B2_full` (B2-v1) | 30 %, top-25% (188, 160×) + lều | `16,78 / 29,73 / 16,58 / 9,46 / 25,95 / 30,71` | `17,14 / 11,02` | — | — |
| `K36` `TV2_B2_quality` (B2-v1) | 30 %, top-25% (188, 154×) | `16,85 / 30,02 / 16,77 / 9,68 / 25,77 / 28,26` | `17,33 / 11,44` | — | — |
| `K35` `TV2_B2_curriculum` (B2-v1) | 30 % lều (đỉnh 46,7 %), 750 ảnh | `18,37 / 31,87 / 18,67 / 11,33 / 27,67 / 30,94` | `18,31 / 12,65` | — | — |
| `K34` `TV2_B2_fixed` (đối chứng chung) | 30 % đều, 750 ảnh, 0 sửa hộp | `18,98 / 32,78 / 19,26 / 11,38 / 28,68 / 30,06` | `19,20 / 12,70` | `15,52 / 15,77 / 7,53 / 28,07` | `17,02 / 10,10 / 25,84` |
| `K39` `TV2_B1v2_lr_proxy` (② IoU) | 30 % đều + `8.508` hộp `ADJUST` | `19,35 / 33,31 / 19,60 / 11,71 / 29,22 / 30,78` | `19,70 / 13,54` | `15,71 / 15,97 / 7,65 / 28,64` | `17,16 / 10,31 / 26,81` |
| **`K38` `TV2_B1v2_full` (② Scale+Flip)** | 30 % đều + `6.874` hộp `ADJUST` | **`19,23 / 33,10 / 19,72 / 11,87 / 28,87 / 31,24`** | `19,55 / 13,08` | **`15,71 / 16,13 / 7,68 / 29,57`** | `17,07 / 10,23 / 26,37` |
| **`K41` `TV2_COMB_B` (②+④ B2-v2) ★** | **12 % `cooloff` (`18%→0%`) + `6.874` hộp** | **`19,95 / 33,86 / 20,44 / 11,64 / 30,41 / 34,53`** | **`20,63 / 13,85`** | **`16,83 / 17,29 / 8,32 / 30,45`** | **`18,57 / 11,02 / 30,25`** |

## 3. Tích hợp hệ thống TV1 + TV2 (`K40` & `K42b`, đủ `train` 6.471 ảnh)

| Mô hình (cắt lát `2×2`, trừ `C0`) | **VAL `@100`** (`mAP / APs / APl`) | **VAL `@500`** (`mAP / AP50 / APs`) | **Test-dev `@100`** (`mAP / APs / APl`) | **Test-dev `@500`** (`mAP / AP50 / APs`) |
|---|---|---|---|---|
| `C0` (baseline toàn ảnh, 1 seed) | `21,38 / 12,52 / 40,73` | `23,06 / — / 14,02` | `17,49 / 8,44 / 34,17` | `18,32 / — / 9,18` |
| `SAGE_INT_B2v2_A1_1` (`K40` GĐ1: TV1 `A1-1` + TV2 ④ `cooloff`) | `22,42 / 15,58 / 34,07` | `25,58 / 44,79 / 18,76` | `19,02 / 11,44 / 31,15` | `20,67 / 36,96 / 12,98` |
| `TV1 DENS_SF ★` (TB 2 seed, `K30/K32`) | **`26,29 / 18,90 / 41,63`** | `29,66 / 50,65 / 22,41` | **`21,31 / 12,80 / 37,55`** | **`22,94 / 40,67 / 14,40`** |
| **`SAGE_FINAL_SF ★` (`K40` TV1 `A1-1+SF` + TV2 ④ `cooloff`)** | **`26,29 / 18,77 / 39,26`** (`AP75 27,92`) | **`29,92 / 50,93 / 22,61 ★`** | **`21,19 / 12,76 / 38,85 ★`** | `22,84 / 40,41 / 14,46 ★` |

*Ghi chú: Ở chế độ toàn ảnh `full @100` (không cắt lát), `SAGE_FINAL_SF` đạt `23,22 mAP / 14,11 APs / 40,87 APl` trên VAL và `18,49 mAP / 9,03 APs / 41,03 APl` trên `test-dev` (`+1,00 mAP / +6,86 APl` so với `C0`).*
