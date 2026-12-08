# SAGE-UAV — Phần Thành viên 1: chọn vùng sinh dữ liệu (①), phân bổ theo lỗi (③) và suy luận cắt lát

*Bản nháp để ghép vào báo cáo chung của nhóm. Mọi số là số nhóm tự đo (AP-VAL / AP-TESTDEV). Số của bài báo được ghi rõ là tham chiếu.*

## 1. Bài toán và điểm xuất phát

**Bài toán.** Phát hiện vật thể trong ảnh UAV trên VisDrone2019-DET (10 lớp). Khó chủ yếu ở vật nhỏ:
- 60–68 % vật có √diện tích < 32 px;
- test-dev có 13,0 % vật < 8 px, trong khi VAL chỉ có 6,0 % (bảng D0, `figs/d0_table.md`).

**Phương pháp gốc được biến đổi.** UAVGen sinh ảnh tổng hợp có điều kiện bố cục rồi dùng làm dữ liệu huấn luyện thêm. Trong đó, mô-đun FRE-DP chọn *vùng nào* của ảnh thật để làm mẫu sinh, dựa trên mật độ vật. TV1 phụ trách hai biến đổi trên bước chọn và phân bổ này:

- **① SC-FRS (chọn vùng có trọng số nhỏ–hiếm–ngữ cảnh).** Mỗi vật có trọng số theo:
  - độ nhỏ liên tục T(a);
  - độ hiếm lớp R(c), tính theo *effective number* (Cui et al. 2019);
  - lề ngữ cảnh.

  Hàm mục tiêu là phủ có trọng số, thưởng lớp mới, phạt trùng lặp và phạt cắt ngang khung. Lời giải bằng *lazy greedy*. Phần phủ thuần là hàm monotone submodular: chỉ giới hạn tổng số vùng thì tham lam bảo đảm (1 − 1/e); code còn trần 4 vùng/ảnh (matroid laminar) nên bảo đảm đúng là ≥ 1/2. Hai số hạng phạt phá tính chất này; đây là đánh đổi có chủ ý và được đo bằng ablation.
- **③ EADA (phân bổ theo lỗi).**
  - Huấn luyện R0_fit trên TRAIN-FIT, đo lỗi ngoài mẫu trên TRAIN-MONITOR (chia theo chuỗi video để tránh rò rỉ).
  - Làm mượt tỷ lệ lỗi theo ô (lớp × kích thước) bằng tiên nghiệm Beta.
  - Phân bổ ngân sách ảnh sinh theo lỗi, có giữ ρ = 25 % phân bố tự nhiên và có trần cho mỗi ô.

**Bộ sinh.** VPC-DM của UAVGen (FLUX.1-dev + ControlNet, train trên A800) chưa công bố mã/trọng số và không vừa T4 16 GB, nên nhóm dùng Copy-Paste có kiểm soát trên mosaic 3×5 ô 256 px. Đây là bộ sinh thay thế; đóng góp của TV1 nằm ở bước chọn và phân bổ, độc lập với loại bộ sinh.

## 2. Giao thức thực nghiệm

| Mục | Thiết lập |
|---|---|
| Detector | GFL-R50-FPN (MMDetection 3.3.0), train từ đầu T = 9.708 vòng, 2×T4, seed 2026 (seed 2027 để kiểm nhiễu) |
| Dữ liệu | TRAIN 6.471 ảnh (FIT 5.474 / MONITOR 997 theo chuỗi), VAL 548 ảnh, test-dev 1.610 ảnh |
| Ignore / others | Ghi thành `iscrowd = 1` cho cả 10 lớp, gần bộ chấm VisDrone |
| Dữ liệu sinh | 750 mosaic **thay** lượt xem ảnh thật (tổng số bước giữ nguyên, chi phí tính toán như nhau) |
| Đối chứng | C0 (chỉ ảnh thật), R1 (vùng ngẫu nhiên), A1-1 (vùng theo mật độ theo ý tưởng FRE-DP) |
| Chấm | COCO @100 (bảng chính) và @500 (giao thức toolkit VisDrone) |
| Chọn cấu hình | Chỉ trên VAL. Test-dev chạy một lần ở cuối, báo cáo cho mọi mô hình |
| Tiêu chí thắng | Ghi vào nhật ký **trước** khi chạy. Chênh < 0,5 thì bắt buộc lặp seed |

Nhiễu seed đo được khoảng 0,2 mAP/APs (A1-1: 21,8 và 21,6; A1-3: 21,7 cả hai seed).

## 3. Kết quả phía huấn luyện (VAL, @100)

| Run | Mô tả | mAP | AP50 | APs | Kết luận |
|---|---|---|---|---|---|
| C0 | baseline | 21,4 | 35,8 | 12,5 | — |
| R1 | vùng ngẫu nhiên | 21,3 | 35,9 | 12,7 | dữ liệu sinh chọn bừa không giúp |
| A1-1 | vùng theo mật độ (theo ý tưởng FRE-DP) | 21,8 | 36,5 | 13,1 | +0,4 mAP / +0,6 APs so với C0 |
| A1-3 | **① SC-FRS** | 21,7 | 36,3 | 13,0 | ngang A1-1 trong nhiễu seed |
| A2-2 | ③ v1 | 21,2 | 35,8 | 12,6 | kém R1 |
| COMB-A | ① + ③ v1 | 21,8 | 36,5 | 13,2 | ngang A1-1 |
| A3 | ③ v2 | +0,2 ở seed 1 | | | seed 2 không lặp lại → nhiễu |
| D1400 | tăng liều 1.400 ảnh | | | | không đạt tiêu chí |
| NWD | khoảng cách Wasserstein trong ATSS | 21,9 | | 13,0 | không đạt (cần APs ≥ +0,5) |

Ý chính:
- **Cách chọn vùng có ý nghĩa:** chọn theo mật độ hơn chọn ngẫu nhiên. Điều này khớp với lập luận của UAVGen.
- **① và ③ không vượt được A1-1.** Sau 5 hướng train khác nhau, APs đều kẹt quanh 13.
- **Giả thuyết nhóm đặt ra.** Vật < 16 px sau resize 1333×800 chỉ còn khoảng 1 ô trên P3 (stride 8). Thêm *số lượng* vật nhỏ được thấy không bù được việc *mỗi vật quá ít pixel*. Nếu đúng, nút thắt là độ phân giải chứ không phải dữ liệu hay cách gán nhãn.

## 4. Kiểm chứng giả thuyết: suy luận cắt lát (E014)

**Phương pháp** (cài lại theo SAHI, Akyon et al. 2022, trong `src/sliced_infer.py`):
- Mỗi ảnh chạy 1 lượt toàn ảnh và 4 lát 2×2 chồng lấn 20 %. Mỗi lát được phóng khoảng 1,8× qua pipeline test.
- Bỏ box chạm mép lát nằm bên trong ảnh, dời toạ độ về ảnh gốc.
- Gộp bằng NMS theo lớp, IoU 0,6. Giữ top-500, rồi chấm @100 và @500 (`src/eval_maxdets.py`).
- Không train lại: dùng lại đúng các checkpoint ở mục 3.

**Cổng tái lập: đạt.** Ở chế độ toàn ảnh, mọi mô hình cho lại đúng số MMDetection đã ghi (sai lệch ≤ 0,1).

**Tiêu chí đặt trước: đạt.** Yêu cầu APs tăng ≥ +1,0 và mAP không giảm quá 0,2, trên cả hai seed.

| VAL, @100 | mAP | AP50 | APs | APm | APl |
|---|---|---|---|---|---|
| A1-1 toàn ảnh | 21,79 | 36,50 | 13,10 | 32,93 | 36,90 |
| **A1-1 + cắt lát** | **22,51** | **37,54** | **15,40** | 31,59 | 33,31 |
| A1-1 seed 2027 toàn ảnh → cắt lát | 21,59 → 22,46 | 36,40 → 37,60 | 13,09 → 15,45 | 32,73 → 31,50 | 39,49 → 37,12 |

| Test-dev, @100 (chạy 1 lần) | mAP | AP50 | APs | APm | APl |
|---|---|---|---|---|---|
| C0 toàn ảnh | 17,49 | 30,45 | 8,44 | 27,32 | 34,17 |
| A1-1 toàn ảnh | 17,65 | 30,68 | 8,81 | 27,56 | 34,46 |
| **A1-1 + cắt lát** | **19,50** | **33,61** | **11,76** | 28,28 | 29,78 |

![APs](figs/e014_aps_sliced.png)

Bảng đầy đủ 6 mô hình × 2 tập × 2 chế độ × 2 giao thức nằm ở `RESULTS.md`.

**Phân tích.**
1. **Giả thuyết được xác nhận.**
   - APs tăng +2,3 trên VAL và +2,8 đến +3,2 trên test-dev, ở *cả 6 mô hình*, lớn hơn khoảng 10 lần nhiễu seed.
   - Test-dev tăng nhiều hơn VAL, đúng như D0 dự đoán: test-dev có gấp đôi tỉ lệ vật < 8 px, nhóm được lợi nhiều nhất khi phóng ảnh.
2. **Đóng góp phía train vẫn cộng dồn.** Ở chế độ cắt lát, A1-1 vẫn hơn C0 +0,3 mAP / +0,5 APs trên cả VAL và test-dev. Hai hướng không triệt tiêu nhau.
3. **Đánh đổi.** APl giảm 2–5 và APm giảm khoảng 1,3 (hình dưới).
   - Giả thuyết (chưa kiểm chứng riêng): vật lớn bị lát cắt sinh ra box cụt. Box cụt chưa chạm mép thì lọt qua bộ lọc, và NMS không gộp được nó với box đầy đủ vì IoU giữa hai box thấp.
   - Đếm trên 11 ảnh demo (ngưỡng điểm 0,3, IoU 0,5): TP tăng 811 → 1.127 nhưng FP tăng 762 → 1.711, và phần FP tăng chủ yếu ở vật *nhỏ* (mục 5).
   - Lưu ý: APl tự nó dao động mạnh giữa hai seed (36,9 và 39,5) vì vật lớn chỉ chiếm 2,8 % tổng số vật.
4. **Giao thức maxDets.**
   - VAL có trung bình 70,7 vật/ảnh và 107/548 ảnh có hơn 100 vật.
   - Chỉ đổi trần 100 → 500 đã +1,8 mAP mà không đổi mô hình. Khi so với bài báo dùng toolkit VisDrone phải ghi rõ giao thức.
   - Nhóm giữ @100 làm bảng chính.
5. **Chi phí.** Thời gian suy luận tăng khoảng 1,9–2,6× (VAL: 151 s → 282 s trên 2×T4).

![APl](figs/e014_apl_sliced.png)

**Cấu hình chốt của TV1** (chọn chỉ trên VAL): **A1-1 + cắt lát 2×2, chồng lấn 20 %**, đạt 22,5 mAP / 15,4 APs trên VAL và 19,5 / 11,8 trên test-dev.
- COMB-A cao hơn 0,35 APs, nhưng mức này nằm trong nhiễu seed và phải thêm một khối xử lý, nên không chọn.

## 5. Thành công và thất bại — đếm trên 11 ảnh demo (VAL, nhiều vật tí hon; ngưỡng điểm 0,3, IoU 0,5)

| Kích thước (√diện tích) | FN toàn ảnh → cắt lát | FP toàn ảnh → cắt lát |
|---|---|---|
| < 8 px | 286 → 247 (−14 %) | 6 → 78 |
| 8–16 px | 552 → 347 (−37 %) | 205 → 666 |
| 16–32 px | 212 → 147 (−31 %) | 422 → 763 |
| 32–96 px | 30 → 23 | 128 → 200 |
| ≥ 96 px | 1 → 1 | 1 → 4 |

- **Thành công.**
  - Cắt lát gỡ được nhiều nhất ở vật 8–16 px: 205 vật trước đó bị bỏ sót nay được phát hiện. Đây đúng là vùng mà phóng ~1,8× đưa vật từ khoảng 1 ô lên vài ô trên P3.
  - Tổng TP tăng 811 → 1.127.
- **Thất bại 1: vật < 8 px vẫn khó.** FN chỉ giảm 14 %. Phóng 1,8× chưa đủ với vật vài pixel, nên lưới dày hơn hoặc độ phân giải train cao hơn là hướng tiếp.
- **Thất bại 2: FP tăng mạnh, chủ yếu ở vật nhỏ** (8–32 px: 627 → 1.429), *không* phải ở vật lớn. Có hai nguồn:
  - phát hiện trùng ở vùng chồng lấn mà NMS 0,6 không loại hết;
  - nền phóng to sinh thêm báo động giả.
- **Thất bại 3: nhầm lớp gần nghĩa,** tăng khi cắt lát:
  - van → car: 71 → 91;
  - people → pedestrian: 44 → 82;
  - car → van: 24 → 60.

  Ở độ phân giải này các cặp lớp đó khác nhau chủ yếu ở tư thế (đứng/ngồi) và kích thước, nên phóng to giúp tìm thấy vật nhưng không giúp phân biệt.
- **Về APl giảm.** Trên 11 ảnh này có rất ít vật lớn, nên chưa kiểm chứng được giả thuyết "box cụt ở đường lát". Đây vẫn là **giả thuyết**, cần đếm riêng trên các ảnh có vật ≥ 96 px. 11 ảnh demo được chọn vì nhiều vật tí hon nên không đại diện cho toàn VAL.

## 5b. Thử sửa đánh đổi APl: gộp theo kích thước (E015, kết quả âm)

**Ý tưởng.** Toàn ảnh mạnh với vật lớn, còn lát mạnh với vật nhỏ. Vì vậy box có √(w·h) ≥ 32 px lấy từ lượt toàn ảnh, box nhỏ hơn lấy từ lát, rồi gộp bằng NMS. Ngưỡng 32 được ghi trước khi chạy. Bước này chạy trên CPU từ file dự đoán sẵn có.

| A1-1, @100 | mAP | APs | APm | APl |
|---|---|---|---|---|
| VAL: cắt lát → gộp theo kích thước | 22,51 → 22,57 | 15,40 → 15,38 | 31,59 → 31,44 | 33,31 → **36,04** |
| Test-dev: cắt lát → gộp theo kích thước | 19,50 → **18,66** | 11,76 → 11,46 | 28,28 → **26,80** | 29,78 → 30,30 |

**Không chấp nhận.**
- Trên VAL, APl hồi phục, nhưng 5/6 mô hình giảm nhẹ mAP (tiêu chí yêu cầu mAP không thấp hơn).
- Test-dev, chỉ dùng để báo cáo, giảm 0,7–1,0 mAP ở cả 6 mô hình.

**Nguyên nhân đo được.** Trên test-dev, cắt lát *tăng* APm (27,6 → 28,3), còn trên VAL thì giảm. Test-dev có nhiều vật rất nhỏ hơn (13,0 % < 8 px so với 6,0 %), nên cả vật "vừa" theo chuẩn COCO vẫn được lợi khi phóng (cách hiểu của nhóm). Một ngưỡng cứng theo pixel vì thế không chuyển được giữa hai tập có phân bố độ cao khác nhau.

**Ý nghĩa.**
- Giới hạn này cũng giải thích vì sao test-dev được lợi từ cắt lát nhiều hơn VAL.
- Nó cho thấy giá trị của giao thức "chọn bằng VAL, test-dev một lần": nếu chỉ nhìn một seed trên VAL thì nhóm đã chấp nhận một thay đổi làm test-dev giảm 0,8 mAP.

## 5c. Giới hạn hệ số phóng: lưới 3×3 (E016, kết quả âm)

**Giả thuyết.** Trong E014, lưới 2×2 (phóng ~1,8×) giảm FN vật 8–16 px tới 37 %, nhưng vật < 8 px chỉ giảm 14 %. Phóng lên lưới 3×3 chồng lấn 20 % (~2,6×) có thể cứu tiếp nhóm < 8 px.

| A1-1, VAL, `@100` | mAP | APs | APm | APl | ARs |
|---|---:|---:|---:|---:|---:|
| Toàn ảnh (~1×, E014) | 21,79 | 13,10 | 32,93 | 36,90 | 20,55 |
| Lưới 2×2 (~1,8×, E014) | **22,51** | **15,40** | 31,59 | 33,31 | **24,30** |
| Lưới 3×3 (~2,6×, seed 2026) | 19,63 | 12,30 | 29,00 | 32,75 | 21,39 |
| Lưới 3×3 (~2,6×, seed 2027) | 19,86 | 12,97 | 28,88 | 36,11 | 22,34 |

**Kết luận: không đạt** (APs −3,1, mAP −2,9 ở cả hai seed; đã kiểm tra cửa sổ lát và số lượt suy luận để loại trừ bug). Ngay cả recall vật nhỏ (`ARs`) cũng tụt (`24,3 → 21,4`).

**Cơ chế rút ra.** Phóng ~2,6× đưa ảnh ra khỏi phân bố thang đo mà detector từng học (~1×), làm vật quá to, mờ nội suy và thiếu ngữ cảnh. Vì vậy lợi ích của cắt lát **không đơn điệu** mà có điểm tối ưu quanh ~1,8× — muốn khai thác sâu hơn phải khớp thang đo lúc train với lúc test.

## 5d. Khớp thang đo train–test: fine-tune trên ảnh lát — SF (E017, ĐẠT CẢ 2 SEED trên VAL)

**Thiết kế đối chứng tách biến.** Để tránh nhầm tác dụng của ảnh lát với việc "train thêm bước", nhóm chạy hai nhánh song song xuất phát từ cùng checkpoint `A1-1` (`k09` seed 2026 và `k13` seed 2027), cùng fine-tune 4.854 vòng (1/2 lịch gốc), khác nhau duy nhất ở tập `TILES`:
- **`SF_T` (có lát):** `train_fit + train_monitor + A1_1` + **~6.198 lát** 2×2/20 % (`src/tiles.py`, khớp đúng hình học suy luận; mỗi ảnh TRAIN lấy ngẫu nhiên 1 lát; box còn thấy ≥ 50 % diện tích giữ dương, phần nhỏ hơn gán `iscrowd` để không tạo nhãn vỡ).
- **`SF_C` (đối chứng):** `train_fit + train_monitor + A1_1`, **không có lát**.

**Tiêu chí đăng ký trước (VAL `@100`):** `SF_T` cắt lát phải hơn `SF_C` cắt lát ít nhất `+0,5 APs` và mAP giảm không quá `0,2`, lặp lại cùng chiều ở seed 2027.

| Mô hình (VAL, `@100`) | mAP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|
| `SF_C` toàn ảnh (seed 2026 / 2027) | 22,97 / 22,69 | 38,23 / 38,01 | 23,83 / 23,61 | 14,15 / 14,11 | 34,44 / 34,09 | 36,81 / 39,79 |
| **`SF_C` cắt lát 2×2 (đối chứng, s2026 / s2027)** | **23,88 / 23,82** | **39,37 / 39,38** | **25,08 / 24,70** | **16,57 / 16,72** | 33,44 / 32,98 | 34,86 / 38,02 |
| `SF_T` toàn ảnh (seed 2026 / 2027) | 23,08 / 23,07 | 38,25 / 38,13 | 24,11 / 24,10 | 13,97 / 14,03 | 34,93 / 35,05 | 41,89 / 42,48 |
| **`SF_T` cắt lát 2×2 (có lát, s2026 / s2027)** | **25,82 / 25,82** | **42,18 / 42,21** | **27,19 / 27,15** | **18,21 / 18,32** | **35,64 / 35,47** | **41,02 / 40,17** |

Ở giao thức VisDrone **`@500`**, `SF_T` cắt lát đạt **`29,24 / 29,18 mAP`**, **`50,06 / 49,96 AP50`** và **`21,86 / 21,79 APs`** (so với `SF_C` cắt lát `27,12 / 27,03 mAP` và `19,84 / 20,02 APs`).

![Đường cong hệ số phóng và SF](figs/zoom_curve.png)

**Phân tích.**
1. **Đạt vượt trội tiêu chí đặt trước ở cả 2 seed:** `SF_T` cắt lát hơn `SF_C` cắt lát trung bình **`+1,62 APs`** (`+1,64` / `+1,60`, > 3 lần ngưỡng +0,5, > 8 lần nhiễu seed) và **`+1,97 mAP`** (`+1,94` / `+2,00`), xác nhận trực tiếp giả thuyết lệch thang đo từ E016. So với baseline `C0` (`21,38 / 12,52`), tổng mức tăng đạt **`+4,44 mAP / +5,75 APs`**.
2. **Tách bạch vai trò đối chứng:** bản thân việc train thêm 4.854 vòng (`SF_C`) đã tăng `A1-1` cắt lát từ `22,51 / 15,40` lên `23,85 / 16,65`; có `SF_C` giúp khẳng định phần tăng ròng của `TILES` vẫn rất lớn (`+1,97 mAP / +1,62 APs`).
3. **Giải quyết mặt trái tụt `APm`/`APl` và giảm mạnh báo động giả (FP) của SAHI:**
   - Trên `SF_C` (không học lát), cắt lát vẫn làm `APm` giảm (`−1,0` đến `−1,1`) và `APl` giảm (`−1,8` đến `−2,0`). Trên `SF_T`, **`APm` tăng ngược lại (`34,93 → 35,64` và `35,05 → 35,47`)** và **`APl` giữ ở `41,02 / 40,17`** (hơn `SF_C` cắt lát trung bình `+4,16` điểm), trong khi chế độ toàn ảnh không bị suy giảm (`23,08 / 23,07`).
   - Đếm trực tiếp trên 11 ảnh demo (ngưỡng điểm 0,3, IoU 0,5): so với `A1-1` cắt lát (`TP 1.127`, `FP 1.711`), **`SF_T` cắt lát giữ gần nguyên lượng phát hiện đúng (`TP 1.106`) nhưng cắt giảm tới 19,5 % báo động giả (`FP 1.711 → 1.378`) ở mọi dải kích thước** (`<8 px`: `78 → 36` [−54 %], `8–16 px`: `666 → 524` [−21 %], `16–32 px`: `763 → 636` [−17 %]). Như vậy fine-tune trên lát cải thiện mạnh độ chính xác (precision) nhờ mô hình quen với nền phóng to ~1,8× và không còn sinh box giả từ mảnh vật bị cắt.
4. **Xác nhận trên `test-dev` (chạy 1 lần duy nhất cho cả 4 mô hình, 1.610 ảnh, `K27`):**

| Mô hình (`test-dev`, `@100`) | full mAP / APs / APl | **sliced mAP / AP50 / APs / APm / APl** | **sliced `@500` mAP / AP50 / APs** |
|---|---|---|---|
| `C0` toàn ảnh (E014) | 17,49 / 8,44 / 34,17 | 19,13 / 33,10 / 11,25 / — / — | 20,69 / — / 12,73 |
| `A1-1` s2026 (E014) | 17,65 / 8,81 / 34,46 | 19,50 / 33,61 / 11,76 / 28,28 / 29,78 | 21,13 / — / 13,30 |
| `SF_C` (đối chứng, s2026 / s2027) | 18,17 / 9,14 / 33,17 · 18,27 / 9,26 / 34,07 | 20,00 / 34,37 / 12,22 / 29,07 / 31,56 · 20,13 / 34,56 / 12,35 / 29,17 / 31,16 | 21,62 / 38,50 / 13,76 · 21,77 / 38,69 / 13,90 |
| **`SF_T` (có lát, s2026 / s2027)** | **18,60 / 9,19 / 39,46 · 18,57 / 9,07 / 39,10** | **21,21 / 36,39 / 12,69 / 30,82 / 35,17 · 21,26 / 36,46 / 12,68 / 30,94 / 36,69** | **22,84 / 40,47 / 14,27 · 22,89 / 40,64 / 14,31** |

- Trung bình 2 seed trên `test-dev @100`, `SF_T` cắt lát đạt **`21,24 mAP / 12,69 APs`** — vượt đối chứng `SF_C` (`20,07 / 12,29`) ròng **`+1,17 mAP / +1,96 AP50 / +0,40 APs / +1,76 APm / +4,57 APl`**, và vượt baseline `C0` toàn ảnh tới **`+3,75 mAP / +4,25 APs`**. Lưu ý trên `test-dev` tỷ lệ vật `< 8 px` gấp đôi VAL (13 % vs 6 %), nên `ARs` gần như đi ngang (`22,48` vs `22,39`) còn đóng góp chính của `SF_T` là tăng mạnh precision và phục hồi `APm`/`APl`.

## 5e. Ablation biến đổi riêng của TV1: lọc mép & gộp hộp (E019) và chọn lát `SAGE-SF` / nhãn biên (E018, E020)

**1. Ablation phần suy luận (E019, VAL `@100`, 2 seed `SF_T`, `K27`):**

| Chế độ suy luận (`SF_T`, VAL `@100`) | s2026 mAP / AP75 / APs | s2027 mAP / AP75 / APs | TB 2 seed (mAP / APs) | Δ vs mặc định |
|---|---|---|---|---|
| **`sliced` (NMS 0,6 + lọc mép 2 px) [mặc định]** | **25,82 / 27,19 / 18,21** | **25,82 / 27,15 / 18,32** | **25,82 / 18,27** | — |
| `sliced_noedge` (tắt `keep_mask_internal_edge`) | 25,37 / 26,76 / 17,89 | 25,35 / 26,49 / 18,05 | 25,36 / 17,97 | **−0,46 mAP / −0,30 APs** |
| `sliced_nmm` (SAHI GreedyNMM union box) | 22,67 / 22,15 / 16,15 | 22,76 / 22,28 / 16,59 | 22,72 / 16,37 | **−3,10 mAP / −1,90 APs (−4,95 AP75)** |
| `sliced_wbf` (Weighted Boxes Fusion) | 25,88 / 27,08 / 18,17 | 25,93 / 27,10 / 18,50 | 25,91 / 18,34 | +0,09 mAP / +0,07 APs (không đạt ngưỡng) |

- **Lọc mép trong (`keep_mask_internal_edge`)** do TV1 thiết kế cứu nhất quán **`+0,46 mAP / +0,30 APs`** (> 2× nhiễu seed) trên cả 2 seed nhờ chặn box cụt dọc 4 đường cắt nội bộ trước khi gộp.
- **`GreedyNMM` (union box) của SAHI** làm tụt mạnh `−3,10 mAP` và đặc biệt **`−4,95 AP75`** vì phép lấy hộp bao ngoài làm phình box trong cảnh UAV đông vật xếp sát nhau; còn `WBF` chỉ nhỉnh hơn `+0,09 mAP` (dưới ngưỡng đăng ký trước `+0,3` trên cả 2 seed) nên nhóm giữ nguyên `NMS 0,6 + lọc mép 2 px`.

**2. Biến đổi phía huấn luyện trên SF: chọn lát `SAGE_SF` / `DENS_SF`, nhãn biên `SF_NAIVE` & giới hạn bão hòa `DENS_NAIVE` (E018, E020, E021 — ĐỦ 2 SEED VAL & TEST-DEV, `K28`–`K32`):**

| Biến thể SF (`sliced 2×2`, +4.854 vòng từ `A1-1`) | **VAL `@100` TB 2 seed** (`mAP / APs / APl`) | **VAL `@500`** (`mAP / APs`) | **Test-dev `@100` TB 2 seed** (`mAP / APs / APl`) | **Test-dev `@500`** (`mAP / APs`) |
|---|---|---|---|---|
| `SF_C` (đối chứng, không lát) | 23,85 / 16,65 / 36,44 | 27,08 / 19,93 | 20,07 / 12,29 / 31,36 | 21,70 / 13,83 |
| `SF_T` (random, `iscrowd` 0,5) | 25,82 / 18,27 / 40,60 | 29,21 / 21,83 | 21,24 / 12,69 / 35,93 | 22,87 / 14,29 |
| `SF_NAIVE` (random, `naive` 0,1) | 26,18 / 18,63 / 41,85 | 29,50 / 22,07 | 21,29 / 12,80 / 35,26 | 22,92 / 14,41 |
| `SAGE_SF` (①+③, `iscrowd` 0,5, `ρ=0,25`) | 26,26 / 18,87 / 42,39 | **29,67 / 22,50** | 21,28 / 12,84 / 37,17 | 22,92 / 14,47 |
| **`DENS_SF` (`density`, `iscrowd` 0,5, `ρ=0,25`) ★** | **26,29 / 18,90 / 41,63** | 29,66 / 22,41 | **21,31 / 12,80 / 37,55** | **22,94 / 14,40** |
| `DENS_NAIVE` (`density` + `naive` 0,1, E021) | 26,23 / 18,83 / 41,00 | 29,67 / 22,41 | *(không chạy — bão hòa VAL)* | — |

- **Chọn lát không đồng đều có khám phá `ρ = 0,25` (`DENS_SF` và `SAGE_SF`) thắng chọn lát ngẫu nhiên kiểu SAHI-SF (`SF_T`) trên cả 2 seed VAL:**

![Tách biến huấn luyện SF và suy luận](figs/sf_ablation_2seed.png)

- `SAGE_SF` tăng **`+0,44 mAP / +0,61 APs`** (s2026 `+0,42 APs`, s2027 `+0,79 APs`), còn `DENS_SF` tăng **`+0,47 mAP / +0,63 APs`** (s2026 `+0,57 APs`, s2027 `+0,69 APs`), mà **không tốn thêm bước học hay giây GPU nào** (vẫn 4.854 vòng, ~2.830 s) nhờ bỏ ~273 lát rỗng và tăng `+65 %` lượng box dương (`+86–93 %` vật tiny `< 16 px`). Trên 11 ảnh demo (`score ≥ 0,3`, `IoU ≥ 0,5`), `DENS_SF` cắt lát đạt `TP 1.122 / FP 1.363 / FN 770` — vừa **giảm `20,3 %` FP** so với `A1-1` cắt lát (`1.711 → 1.363`) vừa **gỡ lại `+16 TP`** (`1.106 → 1.122`, giảm FN nhóm `8–16 px` từ `359 → 347`) và giảm tiếp FP vật `≥ 32 px` (`182 → 162`) so với `SF_T`.
- **Tách biến mật độ (E020) khẳng định quy luật thống nhất xuyên suốt toàn đồ án:** `SAGE_SF` và `DENS_SF` ngang nhau trên cả VAL (`26,26` vs `26,29`) lẫn `test-dev` (`21,28` vs `21,31`) vì trong lưới 2×2 chỉ có 4 góc nên 2 cách chọn trùng nhau `87,2 %` số ảnh — song song hoàn toàn với vòng 1× (`A1-1 ≈ A1-3 > R1`). Theo nguyên lý tinh giản (*Occam's razor*), **`DENS_SF`** được chốt vì không cần bảng lỗi phụ `R0_fit`.
- **Ablation nhãn biên `iscrowd` (E018a) và điểm bão hòa (E021):** trên lát ngẫu nhiên, `SF_NAIVE` (`min_vis=0,1`) thắng `SF_T` trên cả 2 seed VAL (`+0,36 mAP / +0,37 APs`) vì bộ lọc mép trong `keep_mask_internal_edge` (E019a, `+0,46 mAP`) đã chặn box cụt lúc suy luận; tuy nhiên trên `test-dev`, `SF_NAIVE` bị tụt `APl` (`35,26` vs `37,55` của `DENS_SF`). Khi ghép `density` + `naive` (E021 `DENS_NAIVE`), VAL đạt `26,23 / 18,83` — bão hòa vì mật độ nhãn dương đã đạt `193,2k` box/lượt và tỷ lệ box cắt biên chỉ còn `4,2 %`.
- **Nhận xét trung thực về độ chênh VAL vs `test-dev`:** trên `test-dev`, lợi ích ròng của `DENS_SF` trên `SF_T` thu hẹp về `mAP`/`APs` (`+0,07 / +0,11`) nhưng vẫn tăng mạnh **`+1,62 APl`** (`35,93 → 37,55`, cả 2 seed `37,39` & `37,71`). Lý do khớp D0: `VAL` đông vật (`70,7` vật/ảnh) gần phân bố lát dày đặc hơn `test-dev` (`46,6` vật/ảnh, 13 % vật `< 8 px`).

## 6. Hạn chế, nhận xét và kết luận

**Hạn chế.**
- Bộ sinh Copy-Paste không tạo ngoại hình/ánh sáng mới, nên chưa kiểm chứng được ① và ③ với bộ sinh khuếch tán như UAVGen (FLUX + ControlNet).
- Suy luận cắt lát tốn thời gian ×1,9–2,6 so với suy luận toàn ảnh; gộp theo ngưỡng kích thước cứng không chuyển được giữa VAL và test-dev (E015).
- Các kết luận dựa trên một họ detector (`GFL-R50-FPN`) và 2 seed (nhiễu đo được `±0,2`).

**Nhận xét và kết luận (phần TV1 — ĐÃ KHÓA THÍ NGHIỆM).**
- **Quy luật thống nhất ở cả hai thang đo (1× và 1,8×):** trong cùng số bước học, chọn vùng/lát hướng mật độ (`A1-1` ở 1×, `DENS_SF` ở 1,8× có `ρ=0,25`) luôn vượt chọn ngẫu nhiên (`R1`, `SF_T`), còn các trọng số phức tạp hơn (① SC-FRS, ③ EADA) nằm trong nhiễu seed so với mật độ thuần.
- **Chuỗi kết quả âm giàu tính chẩn đoán:** ①/③/NWD ở 1× chạm trần `APs ≈ 13`; E015 (ngưỡng kích thước cứng hại test-dev `−0,8`); E016 (lưới 3×3 tụt `−3,1 APs`); E019 (SAHI `GreedyNMM` tụt `−3,10 mAP`, `−4,95 AP75`); E018a (bác giả thuyết `iscrowd` biên lát khi có lọc mép lúc test); và E021 (`DENS_NAIVE` bão hòa ở `~193k` box/lượt) — mọi kết quả âm đều có cơ chế định lượng rõ ràng.
- **Cấu hình chốt của TV1:** `DENS_SF + cắt lát 2×2` (NMS 0,6 + lọc mép trong 2 px), TB 2 seed:
  - VAL `@100`: `26,29 mAP / 18,90 APs` (`@500`: `29,66 / 22,41`).
  - Test-dev `@100`: `21,31 mAP / 12,80 APs` (`@500`: `22,94 / 14,40`).
- **Phải đọc kèm bảng phân rã (`RESULTS.md`).** Mức `+4,91 / +3,82` so với `C0` gồm:
  - dữ liệu mật độ (FRE-DP);
  - SAHI cắt lát khi suy luận và khi fine-tune;
  - train thêm 50 % bước;
  - và chỉ `+0,47` (VAL) / `+0,07` (test-dev) từ phần chọn lát của TV1.
  Chi phí: 1,5× bước train, khoảng 2× suy luận.
- **① và ③ không vượt cái có sẵn** (chọn theo mật độ theo ý tưởng FRE-DP). Đây là kết quả âm, dùng để chẩn đoán.
- **Đối chiếu bài báo (E027–E028):** chấm cùng giao thức với UAVGen thì C0 = `23,03` (bài báo `24,5`). Baseline 2 seed `23,06`; thử LR của bài báo còn giảm (`21,11`), nên chưa tái lập được `24,5`. Mức tăng nhờ dữ liệu của nhóm (A1-1 +0,4; UAVGen-lite `LITE_DENS` +0,35, kết quả âm theo tiêu chí E028) thấp hơn UAVGen (+1,4). Chi tiết ở `RESULTS.md` và mục 4.5 bản Word.

## 7. Tái lập

```bash
# Suy luận toàn ảnh + cắt lát, chấm @100/@500 (trên Kaggle, đính kèm output kernel chứa checkpoint)
python -m kaggle.runner --stages env,infer --models A1_1=runs/A1_1/work/*.pth \
       --infer-splits val,testdev --infer-modes full,sliced
python scripts/plot_sliced_results.py --root <thư mục output> --out reports/tv1/figs/e014_aps_sliced.png
python demo/app.py --artefacts demo/artefacts.json      # demo CPU
```

Kiểm thử đơn vị: `tests/test_sliced_eval.py` (cửa sổ lát, bộ lọc mép, cắt top-K theo ảnh).
