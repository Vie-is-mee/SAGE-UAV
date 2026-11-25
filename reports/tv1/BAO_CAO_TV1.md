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

  Hàm mục tiêu là phủ có trọng số, thưởng lớp mới, phạt trùng lặp và phạt cắt ngang khung. Lời giải bằng *lazy greedy*. Phần phủ thuần là hàm monotone submodular nên có bảo đảm (1 − 1/e). Hai số hạng phạt phá tính chất này; đây là đánh đổi có chủ ý và được đo bằng ablation.
- **③ EADA (phân bổ theo lỗi).**
  - Huấn luyện R0_fit trên TRAIN-FIT, đo lỗi ngoài mẫu trên TRAIN-MONITOR (chia theo chuỗi video để tránh rò rỉ).
  - Làm mượt tỷ lệ lỗi theo ô (lớp × kích thước) bằng tiên nghiệm Beta.
  - Phân bổ ngân sách ảnh sinh theo lỗi, có giữ ρ = 25 % phân bố tự nhiên và có trần cho mỗi ô.

**Bộ sinh.** Không đủ tài nguyên cho FLUX/ControlNet (~12 tỷ tham số, T4 16 GB), nên nhóm dùng Copy-Paste có kiểm soát trên mosaic 3×5 ô 256 px. Đây là bộ sinh thay thế; đóng góp của TV1 nằm ở bước chọn và phân bổ, độc lập với loại bộ sinh.

## 2. Giao thức thực nghiệm

| Mục | Thiết lập |
|---|---|
| Detector | GFL-R50-FPN (MMDetection 3.3.0), train từ đầu T = 9.708 vòng, 2×T4, seed 2026 (seed 2027 để kiểm nhiễu) |
| Dữ liệu | TRAIN 6.471 ảnh (FIT 5.474 / MONITOR 997 theo chuỗi), VAL 548 ảnh, test-dev 1.610 ảnh |
| Ignore / others | Ghi thành `iscrowd = 1` cho cả 10 lớp, gần bộ chấm VisDrone |
| Dữ liệu sinh | 750 mosaic **thay** lượt xem ảnh thật (tổng số bước giữ nguyên, chi phí tính toán như nhau) |
| Đối chứng | C0 (chỉ ảnh thật), R1 (vùng ngẫu nhiên), A1-1 (vùng theo mật độ ≈ FRE-DP) |
| Chấm | COCO @100 (bảng chính) và @500 (giao thức toolkit VisDrone) |
| Chọn cấu hình | Chỉ trên VAL. Test-dev chạy một lần ở cuối, báo cáo cho mọi mô hình |
| Tiêu chí thắng | Ghi vào nhật ký **trước** khi chạy. Chênh < 0,5 thì bắt buộc lặp seed |

Nhiễu seed đo được khoảng 0,2 mAP/APs (A1-1: 21,8 và 21,6; A1-3: 21,7 cả hai seed).

## 3. Kết quả phía huấn luyện (VAL, @100)

| Run | Mô tả | mAP | AP50 | APs | Kết luận |
|---|---|---|---|---|---|
| C0 | baseline | 21,4 | 35,8 | 12,5 | — |
| R1 | vùng ngẫu nhiên | 21,3 | 35,9 | 12,7 | dữ liệu sinh chọn bừa không giúp |
| A1-1 | vùng theo mật độ (≈ FRE-DP) | 21,8 | 36,5 | 13,1 | +0,4 mAP / +0,6 APs so với C0 |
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

**Nguyên nhân đo được.** Trên test-dev, cắt lát *tăng* APm (27,6 → 28,3), còn trên VAL thì giảm. Test-dev chụp cao hơn, nên vật "vừa" theo chuẩn COCO vẫn được lợi khi phóng. Một ngưỡng cứng theo pixel vì thế không chuyển được giữa hai tập có phân bố độ cao khác nhau.

**Ý nghĩa.**
- Giới hạn này cũng giải thích vì sao test-dev được lợi từ cắt lát nhiều hơn VAL.
- Nó cho thấy giá trị của giao thức "chọn bằng VAL, test-dev một lần": nếu chỉ nhìn một seed trên VAL thì nhóm đã chấp nhận một thay đổi làm test-dev giảm 0,8 mAP.

## 6. Hạn chế và hướng tiếp

- Bộ sinh Copy-Paste không tạo ngoại hình mới. Vì vậy chưa kiểm chứng được ① và ③ với bộ sinh khuếch tán như UAVGen.
- Gộp kết quả cắt lát bằng NMS làm giảm APl. Gộp theo ngưỡng kích thước cứng đã thử nhưng không đạt (mục 5b). Hướng còn lại: ngưỡng thích nghi theo phân bố kích thước của từng ảnh, hoặc gộp mềm (NMM/WBF).
- Phóng mạnh hơn bằng lưới 3×3 (~2,6×) làm APs *giảm* từ 15,4 xuống 12,3 (E016). Lợi ích của cắt lát có điểm tối ưu khoảng 1,8× khi detector chỉ được train ở một thang đo. Hướng tiếp là fine-tune trên lát để thang đo lúc train và lúc test khớp nhau.
- Các kết luận dựa trên 2 seed và một detector (GFL-R50).

## 7. Tái lập

```bash
# Suy luận toàn ảnh + cắt lát, chấm @100/@500 (trên Kaggle, đính kèm output kernel chứa checkpoint)
python -m kaggle.runner --stages env,infer --models A1_1=runs/A1_1/work/*.pth \
       --infer-splits val,testdev --infer-modes full,sliced
python scripts/plot_sliced_results.py --root <thư mục output> --out reports/tv1/figs/e014_aps_sliced.png
python demo/app.py --artefacts demo/artefacts.json      # demo CPU
```

Kiểm thử đơn vị: `tests/test_sliced_eval.py` (cửa sổ lát, bộ lọc mép, cắt top-K theo ảnh).
