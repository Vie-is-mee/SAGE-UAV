# E030: Chấm lại theo giao thức UAVGen và so chi phí (VAL, 08/12/2026)

Số liệu đo lấy từ `reports/group/E030_uavgen_cost_compare.json`, tạo bằng `scripts/e030_collect.py`. Số của UAVGen là `PAPER-REF` (arXiv 2604.02966), nhóm không đo lại.

## 1. Thiết lập

- **Tập chấm.** VisDrone2019-DET VAL, 548 ảnh. Đây là tập dùng để chọn mô hình; nhóm không chọn trên test-dev.
- **Giao thức** (bám UAVGen, Phụ lục A.3):
  - NMS IoU 0,5 trong mô hình (`--model-nms 0.5`); ngưỡng điểm 0,05.
  - Tối đa 3.000 hộp/ảnh ở mọi bước: đầu ra thô (`--raw-max-per-img 3000`), sau gộp (`--keep 3000`), và lúc chấm.
  - Chế độ cắt lát gộp bằng NMS 0,5.
  - Chấm bằng COCOeval mặc định của pycocotools (maxDets 100 cho mỗi cặp ảnh × lớp).
- **Không huấn luyện lại.** Mỗi mô hình dùng đúng checkpoint đã có, chỉ suy luận lại:

  | Mô hình | Checkpoint |
  |---|---|
  | C0 | `k05-c0/iter_9708` |
  | A1-1 | `k09-a1-1/iter_9708` |
  | A1-1 s2027 | `k13-a1-1-s2027/iter_9708` |
  | DENS_SF (2 seed) | `k30-e020-dens-sf/iter_4854` |
  | SAGE_FINAL_SF | `k40-int-final/iter_4854` |

- **Hai chế độ suy luận.**
  - *Toàn ảnh*: 1 lượt chạy mô hình mỗi ảnh.
  - *Cắt lát*: lưới 2×2, chồng 20 %, cộng 1 lượt toàn ảnh, tổng 5 lượt mỗi ảnh; lọc hộp sát mép trong 2 px; gộp bằng NMS 0,5.
- **Đo chi phí.**
  - Mỗi job chạy trên 2 GPU T4; mỗi GPU xử lý một nửa tập (274 ảnh).
  - Thời gian mỗi ảnh đo bằng `torch.cuda.synchronize()` cộng `perf_counter`, bỏ 5 ảnh khởi động đầu.
  - Bộ nhớ là `torch.cuda.max_memory_allocated` và `max_memory_reserved`.
- **Trần 3.000 hộp không chặn ảnh nào.**
  - Toàn ảnh: nhiều nhất 401 hộp/ảnh.
  - Cắt lát: nhiều nhất 1.313 hộp/ảnh, nhưng 453–523 trên 548 ảnh vượt 500 hộp. Vì vậy các số cắt lát chấm trước đây với trần 500 hộp/ảnh (E027–E029) bị thấp hơn một chút.

## 2. (a) So sánh cải tiến dữ liệu ở cùng ngân sách

Điều kiện chung: cùng 9.708 bước huấn luyện, suy luận toàn ảnh, không fine-tune thêm.

| Mô hình | mAP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|
| C0 (chỉ ảnh thật, s2026) | 23,04 | 40,35 | 23,16 | 14,02 | 34,25 | 42,08 |
| A1-1 (Copy-Paste mosaic mật độ, s2026) | 23,62 | 41,33 | 23,74 | 14,54 | 35,12 | 38,44 |
| A1-1 s2027 | 23,32 | 40,90 | 23,51 | 14,64 | 34,58 | 39,95 |
| **A1-1 − C0** (s2026 / s2027) | +0,58 / +0,28 | +0,98 / +0,55 | +0,58 / +0,35 | +0,52 / +0,62 | +0,87 / +0,33 | −3,64 / −2,13 |
| *UAVGen, bài báo: Real only → +UAVGen* | *24,5 → 25,9 (+1,4)* | *42,1 → 44,8 (+2,7)* | *24,5 → 26,0 (+1,5)* | *15,4 → 16,7 (+1,3)* | *không lấy* | *không lấy* |

Cách đọc bảng:
- Mosaic Copy-Paste của nhóm tăng khoảng **+0,3 đến +0,6 mAP** và **+0,5 đến +0,6 APs** so với C0, nhưng giảm APl.
- UAVGen báo +1,4 mAP / +1,3 APs. Về mAP, mức tăng của nhóm chỉ bằng khoảng 1/5 đến 2/5 mức đó; về APs thì khoảng 2/5 đến 1/2.
- C0 ở đây chỉ có 1 seed. E029 đo C0 seed 2027 lệch +0,06 mAP so với C0 seed 2026.

## 3. (b) So sánh toàn hệ thống

Toàn hệ thống gồm fine-tune trên lát và suy luận cắt lát. Ngân sách khác (a): thêm 4.854 bước fine-tune (+50 % số bước) và 5 lượt suy luận mỗi ảnh.

| Mô hình | Chế độ | mAP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|---|
| C0 | cắt lát | 25,29 | 44,84 | 24,98 | 17,84 | 34,59 | 38,26 |
| A1-1 | cắt lát | 25,79 | 45,91 | 25,27 | 18,64 | 34,85 | 35,59 |
| A1-1 s2027 | cắt lát | 25,53 | 45,53 | 24,97 | 18,53 | 34,42 | 38,03 |
| DENS_SF (A1-1 + fine-tune lát mật độ) | toàn ảnh | 25,19 | 43,01 | 25,69 | 15,53 | 37,39 | 45,40 |
| DENS_SF | cắt lát | 29,71 | 51,21 | 29,92 | 22,21 | 39,14 | 44,06 |
| DENS_SF s2027 | toàn ảnh | 24,97 | 43,02 | 25,25 | 15,75 | 37,13 | 44,99 |
| DENS_SF s2027 | cắt lát | 29,51 | 51,00 | 29,62 | 22,45 | 38,76 | 42,18 |
| SAGE_FINAL_SF (1 seed) | toàn ảnh | 25,06 | 43,05 | 25,55 | 15,64 | 37,23 | 43,18 |
| **SAGE_FINAL_SF (1 seed)** | **cắt lát** | **29,92** | **51,47** | **30,29** | **22,58** | **39,40** | **40,94** |

Mức tăng so với C0 (mAP / APs):

| So sánh | Chế độ | Mức tăng |
|---|---|---|
| DENS_SF − C0 | toàn ảnh | +2,15 / +1,51 (s2026); +1,93 / +1,73 (s2027) |
| DENS_SF − C0 | cùng cắt lát | +4,42 / +4,37 (s2026); +4,22 / +4,61 (s2027) |
| SAGE_FINAL_SF − C0 | cùng cắt lát | +4,63 / +4,74 |

Bảng này **không** so được thẳng với +1,4 của UAVGen. UAVGen giữ nguyên lịch huấn luyện và chỉ suy luận 1 lượt; hệ thống của nhóm thêm bước fine-tune và suy luận nhiều lượt. Chỉ nên đọc như sau: "với chi phí huấn luyện khoảng 1,5 lần và chi phí suy luận khoảng 5 lần, toàn hệ thống đạt 29,5–29,9 mAP trên VAL theo giao thức của bài báo".

## 4. Chi phí đo được (Kaggle, GPU T4)

### Suy luận

Đo trên 1 GPU T4, VAL; mỗi job chia 2 GPU.

| Mô hình | Toàn ảnh, trung vị s/ảnh (GPU0 / GPU1) | Cắt lát, trung vị s/ảnh (GPU0 / GPU1) | Bộ nhớ GPU đỉnh (cấp phát / dự trữ) |
|---|---|---|---|
| C0 | 0,188 / 0,185 \* | 0,608 / 0,575 | 433 / 568 MB |
| A1-1 | 0,172 / 0,171 \* | 0,607 / 0,598 | 433 / 568 MB |
| A1-1 s2027 | 0,122 / 0,121 | 0,617 / 0,602 | 433 / 568 MB |
| DENS_SF | 0,149 / 0,150 \* | 0,603 / 0,620 | 433 / 568 MB |
| DENS_SF s2027 | 0,121 / 0,123 | 0,605 / 0,625 | 433 / 568 MB |
| SAGE_FINAL_SF | 0,120 / 0,120 | 0,622 / 0,607 | 433 / 568 MB |

\* Đây là mô hình chạy đầu tiên trong job, nên thời gian có thể còn lẫn phần khởi động GPU dù đã bỏ 5 ảnh đầu. Cả 6 mô hình cùng kiến trúc GFL-R50-FPN, nên:
- toàn ảnh ổn định ở khoảng **0,12 s/ảnh**;
- cắt lát khoảng **0,60 s/ảnh**, tức khoảng 5 lần, đúng với 5 lượt chạy mô hình;
- bộ nhớ khi suy luận như nhau ở mọi mô hình.

Số trong cột cắt lát là thời gian cả pipeline: 5 lượt chạy mô hình cộng phần gộp NMS.

### Huấn luyện

Thời gian dưới đây là cả job huấn luyện, gồm cả lượt chấm VAL trong job, trên 2×T4 với batch 4/GPU. Bộ nhớ lấy từ log mmengine.

| Mô hình | Các giai đoạn | Thời gian | Bộ nhớ đỉnh mỗi GPU | So với C0 |
|---|---|---|---|---|
| C0 | 9.708 bước | 5.462,2 s (1,52 h) | 5.004 MB | 1,00× |
| A1-1 | 9.708 bước | 5.412,3 s | 5.006 MB | ≈1,0× |
| A1-1 s2027 | 9.708 bước | 5.487,2 s | 5.007 MB | ≈1,0× |
| DENS_SF | A1-1 (5.412,3 s) + fine-tune 4.854 bước (2.717,8 s) | 8.130,1 s (2,26 h) | — | 1,49× |
| DENS_SF s2027 | A1-1 s2027 (5.487,2 s) + fine-tune (2.711,7 s) | 8.198,9 s | — | 1,50× |
| SAGE_FINAL_SF | SAGE_INT_B2v2_A1_1 (5.707,6 s) + fine-tune (2.879,8 s) | 8.587,4 s (2,39 h) | 5.008 MB | 1,57× |

### Sinh dữ liệu

Kernel `k03` chạy **chỉ trên CPU**, không bật GPU.

- **Mosaic Copy-Paste A1-1:** 750 ảnh trong 108,1 s, tức khoảng 0,14 s/ảnh.
  - 7.478 vật được dán, 22 lần dán lỗi.
  - Chép theo 168.089 hộp ảnh thật; 28.249 hộp bị mép ô cắt nên chuyển sang `iscrowd`.
  - Riêng bước chọn vùng theo mật độ mất 5,2 s.
  - Cả giai đoạn sinh cho 4 bộ dữ liệu mất 629,7 s.
- **Lát mật độ cho DENS_SF:** 6.471 lát trong 38 s, CPU.

## 5. Chi phí của UAVGen (theo bài báo, nhóm không đo lại)

| Hạng mục | Bài báo ghi | Nhận xét |
|---|---|---|
| Fine-tune bộ sinh | Mục 4.1: "60K iterations, batch size 8, on one NVIDIA A800 GPU". Phụ lục A.1: "30k steps". | Hai chỗ trong bài **mâu thuẫn**. Chỉ ControlNet và bộ mã hóa layout được fine-tune; FLUX.1-dev, text encoder và VAE đóng băng. **Bài không công bố tổng số giờ GPU.** |
| Sinh ảnh | Phụ lục C: "We evaluated inference time on a single NVIDIA H20 GPU. UAVGen takes 8.8 seconds per image for the synthesis process, while AeroGen takes 3.1 seconds per image." | Đo trên H20. |
| Số ảnh sinh | Phụ lục A.2: "generated 18,649 image patches with VPC-DM, which were merged into 738" ảnh | Không rõ 8,8 s tính cho mỗi patch hay mỗi ảnh đã ghép: 18.649 × 8,8 s ≈ **45,6 h** H20, còn 738 × 8,8 s ≈ **1,8 h** H20. |
| Detector | GFL-R50-FPN, 12 epoch, 1 lượt suy luận | Chi phí suy luận ngang chế độ toàn ảnh của nhóm, vì cùng kiến trúc. |

**So sánh chi phí sinh dữ liệu:**
- Nhóm: khoảng 0,14 s/ảnh trên CPU, không cần GPU và không cần fine-tune bộ sinh.
- UAVGen: 8,8 s/ảnh (hoặc mỗi patch) trên H20, chưa tính phần fine-tune ControlNet 30K–60K bước trên A800.

Đổi lại, ở cùng ngân sách huấn luyện detector, mức tăng của nhóm nhỏ hơn: khoảng +0,3 đến +0,6 mAP, so với +1,4 của UAVGen. Hai số này không đo trên cùng một baseline. Baseline của nhóm là 23,04, còn của bài là 24,5; khoảng chênh 1,4 mAP chưa giải thích được (E029, G1).

## 6. Hạn chế

- SAGE_FINAL_SF chỉ có 1 seed. C0 trong E030 chỉ có 1 seed. Không có kiểm định thống kê mới trong E030; khoảng tin cậy bootstrap xem ở E029.
- Thời gian huấn luyện tính cả lượt chấm trong job. Thời gian suy luận đo trên Kaggle T4, nơi máy dùng chung nên có dao động.
- Mọi số trong báo cáo này là trên VAL. E030 không chấm lại test-dev.
- Về chế độ cắt lát:
  - Số xấp xỉ bằng CPU (dự đoán cũ NMS 0,6, trần 500 hộp/ảnh, thêm NMS 0,5 sau) thấp hơn E030 0,15–0,22 mAP. Kết luận không đổi.
  - Cột `@500` trong `reports/tv1/RESULTS.md` (ví dụ DENS_SF trung bình 2 seed 29,66 / APs 22,41) là giao thức riêng của nhóm (NMS 0,6, trần 500 hộp/ảnh). Không trộn số đó với số E030.
  - Câu "trần 3.000 hộp không tạo khác biệt" trong `reports/tv1/paper_protocol.json` chỉ đúng cho chế độ toàn ảnh (1 lượt).

## 7. Minh chứng

- **Kaggle, kernel riêng tư, xem được khi có quyền:**
  - Suy luận E030: `nguyenminhtric/cs331-sage-k46-e030-c0`, `khiemvn/cs331-sage-k47-e030-a11-final`, `nguyenky2k6/cs331-sage-k48-e030-dens`.
  - Huấn luyện: `nguyenminhtric/cs331-sage-k05-c0`, `khiemvn/cs331-sage-k09-a1-1`, `khiemvn/cs331-sage-k13-a1-1-s2027`, `nguyenky2k6/cs331-sage-k30-e020-dens-sf`, `khiemvn/cs331-sage-k40-int-final`.
  - Sinh dữ liệu: `trichh/cs331-sage-k03-gen-a1`.
- **Mã nguồn:**
  - `src/sliced_infer.py`: thêm `--model-nms`, `--score-thr`, `--raw-max-per-img` và phần đo thời gian, bộ nhớ.
  - `kaggle/runner.py`: thêm `--infer-model-nms`, `--infer-score-thr`, `--infer-raw-max`, `--infer-keep`, `--infer-merge-nms`.
  - `scripts/e030_collect.py`: chấm và tổng hợp số liệu.
- **Lệnh runner dùng cho E030:** `--stages env,infer --infer-splits val --infer-modes full,sliced --infer-model-nms 0.5 --infer-score-thr 0.05 --infer-raw-max 3000 --infer-keep 3000 --infer-merge-nms 0.5`.
- **Bài báo:** UAVGen, arXiv 2604.02966 (Mục 4.1; Phụ lục A.1, A.2, A.3, C).
