# Lộ trình Dài hạn Thống nhất — CS331 SAGE-UAV V3 (16/12 → 30/12/2026)

> **Trạng thái:** Đồng thuận kỹ thuật sau 2 vòng phản biện trực tiếp giữa **Antigravity** và **Codex (`gpt-6.3-astra`, reasoning low — phiên fork `01a27e27-a105-7ab0-b1a4-c160b76c7e91` từ phiên gốc `01a268ac`)**, đối chiếu trực tiếp mã nguồn, nhật ký `LICH_SU_THUC_NGHIEM.md`, JSON thực nghiệm và kiểm toán CPU cục bộ (`sage-uav/kaggle/v3/stage1_cpu_audit.py`).
> **Cần quyết định của người dùng (TV1 & TV2):** xác nhận chính thức phân công TV1/TV2 và phê duyệt phạm vi Modal A100 khi đến Giai đoạn 3 (nếu kích hoạt).

---

## 1. Xác nhận ngữ cảnh & 4 ranh giới khoa học khóa cứng

1. **Hướng đi V3 (từ 15/12/2026):** Tạm dừng nhánh sinh ảnh AnyDoor V2 (dừng vì rào cản khả thi & chất lượng vật nhỏ; *không tuyên bố đã chứng minh AnyDoor làm giảm AP vì chưa train detector từ ảnh đó*). Tập trung trục **model-centric / training-centric** trên **VisDrone2019-DET** với nền đối chứng **GFL–ResNet50–FPN** (MMDetection 3.3.0).
2. **Thước đo chính & phụ:**
   - **Chính:** VAL 548 ảnh, `sliced 2×2` (**5 lượt/ảnh**), **`@100`** (COCOeval), trung bình 2 seed (`2026` & `2027`). Mục tiêu nội bộ tham vọng (Mức A): vượt V1 `DENS_SF` (`26,29 mAP / 18,90 APs`) tối thiểu **`+3,0 mAP / +4,0 APs`** (`≥ 29,29 mAP / ≥ 22,90 APs`).
   - **Phụ / Mở rộng:** `@500` (bổ sung cho cảnh đông; **không bao giờ dùng `@500` để tuyên bố vượt mốc đã đặt ở `@100`**, và không đồng nhất với official VisDrone toolkit); `1 lượt full` (chất lượng detector đơn lẻ); `10 lượt 2 tỷ lệ` (trần hiệu năng mở rộng). Ghi rõ `5 lượt 2000×1200` tốn ~`2,25×` diện tích ảnh so với `5 lượt 1333×800`.
3. **Định vị trung thực về checkpoint xuất phát `K09`:** Mọi nhánh fine-tune `4.854` vòng từ `K09` (`A1_1 iter_9708.pth`) đều được trình bày là **thích nghi detector từ cùng một checkpoint GFL đã huấn luyện trên VisDrone**, không mô tả là huấn luyện 12 epoch từ đầu của từng kiến trúc.
4. **Thống kê & cổng `test-dev`:**
   - VAL dùng phát triển phương pháp (ghi nhận trung thực rủi ro selection bias).
   - Seed `2027` (từ `A1_1_s2027`) kiểm tra lặp lại; **không gộp 548 ảnh × 2 seed thành 1.096 mẫu độc lập**.
   - Paired image-level bootstrap (kèm cluster bootstrap theo chuỗi video nếu tách nhóm tin cậy) + báo độ lệch giữa 2 seed.
   - `test-dev`: chỉ mở **1 đợt xác nhận cuối** sau khi khóa cấu hình trên VAL (không tuyên bố `test-dev` hoàn toàn chưa từng quan sát vì lịch sử V1).

---

## 2. Kết quả phản biện & kiểm toán CPU cho Giai đoạn 0–1 (`E195–E198`)

### 2.1. Hiệu chỉnh nhận định Giai đoạn 0 (`E195`)
- **Phân rã nguyên nhân tụt `APl` trên `HR-DENS` (5 lượt `@100`):**
  - Tăng độ phân giải `1333×800 → 2000×1200` (hard/hard): `mAP +0,08`, `APs +1,15`, **`APl −7,47`** (`47,63 → 40,16`).
  - Thêm inner Soft-NMS (soft/hard): `mAP +0,50`, `APs +0,63`, `APl −1,34` (`40,16 → 38,82`).
  - Thêm outer Soft-NMS (soft/soft): `mAP +0,07`, `APs +0,07`, `APl −0,19` (`38,82 → 38,63`).
  - ⇒ **Phần lớn mức giảm `APl` do tăng độ phân giải, không phải do Soft-NMS.** Đây là động lực trực tiếp cho huấn luyện đa tỷ lệ (`MS`).
- Chênh lệch `10p` `28,68 → 28,59` (`−0,09 mAP / −0,06 APs`) là kết quả của 3 tầng suppression và nằm trong biên nhỏ ⇒ hoàn thiện ma trận 4 ô Soft-NMS trên CPU (`stage1_cpu_audit.py --only-audit4`) để phân tách sạch.

### 2.2. Kiểm toán CPU định lượng 3 nhánh Giai đoạn 1 (đang `RUNNING` trên Kaggle 2×T4)

| Nhánh & Job đang chạy | Kết quả kiểm toán CPU thực chứng | Confounder / Rủi ro đã xác định | Bắt buộc trong Giai đoạn 2 |
|---|---|---|---|
| **E196 — `HR-SNIP-MS`** (`khiemvn`, v1) | `100%` ảnh đạt `short_edge ≥ 1100` ở `2000×1200`, nhưng `SNIP(240)` chỉ che `0,308%` (`train_fit`), `0,028%` (`A1_1`), `1,318%` (`TILES_DENS` mô phỏng) → ~`0,51%` toàn cục (~`0,17%` hiệu dụng vì chọn 2000×1200 với xác suất `1/3`), trong khi **`204.980` box `iscrowd` có sẵn** lớn gấp `27–91×`! | Trộn đồng thời **3 yếu tố**: (1) Multi-scale `RandomChoiceResize`, (2) `ATSSAssigner(ignore_iof_thr=0,5)` lên `204.980` box `iscrowd`, (3) `SNIPScaleFilter(240)`. *(Cần bổ sung kiểm toán số prior bị ignore & positive bị mất, và đối chiếu chênh `−950` box của mô phỏng `TILES_DENS` với `src/tiles.py`.)* | **Không tuyên bố công của SNIP** nếu chưa chạy **`A1 (MS-only, ignore=-1)`** (bắt buộc P0) và **`A2 (MS + ignore=0,5 không SNIP)`** (bắt buộc nếu E196 thắng). |
| **E197 — `CARAFE-GFLv2-HR`** (`namle90`, v2) | Tổng `37.939.306` phần tử `state_dict` (gồm cả buffer): **`85,22%`** (`32.332.377`) khớp tên+shape từ `K09`; **`14,78%`** (`5.606.929`) khởi tạo mới; **`3,11%`** (`1.180.160`, 4 tensor `neck.fpn_convs.{3,4}`) nạp trọng số conv **`stride=(2,2)`** của `K09` vào smoothing conv **`stride=(1,1)`** của `FPN_CARAFE_AMP` → mức khớp bảo thủ sau loại nhóm nghi vấn là **`82,11%`**. | Gộp chung 2 đổi mới (**đổi toàn bộ topology neck sang `FPN_CARAFE` + thêm đầu `GFLv2Head DGQP`**) trong cùng 1 lần chạy. | Chạy **`B2 (DGQP-only)`** trên FPN gốc (bắt buộc P0 — giữ nguyên FPN, chi phí rất nhỏ, vẫn đáng chạy kể cả nếu E197 thất bại!). Nếu E197 thắng, chạy thêm **`B1 (CARAFE-only)`**. |
| **E198 — `RFLA-HR`** (`namle90`, v2) | Đo trên `100` ảnh `TRAIN-FIT` thật (`5.467` GT, `2000×1200`): `ATSS` bỏ đói **`46,56%`** GT `<8 px` và `12,11%` GT `8–16 px` (`0%` ngoài GT). `RFLA_current` giảm bỏ đói xuống `0,00%` / `0,35%`, nhưng làm **`73,69%`** positive `<8 px` và **`26,80%`** positive `8–16 px` rơi **ngoài GT** (`19,23%` và `5,01%` cạnh DFL âm trước clamp; `9,58%` toàn cục), đồng thời dịch chuyển mạnh phân bố tầng `32+` từ `P3 77,3%` (ATSS) sang `P4 58,9% + P5 23,4%`. | Hai rủi ro: (1) positive ngoài GT không biểu diễn chính xác bằng `DistancePointBBoxCoder` (`l,t,r,b ≥ 0`) có thể kéo tụt `AP75`; (2) dịch chuyển tầng mạnh trong `4.854` vòng fine-tune từ `K09`. *(Gọi trung thực là "RFLA-inspired assignment adapted to GFL". Biến thể `inside + zero_rescue` giảm positive ngoài GT 9× còn `1,09%` nhưng chỉ giữ ở nhánh ablation tương thích có điều kiện, chưa đưa vào phương pháp chính khi chưa tách `inside-GT ở cả 2 stage` & kiểm exact P6/P7 shape.)* | Xem `APs` vs `AP75` của `E198` tối nay. Nếu tăng `APs` nhưng tụt `AP75` ⇒ làm rõ tương thích DFL & chạy đối chứng assignment ở nhánh TV2. |

---

## 3. Cây quyết định sau khi `E196–E198` hoàn tất (~17:20–17:50 hôm nay)

> **Bảng đối chứng kiến trúc chính:** `large/sliced` (5 lượt hard NMS) so với `HR-DENS 27,57 / 20,84`. `large_soft/sliced` (`28,14 / 21,54`) là bảng tích hợp suppression riêng.

```mermaid
flowchart TD
    S1["Hoàn tất E196 (A) · E197 (B) · E198 (C)\nHậu kiểm hash, 548 ảnh, 4 size bins, AP75, APl"] --> G1{"Đánh giá tín hiệu vs HR-DENS"}
    G1 -->|"A thắng rõ"| ACT_A["GĐ2: Chạy A1 (MS-only) + A2 (MS+ignore)\nTách MS vs ignore_iof_thr vs SNIP"]
    G1 -->|"B thắng rõ"| ACT_B["GĐ2: Chạy B2 (DGQP-only) + B1 (CARAFE-only)\nTách head DGQP vs neck FPN_CARAFE"]
    G1 -->|"A & B cùng thắng"| ACT_AB["GĐ2: Ưu tiên A1 (MS-only) + B2 (DGQP-only)\n+ có điều kiện A2/B1 (tối đa 4 job)"]
    G1 -->|"C thắng & AP75 ổn định"| ACT_C["GĐ2: Kiểm tra DFL/inside-GT 2-stage\nTích hợp cẩn trọng vào GĐ3"]
    G1 -->|"Cả 3 yếu (< +0,3)"| ACT_F["GĐ2: Chạy A1 (MS-only) + B2 (DGQP-only)\nChuyển trọng tâm GĐ3 sang Kịch bản P hoặc S"]
    ACT_A & ACT_B & ACT_AB & ACT_C & ACT_F --> G3_1["GĐ3 (G3-1): Tổ hợp tối đa 2 thành phần thắng\nở 4.854 vòng (Kaggle miễn phí)"]
    G3_1 --> CHK{"Sau G3-1 + Soft-NMS:\nNút thắt còn lại là gì?"}
    CHK -->|"Đã chạm / sát 29,29 & 22,90"| LOCK["Chuyển thẳng GĐ4: Seed 2027 + Bootstrap + 1 lần test-dev"]
    CHK -->|"mAP gần đạt nhưng APs kẹt (~22,0)"| SCEN_P["Kịch bản P (Đột phá số 1): P2 + HR\nBắt buộc qua Gate CPU cùng 2000x1200 + Smoke A100\nG3-2: HR-DENS+P2 · G3-3: Tổ hợp+P2 (4.854v)"]
    CHK -->|"Toàn bộ mAP & APs đều cần thêm hội tụ\nhoặc P2 trượt Gate CPU/VRAM"| SCEN_S["Kịch bản S (Dự phòng): Lịch dài 9.708v từ K09\nG3-2: HR-DENS 9.708v · G3-3: Tổ hợp 9.708v\n(Giữ nguyên effective batch/LR, optional shadow EMA)"]
    SCEN_P & SCEN_S --> LOCK
```

### Gate CPU bắt buộc cho Đòn bẩy đột phá số 1 (`P2 + HR`, căn cứ TPH-YOLOv5 ICCVW 2021 & QueryDet CVPR 2022)
Trước khi chi bất kỳ phút GPU/A100 nào cho Kịch bản P, phải đo `ATSS P3` vs `ATSS P2` trên **cùng 100 ảnh `TRAIN-FIT`, cùng `2000×1200`, cùng cách resize/pad**:
1. Tỷ lệ GT không có positive ở nhóm `<8 px` giảm ít nhất **50% tương đối** (từ `46,56%` xuống `≤ 23%`).
2. Nhóm `8–16 px` giảm rõ rệt (`< 12,11%`).
3. `0%` positive rơi ngoài GT (bảo toàn 100% tính biểu diễn DFL).
4. Kiểm chứng phân bố positive chuyển lên P2 và **smoke A100 thành công** với cùng effective batch `8` (đo thực tế thời gian 100–200 iter và peak VRAM trước khi phê duyệt ngân sách Modal; *không gộp CARAFE vào lần thử P2*).

---

## 4. Lộ trình tổng thể & Trần ngân sách GPU (16/12 → 30/12/2026)

> **Trần cứng tổng cộng sau Giai đoạn 1: tối đa `4 + 3 + 2 = 9` job train GPU.** Không chạy thừa job không trả lời được câu hỏi nhân quả.

| Giai đoạn | Thời gian | Trần job train GPU | Công việc cụ thể & Nền tảng | Điều kiện kết thúc |
|---|---|:---:|---|---|
| **GĐ 1** *(đang chạy)* | **16/12** | 3 *(đã gửi)* | `E196 (A)`, `E197 (B)`, `E198 (C)` trên Kaggle 2×T4 + hoàn thiện 4 kiểm toán CPU (`stage1_cpu_audit.py`). | Hậu kiểm hash, 548 ảnh, 4 size bin, AP75/APl, ghi `LICH_SU_THUC_NGHIEM.md`. |
| **GĐ 2 — Tách nhân quả** | **17–18/12** | **≤ 4** | Chạy song song trên Kaggle 2×T4 miễn phí (0 USD): **G2-1** `A1 (MS-only)` [P0], **G2-2** `B2 (DGQP-only)` [P0], **G2-3** `A2 (MS + ignore 0,5)` [có điều kiện theo A], **G2-4** `B1 (CARAFE-only)` hoặc đối chứng assignment [có điều kiện theo B/C]. | Xác định rõ **tối đa 2 thành phần độc lập** có gain sạch, không lẫn confounder. |
| **GĐ 3 — Tích hợp & Đột phá** | **19–21/12** | **≤ 3** | **G3-1:** Tổ hợp thắng ở `4.854` vòng (Kaggle). Sau G3-1 chọn **duy nhất 1 trong 2 kịch bản** (loại trừ nhau): **Kịch bản P** (`HR-DENS+P2` vs `Tổ hợp+P2`, `4.854` vòng trên A100 sau khi qua Gate CPU+smoke) **HOẶC Kịch bản S** (`HR-DENS 9.708v` vs `Tổ hợp 9.708v` từ `K09` với LR schedule chuẩn `9.708v`). | Chọn **1 cấu hình chốt duy nhất** cho V3 (cùng bảng đối chứng nhân quả sạch). |
| **GĐ 4 — Xác nhận & Khóa** | **22–24/12** | **≤ 2** | **G4-1:** Baseline tương ứng **seed 2027** (từ `A1_1_s2027`). **G4-2:** Cấu hình chốt **seed 2027**. Sau đó (suy luận & CPU riêng): paired image-level & sequence-cluster bootstrap trên VAL, mở **`test-dev` đúng 1 đợt duy nhất**, hoàn tất bảng VRAM / FLOPs / Params / Latency / AP 10 lớp / 4 size bin. | Đủ bằng chứng 2 seed + CI + `test-dev` + chi phí. |
| **Đệm & Khóa số liệu** | **25/12** | **0** | Xử lý sự cố phát sinh (nếu có) và **ĐÓNG BĂNG TOÀN BỘ SỐ LIỆU** (bất kể đạt Mức A hay Mức B). | Khóa sổ thí nghiệm, không mở thêm model mới. |
| **Demo, Báo cáo & Bảo vệ** | **26–30/12** | **0** | 26/12: Demo tái lập + hình định tính (TP/FP/FN theo kích thước). 27/12: Hoàn thiện báo cáo. 28/12: Khóa slide. 29/12: Phản biện chéo & diễn tập hai thành viên. **30/12: Bảo vệ.** | Hai thành viên bảo vệ độc lập, chặt chẽ. |

---

## 5. Phân công TV1 / TV2 trung thực & cân bằng (Phương án T1 thu hẹp)

> **Nguyên tắc đạo đức học thuật:** Giữ nguyên 100% lịch sử đóng góp thực tế (`TV1` giữ toàn bộ `E195–E198` đã thực hiện; không chuyển quyền tác giả công việc cũ cho `TV2`). `TV2` trực tiếp thiết kế, lập trình, kiểm chứng và bảo vệ phần việc mới độc lập từ 17/12.

| Hạng mục | TV1 — Nguyễn Võ An Vi | TV2 — Nguyễn Minh Triết |
|---|---|---|
| **Trục kỹ thuật** | **Biểu diễn đa tỷ lệ & Kiến trúc phát hiện** (*Multi-scale Representation & Detection*) | **Gán nhãn, Kháng nhiễu biên & Tối ưu hội tụ** (*Label Assignment & Training Optimization*) |
| **Lịch sử giữ nguyên** | Toàn bộ V1 TV1 + V2 AnyDoor + V3 `E195–E198` | Toàn bộ V1 TV2 (`B1/B2`) + V2 khởi động |
| **Đóng góp mới trực tiếp** | `A1 (MS-only)`, `B2 (DGQP-only)` (`GFLv2Head`), `B1 (CARAFE)` nếu thắng, `Density-Slicing` + `Soft-NMS`, tích hợp tổ hợp chính (`G3-1`) | Xây dựng công cụ phân loại nguồn `ignored GT` (`crowd / cut / SNIP`), instrumentation đo assignment trong train, đối chứng `A2 (ignore_iof_thr)`, phân tích tương thích `assignment–DFL` (`ATSS` vs `RFLA` vs `inside-GT`), thực nghiệm hội tụ lịch dài (`9.708v`) hoặc nhánh dự phòng `P2+HR` |
| **Phân tích chuyên sâu** | Scale trade-off (`APs` vs `APl`), feature pyramid, phân bố confidence TP/FP, cost–accuracy (`1p/5p/10p`) | Positive starvation (`<8`, `8–16`), DFL target clipping, `AP75` localization, tác động vùng `iscrowd`/cắt biên |
| **Phần chung** | Chạy lặp seed `2027`, tích hợp cuối, demo trực quan | Chạy lặp seed `2027`, paired/cluster bootstrap, bảng thống kê `test-dev` & chi phí |

*(Không ưu tiên chạy lại `NWD-ATSS` vì `E013/K20` đã cho kết quả âm, trừ khi có căn cứ cơ chế mới.)*

---

## 6. Hai mức tiêu chuẩn nghiệm thu (khóa cứng ngày 25/12)

- **Mức A — Đạt mục tiêu tham vọng:** Trung bình 2 seed đạt **`≥ 29,29 mAP` và `≥ 22,90 APs`** tại 5 lượt `@100` trên VAL, cùng chiều 2 seed so với `DENS_SF`, paired bootstrap CI 95% có cận dưới `> 0`, báo cáo `test-dev` trung thực + đủ bảng ablation và chi phí.
- **Mức B — Dự phòng tiến độ (đủ nền tảng bảo vệ đồ án điểm cao):** Nếu tới `25/12` chưa chạm đồng thời cả 2 ngưỡng Mức A, **không hạ ngưỡng rồi tự nhận đạt Mức A**, mà khóa ngay cấu hình tốt nhất có cải thiện thực chất lặp lại được qua 2 seed, phương pháp có nguồn paper rõ ràng, hai thành viên có đóng góp kỹ thuật độc lập, đối chứng nhân quả sạch, phân tích trung thực kết quả âm và demo hoạt động tốt.

---

## 7. Việc ưu tiên làm ngay trên CPU trong lúc chờ `E196–E198` xong (~17:20–17:50)

1. Hoàn tất & lưu `sage-uav/docs/v3/stage1_cpu_audit.json` (gồm cả Audit 4 ma trận 4 ô Soft-NMS `E195`).
2. Bổ sung 3 kiểm toán tinh chỉnh theo góp ý Codex vòng 2:
   - Đếm số **prior bị ignore** theo 3 nguồn (`original crowd / cut / SNIP`) + số positive mất đi khi bật `ignore_iof_thr=0,5`, và đối chiếu chênh `−950` box mô phỏng `TILES_DENS` với `src/tiles.py`.
   - Thêm biến thể `RFLA inside-GT cả 2 stage (<3 rescue)` và tính exact feature-map shape P6/P7 (ceil/forward).
   - Chạy sẵn **Gate CPU `ATSS P3` vs `ATSS P2` trên đúng 100 ảnh ở `2000×1200`** để có sẵn dữ liệu quyết định Kịch bản P nếu cần ở GĐ3.
3. Chuẩn bị script hậu kiểm tự động `stage1_verify.py` chấm SHA-256 + 548 ảnh + 4 size bin + `AP75`/`APl` + so đối chứng `HR-DENS` ngay khi `E196–E198` hoàn tất.
