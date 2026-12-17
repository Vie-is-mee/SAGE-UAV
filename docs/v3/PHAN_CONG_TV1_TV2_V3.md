# Bảng Phân Công Chi Tiết TV1 / TV2 & Kế Hoạch Đạt Điểm Tối Đa — CS331 SAGE-UAV V3

> **Cập nhật:** 17/12/2026 · **Hạn khóa số liệu cứng:** 25/12/2026 *(mục tiêu nội bộ: khóa sớm 18–19/12)* · **Ngày bảo vệ:** 30/12/2026
> **Nhóm 2 thành viên:** **TV1 — Nguyễn Võ An Vi (~55%)** · **TV2 — Nguyễn Minh Triết (~45%)**
> **Cơ sở tham chiếu:** Phiếu đánh giá đồ án 100 điểm của giảng viên *(chụp 17/12/2026)*, [JOINT_ROADMAP_V3.md](JOINT_ROADMAP_V3.md), [FINAL_SUBMISSION_RUBRIC.md](../FINAL_SUBMISSION_RUBRIC.md), và nhật ký thí nghiệm [LICH_SU_THUC_NGHIEM.md](../../../LICH_SU_THUC_NGHIEM.md) (`E001–E218`).
> **Lưu ý:** Cột *"Trạng thái"* bên dưới là kiểm tra tự rà soát tiến độ của nhóm, **không phải** điểm đã được giảng viên chấm.

---

## 0. Tóm tắt 30 giây & Tin nhắn mẫu gửi thẳng cho TV2 (Triết)

- **Đã xong toàn bộ 90% phần train GPU!** Mốc chính **`E212` (`FPN_CARAFE_AMP 9.708v`, seed `2026`)** đạt **`30,69 mAP / 23,69 APs`** (`VAL 548`, 5 lượt `@100`), vượt mốc V1 `DENS_SF` (`26,29 / 18,90`) tới **`+4,40 / +4,79`** và vượt ngưỡng Mức A (`29,29 / 22,90`) **`+1,40 / +0,79`**.
- **2 job cuối cùng (`E217` & `E218`, `seed 2027`)** đang chạy song song trên Modal `A100-40GB` *(dự kiến xong ~`13:05` ngày `17/12`)*. Sau khi xong + chấm **đúng 1 lần `test-dev`**, **DỪNG train mô hình mới hoàn toàn**.
- **Chiến lược theo phiếu điểm 100:** **`70/100` điểm** nằm ở *Phát biểu bài toán (15đ) + Hình minh họa (5đ) + Phương pháp dễ hiểu & khác biệt (30đ) + Dataset (10đ) + Độ đo (10đ)*; trong khi *Kết quả các phương pháp (4.3)* chỉ **5đ**. Vì vậy từ `17/12` trở đi hai người tập trung làm thật chắc **hiểu bài, hình vẽ, demo, báo cáo, slide đánh số trang và hỏi đáp**.

> **Tin nhắn mẫu copy-paste gửi cho Triết:**
> *"Triết ơi, phần V3 đổi hướng sang cải tiến detector `GFL–R50–FPN` (model- & training-centric) đã chạy xong toàn bộ GĐ1–GĐ3 rồi, kết quả seed 2026 rất đẹp (`E212` đạt `30,69 mAP / 23,69 APs` @100, vượt V1 `+4,40 / +4,79`). 2 job cuối cùng `seed 2027` (`E217`, `E218`) đang chạy trên Modal, tầm trưa nay (~13h05) xong. Xong 2 job này + chấm 1 lần `test-dev` là tụi mình chốt số liệu luôn, không train thêm nữa để dồn sức cho báo cáo, slide, demo và hỏi đáp (trúng 70/100 điểm phiếu thầy).*
> *Mình đã soạn sẵn 3 file trong `sage-uav/docs/v3/`: (1) `TONG_QUAN_DU_AN_CHO_TV2.md` (đọc trước — toàn bộ bài toán, 24 paper, mọi thử nghiệm tốt/xấu V1→V3), (2) `PHAN_CONG_TV1_TV2_V3.md` (Vi ~55% kiến trúc `CARAFE` + suy luận `Soft-NMS` + Pareto + Demo; Triết ~45% Dataset + Độ đo + Lịch hội tụ `9.708v` + Phân tích nhánh âm `SNIP/RFLA/P2` + Bootstrap 2 seed & `test-dev`), và (3) `SO_TAY_BAO_VE_V3.md` (giải thích từ gốc & 16 câu hỏi phản biện). Triết đọc file tổng quan rồi xem Mục 3B & 4B của file phân công, xác nhận lại để tối nay bắt tay làm luôn nha!"*

---

## 1. Nguyên tắc phân công & đạo đức học thuật (bảo vệ an toàn khi thầy hỏi)

1. **Giữ nguyên 100% lịch sử tác giả thực tế — KHÔNG gán khống công việc:**
   - Khi thầy hỏi *"phần này ai code / ai chạy?"*, hai thành viên phải trả lời **khớp sự thật 100%**.
   - Trong bảng bên dưới, mọi thí nghiệm đều gắn nhãn nguồn rõ ràng:
     - `[TV1 chạy]`: do TV1 trực tiếp xây dựng và chạy GPU.
     - `[TV2 chạy V1]`: do TV2 trực tiếp xây dựng và chạy ở giai đoạn V1.
     - `[TV1 đã chạy GPU → TV2 tiếp nhận kiểm chứng & sở hữu phân tích]`: TV1/hệ thống đã khởi chạy trước `17/12`; từ `17/12 → 25/12`, **TV2 phải tự tay chạy lại script kiểm chứng/phân tích, tự đối chiếu JSON, vẽ biểu đồ, viết chương báo cáo và làm chủ kiến thức** để trình bày và trả lời phản biện.
2. **Định vị đúng hướng đề tài (`model- & training-centric`):**
   - **KHÔNG** nói *"chỉ sửa mỗi CARAFE mà tăng +4,40 mAP"*.
   - **TRÌNH BÀY RÕ** sự kết hợp 3 lớp trên nền dữ liệu V1 (`DENS_SF`):
     1. *Model-centric thuần:* **`FPN_CARAFE_AMP`** (`+0,54 / +0,57` ở `9.708v`, chỉ `+0,87%` FLOPs) + 5 đối chứng kiến trúc/gán nhãn âm (`P2/P2RB`, `DCNv2`, `DGQP`, `RFLA`, `CARAFE+P2`).
     2. *Training-centric:* **`HR 2000×1200`** (`+1,19 / +2,06`) + **lịch hội tụ `9.708v`** (`+1,91 / +1,51` trên `CARAFE`).
     3. *Inference-centric:* **`Inner+Outer Gaussian Soft-NMS`** (`+0,57 / +0,67`).
3. **Thông báo chuyển hướng đề cương với thầy:**
   - Nếu đề cương ban đầu ghi paper chính là *UAVGen* (sinh ảnh), nhóm cần chủ động giải thích ngắn gọn (1 slide ở Chương 1): *nhánh sinh ảnh V2 AnyDoor tạm dừng vì rào cản chất lượng vật nhỏ (`4/45` mẫu đạt phiếu kiểm tra sơ bộ) → chuyển sang cải tiến trực tiếp detector `GFL–R50–FPN` (không tuyên bố đã chứng minh AnyDoor làm giảm AP vì chưa train detector từ ảnh đó).*

---

## 2. Bản đồ bám sát Phiếu chấm điểm 100 điểm của giảng viên

| STT | Nội dung đánh giá theo phiếu thầy | Điểm tối đa | Phụ trách chính | Phối hợp | Minh chứng bắt buộc ở sản phẩm cuối | Trạng thái |
|---|---|---:|---|---|---|---|
| **1** | Nêu được lý do, cơ sở thực hiện đề tài | **5** | TV1 | TV2 | Đặc thù ảnh UAV (vật siêu nhỏ, đông đúc, che khuất, góc nhìn cao); lý do chuyển hướng V2 → V3 dựa trên bằng chứng; mục tiêu Mức A (`≥ 29,29 / 22,90`). | `[ ]` Cập nhật V3 |
| **2.1** | **Phát biểu bài toán** | **15** | **TV1** | TV2 | Đầu vào ảnh RGB $I \in \mathbb{R}^{H\times W\times 3}$, đầu ra $\{(b_i, c_i, s_i)\}$ với 10 lớp VisDrone; công thức tối ưu $AP_s$ dưới trần `@100` hộp/ảnh và ràng buộc FLOPs/VRAM. | `[ ]` Cập nhật V3 |
| **2.2** | Hình minh họa cho bài toán | **5** | TV1 | TV2 | Ảnh thật VisDrone phóng to vật `<8 px`, `8–16 px`, cụm dày đặc; sơ đồ lưới cắt `2×2` chồng `20%` + minh họa `TILES_DENS`. | `[ ]` Cập nhật V3 |
| **3** | **Phương pháp giải quyết: dễ hiểu & nổi bật điểm khác biệt** | **30** | **TV1** *(18đ)* | **TV2** *(12đ)* | Sơ đồ `GFL–R50–FPN` gốc vs bản V3 (tô màu 3 chỗ đổi); **TV1:** `FPN_CARAFE_AMP`, `DGQP`, `DCNv2`, `SAHI`, `Soft-NMS`; **TV2:** `HR + 9.708v`, `ATSS` vs `RFLA`, `SNIP-MS`, `P2`; bảng so sánh điểm khác biệt với paper gốc & nguồn trích dẫn đầy đủ. | `[ ]` Cập nhật V3 |
| **4.1** | **Thực nghiệm: Mô tả dataset** | **10** | **TV2** | TV1 | VisDrone2019-DET: `TRAIN 6.471` (`FIT 5.474` + `MONITOR 997`), `VAL 548` (`38.759` GT dương, `14.100` `iscrowd`, `76` chuỗi video `1–35` ảnh/chuỗi), `Test-dev 1.610`; bảng 10 lớp & 4 cỡ vật (`62,5%` nằm trong `8–32 px`); tập tổng hợp `A1_1` (`750` mosaic) & `TILES_DENS` (`6.471` lát); chống rò rỉ dữ liệu. | `[ ]` Cập nhật V3 |
| **4.2** | **Thực nghiệm: Độ đo đánh giá** | **10** | **TV2** | TV1 | `IoU`, `AP@50`, `AP@75`, `mAP@[.5:.95]`, `APs/APm/APl`; phân biệt `@100` toàn ảnh vs `@500` cảnh đông vs official VisDrone toolkit; 4 bin `<8, 8–16, 16–32, 32+`; `Params / FLOPs / VRAM / Latency`; **Paired Bootstrap `B=1.000`** (`N=548` ảnh & `K=76` chuỗi video). | `[ ]` Cập nhật V3 |
| **4.3** | Thực nghiệm: Kết quả các phương pháp | **5** | **TV2** | TV1 | Ma trận `2×2` GĐ2 & GĐ3, 6/6 chế độ VAL, 10 lớp, 4 bin, kết quả âm, Pareto FLOPs, **2 seed (`2026` & `2027`) + độ lệch seed**, và **1 đợt `test-dev` cuối**. | `[ ]` Chờ `E217–E218` |
| **4.4** | Có chương trình demo, có thực nghiệm khác TLTK | **5** | **TV1** | TV2 | App Streamlit `demo/streamlit_app.py` (tab **so sánh V3 ngoại tuyến từ dự đoán GPU thật** + phóng to `<16 px` + TP/FP/FN + bảng 2×2/Pareto/bootstrap + tab **chạy CPU trực tiếp** `C0/E211/V1`). Ghi rõ chế độ ngoại tuyến, không giả lập chạy sống `CARAFE` trên CPU. | `[x]` Đã xong & `AppTest` PASS *(còn nạp thêm `s2027`)* |
| **5** | Những nhận xét và kết luận rút ra | **5** | TV1 + TV2 | — | Bài học từ 5 nhánh âm; giới hạn (`K09` fine-tune, `T4` vs `A100` chéo seed, `test-dev` đã từng xem ở V1, lỗi Cell 8 `m4854`); hướng phát triển (`P2 + RB + 9.708v`, `DyHead`, tách riêng `P6/P7` lateral). | `[ ]` Sau `test-dev` |
| **6** | Nội dung slide đầy đủ, dễ hiểu, **có đánh số trang** | **5** | **TV1** | TV2 | 1 bộ slide thống nhất (khoảng 22 slide), **đánh số trang `x / 22`**, ghi tên người trình bày trên tiêu đề/footer, phông chữ dễ đọc. | `[ ]` 22–25/12 |
| **7** | Phần Hỏi đáp | **5** | TV1 + TV2 | — | Mỗi người luyện chắc phần Q&A riêng trong [SO_TAY_BAO_VE_V3.md](SO_TAY_BAO_VE_V3.md) và phản biện chéo trước 30/12. | `[ ]` 26–29/12 |
| | **TỔNG CỘNG** | **100** | **~55%** | **~45%** | | |

---

## 3. Toàn bộ thí nghiệm đã làm (TỐT & XẤU) chia rõ cho 2 thành viên

> **Quy ước đọc số liệu:** Mọi số V3 đều đo trên **`VAL 548 ảnh`, `38.759` GT dương, `@100` (trừ khi ghi `@500`)**, định dạng **`mAP / APs`**.

### 3A. Mảng TV1 — Nguyễn Võ An Vi (~55%): Kiến trúc phát hiện, Suy luận, Pareto & Demo

| Mã / Tên | Nguồn thực thi | Ý tưởng & Paper tham khảo | Kết quả thật (`VAL 548 @100`) | Kết luận | Tệp bằng chứng |
|---|---|---|---|---|---|
| **`C0` (baseline gốc)** | `[TV1 chạy V1]` | `GFL–ResNet50–FPN` gốc (Li et al., NeurIPS 2020), toàn ảnh `1333×800`, 1 lượt. | **`21,38 / 12,52`** (`test-dev`: `17,49 / 8,44`) | **MỐC GỐC** | `demo/artefacts.json` |
| **`A1-1` (`FRE-DP`)** | `[TV1 chạy V1]` | Ghép 750 ảnh mosaic `3×5` từ vùng dày vật nhỏ, `1333×800`. | 1p: `21,79 / 13,10` · 5p `SAHI`: `22,49 / 15,43` | **Nền V1** | `demo/artefacts.json` |
| **`DENS_SF` (`E020`)** | `[TV1 chạy V1]` | Fine-tune thêm `4.854v` trên `6.471` lát mật độ `TILES_DENS`, chấm 5p `SAHI 2×2` (`1333×800`). | TB 2 seed: **`26,29 / 18,90`** (`K30 s2026`: `26,38 / 18,78`; `test-dev`: `21,31 / 12,80`) | **ĐẠT (Mốc V1)** | `docs/v3/DENS_SF_size.json` |
| **`V2 AnyDoor`** | `[TV1 chạy V2]` | Thử sinh ảnh vật nhỏ bằng diffusion (`AnyDoor` + `LoRA`). | Phiếu pilot: **`4/45`** mẫu đạt cả 6 tiêu chí *(1 người chấm, chưa train AP)* | **TẠM DỪNG** | `LICH_SU` (`E168–E190`) |
| **`P2-SF` / `P2RB-SF`** | `[TV1 chạy V3]` | Thêm tầng `P2` (stride 4) ± cân bằng loss `RB` (TPH-YOLOv5 2021; QueryDet 2022), `1333×800`, `4.854v`. | `P2`: `26,15 / 18,65` · `P2RB`: `26,46 / 18,69` *(so `K30 26,38/18,78`: `+0,08/−0,09`; VRAM `12.649 MB`)* | **ÂM / LOẠI** | `docs/v3/p2_v2.json`, `p2rb_v2.json` |
| **`DCN-DENS` (`E193`)** | `[TV1 chạy V3]` | Thay 13 conv `3×3` ở `C3–C5` bằng `DCNv2` (Zhu et al., CVPR 2019), `4.854v`. | `std/sliced`: `26,49 / 19,06` (`+0,11/+0,28`) · `large/sliced`: `24,92 / 18,81` | **ÂM / LOẠI** | `docs/v3/dcn_dens.json` |
| **`HR-DENS` (`E194`)** | `[TV1 chạy V3]` | Giữ `FPN` gốc, tăng cỡ ảnh train `1333×800 → 2000×1200` (QueryDet Fig. 4), `4.854v`. | `hard 5p`: **`27,57 / 20,84`** (`+1,19/+2,06` vs `K30`; `APl 40,16`) · `std/sl`: `27,49 / 19,69` | **ĐẠT (Nền V3)** | `docs/v3/hr_dens.json` |
| **`E195` Soft-NMS** | `[TV1 chạy V3]` | **Gaussian Soft-NMS** ($\sigma=0,5$, Bodla et al., ICCV 2017) ở cả inner & outer trên `HR-DENS`. | `soft 5p`: **`28,14 / 21,54`** (`+0,57/+0,70` vs hard) · `1p full`: `27,33 / 19,51` · `10p`: `28,68 / 21,34` | **ĐẠT (Chốt)** | `docs/v3/hr_stage0b_inner.json` |
| **`E197` CARAFE+DGQP** | `[TV1 chạy V3]` | Gộp `FPN_CARAFE_AMP` (ICCV 2019) + `GFLv2Head DGQP` (CVPR 2021), `4.854v`. | `hard 5p`: **`28,27 / 21,55`** · `soft 5p`: **`28,83 / 22,16`** · `10p`: `29,21 / 22,12` | **ĐẠT → Tách GĐ2** | `docs/v3/stage2_analysis.json` |
| **`E205` B2 DGQP-only** | `[TV1 chạy V3]` | Tách riêng `DGQP` trên `FPN` gốc (không CARAFE), `4.854v`. | `hard 5p`: `27,55 / 20,72` · `soft 5p`: `28,12 / 21,45` *(CI cluster `mAP [-0,129, +0,076]`)* | **KHÔNG RÕ → TẮT** | `docs/v3/stage2_analysis.json` |
| **`E206` B1 CARAFE-only** | `[TV1 chạy V3]` | Tách riêng **`FPN_CARAFE_AMP`** trên `GFLHead` gốc, `4.854v`. | `hard 5p`: **`28,27 / 21,55`** (`+0,70/+0,71`) · `soft 5p`: **`28,78 / 22,18`** (`10/10` lớp tăng!) | **ĐẠT (Chốt neck)** | `docs/v3/stage2_analysis.json` |
| **`E212` CARAFE `9.708v` ★** | `[TV1 chạy V3]` | **`FPN_CARAFE_AMP` + `9.708v`** fresh từ `K09` (tắt `DGQP`, không EMA), seed `2026`. | `hard 5p`: **`30,12 / 23,02`** · **`soft 5p`: `30,69 / 23,69`** (`@500: 34,33 / 27,45`; `1p soft`: `29,44 / 21,33`; `10p`: `30,92 / 23,63`) | **ĐẠT (Vượt Mức A)** | `docs/v3/stage3_analysis.json` |
| **`E213` Bảng FLOPs/Pareto** | `[TV1 chạy V3]` | Đo `PyTorch FlopCounterMode` + giải tích `CARAFE` (`0,65` GFLOPs) + VRAM/latency thật 2×T4. | `CARAFE`: `37,885M` params, `985,66` GFLOPs (**`+0,87%`** vs `977,19`), `+1,9%` VRAM. `E212 5p` thắng `E211 10p` với **ít hơn `29,9%` FLOPs**. | **ĐẠT** | `docs/v3/model_cost_table.json` |
| **`E218` CARAFE `s2027`** | `[TV1 chạy V3]` | Tái lập **`FPN_CARAFE_AMP 9.708v`** trên **seed `2027`** (`A1_1_s2027`), Modal `A100-40GB`. | *Đang chạy (`ap-oVB76zgVXoYuxSq6GvDIOR`, xong ~13:05 17/12)* | **ĐANG CHẠY** | `kaggle/build/modal/e218_*.json` |

---

### 3B. Mảng TV2 — Nguyễn Minh Triết (~45%): Dữ liệu, Gán nhãn/Kháng nhiễu, Hội tụ & Kiểm định thống kê

#### Phần 1 — Lịch sử V1 do TV2 trực tiếp làm *(giữ nguyên; dùng làm nền `TRAIN-FIT 5.474 + R1`, **KHÔNG trộn trực tiếp** vào bảng `6.471` của TV1)*

| Mã / Tên | Nguồn thực thi | Ý tưởng | Kết quả thật (`VAL full @100`) | Kết luận | Tệp bằng chứng |
|---|---|---|---|---|---|
| `R0_fit` | `[TV2 chạy V1]` | Teacher `GFL` thuần ảnh thật `TRAIN-FIT` (`5.474` ảnh). | `19,80 / 11,40` (`AP75 20,40`) | **Mốc TV2 V1** | `reports/tv2/RESULTS_TV2.md` |
| `B1-v1` | `[TV2 chạy V1]` | Luật loại nguyên ảnh tổng hợp `n_review == 0` trên `R1` (`750` mosaic). | Loại sạch **`750/750`** ảnh (vì trần `top-100` vs TB `135,9` vật/ảnh). | **ÂM → Đổi sang B1-v2** | `reports/tv2/RESULTS_TV2.md` |
| `B2-v1` (`K35–K37`) | `[TV1/TV2 V1]` | Lọc Top-25% chất lượng (`188/750`) + lịch lều `30%`. | `16,78–18,37 mAP` *(thua `K34` cố định `18,98` — lộ thiên lệch loại ảnh giàu vật nhỏ `78,7%`)* | **ÂM (phát hiện bias)** | `reports/tv2/RESULTS_TV2.md` |
| `E3 B1-v2` (`K38`) | `[TV2 V1 / TV1]` | Cổng ổn định lật ngang: chỉnh `6.874/101.956` hộp (`6,7%`), cắt `−50,9%` ca chỉnh nhiễu vật `tiny`. | TV2 eval: `19,2 / 11,7` (`AP75 19,8`) · `K38`: `19,23 / 11,87` (`test-dev`: `15,71 / 7,68`) | **ĐẠT (so `Fixed 19,0`)** | `reports/tv2/RESULTS.md`, `RESULTS_TV2.md` |
| `E4 SN-SCS` | `[TV2 chạy V1]` | Lịch phân tầng thang đo giảm `40% → 20%`, giữ đủ `750` ảnh (nhánh TV2 gốc). | **`19,0 / 11,8`** *(+2,2 mAP / +2,3 APs vs `B2-v1`; chưa đo `test-dev`)* | **ĐẠT (TV2 gốc)** | `reports/tv2/RESULTS.md` |
| `COMB-B` (`SN-SCS`) | `[TV2 chạy V1]` | Gộp `E3` (`B1-v2`) + đúng lịch `E4` (`SN-SCS`). | `18,9 / 11,5` *(chưa có cộng hưởng dương ở 1 seed)* | **TRUNG TÍNH / ÂM** | `reports/tv2/RESULTS.md` |
| `K41` (`cooloff 12%`) | `[TV1 chạy thêm V1]` | `B1-v2` + lịch `cooloff 12%` (`18%→0%`) *(KHÔNG phải `COMB-B SN-SCS` của TV2!)*. | `19,95 / 11,64` (`test-dev`: `16,83 / 8,32`; vượt `R0_fit`) | **ĐẠT (tách riêng)** | `reports/tv2/RESULTS_TV2.md` |

#### Phần 2 — Các thí nghiệm & kiểm toán V3 *(TV2 tiếp nhận kiểm chứng, làm chủ phân tích & trực tiếp chạy tiếp từ `17/12`)*

| Mã / Tên | Nguồn thực thi | Ý tưởng & Paper tham khảo | Kết quả thật (`VAL 548 @100`) | Kết luận | Tệp bằng chứng |
|---|---|---|---|---|---|
| **`E196` `HR-SNIP-MS`** | `[TV1 chạy → TV2 sở hữu phân tích]` | Đa tỷ lệ `(1333/1666/2000)` + `SNIP(240)` che box lớn (Singh & Davis, CVPR 2018) + `ignore_iof_thr=0,5`. | `hard 5p`: **`26,27 / 19,91`** (`−1,30 / −0,93` vs `HR-DENS`) · `soft 5p`: `27,02 / 20,68` | **ÂM / LOẠI** | `docs/v3/stage2_analysis.json` |
| **`E207` `A1 MS-only`** | `[TV1 chạy → TV2 sở hữu phân tích]` | Tách riêng đa tỷ lệ (`ignore=-1`, không SNIP) để cô lập nguyên nhân `E196`. | `hard 5p`: **`26,64 / 20,10`** (`−0,93` vs `HR-DENS`, nhưng hồi **`+0,37 mAP`** vs `E196`, `p=0,0`) | **ÂM / LOẠI** | `docs/v3/stage2_analysis.json` |
| **`E198` `RFLA-HR`** | `[TV1 chạy → TV2 sở hữu phân tích]` | Gán nhãn theo trường tiếp nhận Gaussian `KLD` (Xu et al., ECCV 2022) thay `ATSS`. | `hard 5p`: **`25,22 / 19,14`** (**`AP75 −3,69`**!) · `soft 5p`: `25,58 / 19,51` *(dù `ARs @500 +6,66`)* | **ÂM / LOẠI** | `docs/v3/stage1_cpu_audit.json` |
| **`E213` Kiểm toán `ignored GT` & `RFLA`** | `[TV1 chạy → TV2 chạy lại xác minh]` | Đối chiếu exact `TILES_DENS` với `src/tiles.py` & đo nguyên nhân `E196`, `E198` trên CPU (`GEOMETRY`). | `orig_crowd` mất `0,20%` pos, `cut_crowd` mất `0,02%`, **`SNIP(240)` xóa sổ `55,12%` (`479/869`) pos vật lớn `≥96 px`**! `RFLA` đẩy **`73,69%`** pos `<8 px` ra ngoài GT (xung đột DFL). | **ĐẠT (Bằng chứng vàng)** | `docs/v3/tv2_ignore_audit.json` |
| **`E215` `CARAFE+P2`** | `[TV1 chạy → TV2 sở hữu phân tích]` | Thêm tầng `P2` (stride 4, không `RB`) trên `FPN_CARAFE_AMP`, `4.854v`, Modal `A100-80GB` (`50,8 GB` VRAM, `2,73×` FLOPs). | `soft 5p`: **`28,17 / 21,84`** (**`−0,61 mAP`**, `AP75 −0,94` vs `E206`; `8/10` lớp giảm). `<8 px` **tăng** `7,24→7,56` (`R50 +6,18%`) nhưng **`8–16 px` sập `17,34→16,03` (`−1,31`)**! | **ÂM / LOẠI** | `docs/v3/stage3_analysis.json`, `p2_hr_cpu_gate.json` |
| **`E211` `HR-DENS 9.708v` ★** | `[TV1 chạy → TV2 sở hữu phân tích]` | Kéo dài lịch `4.854 → 9.708v` fresh từ `K09` (milestones `[6472, 8899]`) trên `FPN` gốc, seed `2026`. | `hard 5p`: **`29,68 / 22,62`** · `soft 5p`: **`30,15 / 23,12`** (**`+2,01 / +1,58`** vs `4.854v`, `10/10` lớp tăng!) | **ĐẠT (Chứng minh thiếu hội tụ)** | `docs/v3/stage3_analysis.json` |
| **`E210/E216` Bootstrap** | `[TV1 chạy → TV2 mở rộng sang GĐ4]` | Paired bootstrap `B=1.000` ở mức ảnh (`N=548`) & cụm chuỗi video (`K=76`). | `E212 vs E211` (`soft`, `K=76`): `mAP +0,54 [+0,213, +0,724]`, `APs +0,57 [+0,307, +0,899]`, `p≤0 = 0,0000`. *(CI `AP75`/`APl` cắt 0!)* | **ĐẠT** | `docs/v3/stage3_analysis.json` |
| **`E217` `HR-DENS s2027`** | `[TV1 chạy → TV2 hậu kiểm]` | Tái lập `HR-DENS 9.708v` trên **seed `2027`** (`A1_1_s2027`), Modal `A100-40GB`. | *Đang chạy (`ap-tC7mG9iSeYoGungPtRbGYc`, xong ~13:05 17/12)* | **ĐANG CHẠY** | `kaggle/build/modal/e217_*.json` |
| **`test-dev` (1 lần cuối)** | **`[TV2 trực tiếp chạy & hậu kiểm]`** | Đánh giá cuối cùng trên `VisDrone2019-DET-test-dev` (`1.610` ảnh) **chỉ sau khi khóa VAL 2 seed**. | *Chưa mở — cổng ĐÓNG* | **SẮP CHẠY** | — |

---

## 4. Checklist việc làm cụ thể từ `17/12 → 30/12/2026`

### 4A. TV1 — Nguyễn Võ An Vi (~55%)

- [ ] **T1.1 — Chốt `E218` (`seed 2027`) & chốt báo cáo `E219` (17/12):** kiểm tra SHA-256 `iter_9708.pth`, `6/6` chế độ VAL của `E218`, tải về `I:\cs331_kaggle_out\modal\`.
- [ ] **T1.2 — Thông báo ngắn cho thầy về chuyển hướng V2 → V3 (17–18/12):** nếu đề cương cũ ghi paper chính là *UAVGen*, xác nhận ngắn với thầy để yên tâm trước khi in báo cáo.
- [ ] **T1.3 — Kiểm thử & diễn tập Demo Streamlit V3 (17–20/12):** *(đã nâng cấp sẵn trong `demo/streamlit_app.py` và đóng gói 8 tệp dự đoán V3, `AppTest` 4/4 tab PASS, `0` lỗi!)*
  - Chạy `demo/run_streamlit_demo.ps1`, kiểm tra lại tab so sánh V3 ngoại tuyến (`C0` vs `DENS_SF` vs `E211` vs `E212` vs `E215`), tô màu `TP/FP/FN`, phóng to tự động vùng dày vật `<16 px`, và tab chạy CPU trực tiếp.
  - **3 ảnh VisDrone "đinh" đã đo sẵn tại ngưỡng `0,35` (trong 11 ảnh mẫu):**
    - `0000291_00001_d_0000868.jpg` *(mặc định, 178 GT)*: `C0 43/72` → `V1 73/92` → **`E212 88 TP / 53 FP`** (`+15 TP, −39 FP` vs V1!).
    - `0000086_01954_d_0000005.jpg` *(173 GT, 106 `<16 px`)*: `V1 96/60` → **`E212 103 TP / 23 FP`** (`+7 TP, −37 FP`!).
    - `0000295_02400_d_0000033.jpg` *(siêu đông 317 GT, 131 `<16 px`)*: `V1 214/202` → **`E212 213 TP / 108 FP`** (**`−94 FP`** mà giữ nguyên recall, bắt `80/131` vật `<16 px`!).
- [ ] **T1.4 — Vẽ hình phần TV1 (19–21/12):**
  - Sơ đồ kiến trúc so sánh `GFL–R50–FPN` gốc vs `FPN_CARAFE_AMP` (tô màu bước `CARAFE` `3×3 → 5×5`).
  - Biểu đồ đường cong Pareto (`TFLOPs/ảnh` vs `mAP @100` & `APs @100`: `1p / 5p / 10p`, so `C0`, `DENS_SF`, `HR-DENS`, `E206`, `E211`, `E212`).
  - Hình định tính 3 cột (`GT` / `DENS_SF` / `E212` + ô phóng to `<8 px`).
- [ ] **T1.5 — Viết báo cáo phần TV1 (20–23/12):** Chương 1 (Lý do, chuyển hướng V2→V3), Chương 2 (Phát biểu bài toán 15đ + hình minh họa 5đ), Chương 3 phần A (`GFL–R50–FPN` gốc, `FPN_CARAFE_AMP`, `DGQP`, `DCNv2`, `SAHI`, `Soft-NMS`, chi phí Pareto), Chương 4 phần Demo, Chương 5 phần Kết luận chung & hướng phát triển.
- [ ] **T1.6 — Ghép Slide chung & đánh số trang (23–25/12):** thống nhất template, **đánh số trang `x / 22`**, kiểm tra font/cỡ chữ, chèn tên TV1/TV2 trên từng slide.

### 4B. TV2 — Nguyễn Minh Triết (~45%)

- [ ] **T2.1 — Đọc & nắm chắc ngữ cảnh V3 (17–18/12):** đọc [TONG_QUAN_DU_AN_CHO_TV2.md](TONG_QUAN_DU_AN_CHO_TV2.md) (tổng quan + 24 paper + V1→V3), [PHAN_CONG_TV1_TV2_V3.md](PHAN_CONG_TV1_TV2_V3.md) và [SO_TAY_BAO_VE_V3.md](SO_TAY_BAO_VE_V3.md) (đặc biệt phần Dataset, Độ đo, Bootstrap, `SNIP`, `RFLA`, `P2`, `9.708v`).
- [ ] **T2.2 — Tự chạy kiểm chứng CPU các script phân tích của mảng TV2 (18/12):**
  - Chạy lại `tv2_ignore_audit.py` đối chiếu khớp `TILES_DENS s2026 = (6.471, 193.220)`, `s2027 = (6.471, 193.263)` và con số `55,12%` (`479/869`) `SNIP(240)` xóa positive `≥96 px`.
  - Đọc hiểu & chạy lại `stage3_analysis.py` (tái sử dụng cache) để nắm rõ cách tính paired bootstrap `N=548` & `K=76`.
- [ ] **T2.3 — Hậu kiểm `E217` (`s2027`), viết `stage4_analysis.py` & chạy `1` lần `test-dev` cuối (17–19/12):**
  - Kiểm SHA-256 `E217`, đủ `548/548` ảnh VAL, tính trung bình **2 seed (`2026` & `2027`)** + độ lệch giữa 2 seed (`|s2026 − s2027|`), chạy bootstrap `K=76` trên `s2027` cho `E218 vs E217`. *(Tuyệt đối KHÔNG gộp `548×2` thành `1.096` mẫu độc lập!)*
  - Sau khi khóa VAL 2 seed, **trực tiếp kiểm tra/chạy đợt chấm `1` lần `test-dev` (`1.610` ảnh)** cho `E211/E212` và `E217/E218` (2 seed), đối chiếu với `DENS_SF test-dev` (`21,31 / 12,80`).
- [ ] **T2.4 — Vẽ biểu đồ phần TV2 (19–21/12):**
  - Phân bố 10 lớp VisDrone VAL (`38.759` GT dương) & 4 nhóm kích thước (`<8: 2.342`, `8–16: 9.608`, `16–32: 14.625`, `32+: 12.184`).
  - Đường cong training loss `4.854v` vs `9.708v` (đánh dấu milestone hạ LR `[3236, 4450]` và `[6472, 8899]`).
  - Biểu đồ phân hóa kích thước (`E212` vs `E211` vs `E206` vs `E215` — nổi bật `E215` tăng `<8 px` nhưng sập `8–16 px`!).
  - Biểu đồ 10 lớp AP (`E211` vs `E212`, tăng `9/10` lớp) & biểu đồ Forest plot khoảng tin cậy **Bootstrap 95% CI (`K=76`)**.
- [ ] **T2.5 — Viết báo cáo phần TV2 (20–23/12):** Chương 3 phần B (Lịch hội tụ `9.708v`, cơ chế `ATSS` vs `RFLA`, `SNIP-MS`, `P2`, tóm tắt ngắn nền V1 `B1/B2`), Chương 4.1 (**Dataset — 10đ**), Chương 4.2 (**Độ đo & Bootstrap — 10đ**), Chương 4.3 (**Bảng kết quả 2 seed, 10 lớp, 4 bin, `test-dev`, kết quả âm — 5đ**), Chương 5 phần Phân tích lỗi & giới hạn.
- [ ] **T2.6 — Làm Slide phần TV2 (23–24/12):** gửi TV1 ghép chung trước tối `24/12`.

---

## 5. Cấu trúc Slide nhóm gợi ý (22 slide — ~15–18 phút thuyết trình, có đánh số trang)

| Slide | Tiêu đề | Mục phiếu | Người nói | Thời lượng |
|---:|---|---:|:---:|---:|
| 1 | Trang bìa: Tên đề tài, TV1/TV2, GVHD, ngày `30/12/2026` | — | TV1 | 0,3p |
| 2 | Mục lục & Tóm tắt đóng góp của 2 thành viên | 6 | TV1 | 0,5p |
| 3 | Lý do chọn đề tài & hành trình chuyển hướng V1/V2 → V3 *(có bằng chứng `4/45`)* | 1 | TV1 | 0,8p |
| 4 | Phát biểu bài toán (Input/Output, 10 lớp, ràng buộc `@100` & FLOPs) | 2.1 | TV1 | 1,0p |
| 5 | Hình minh họa 3 thách thức UAV (`<8 px`, đông đúc, che khuất) + lát `2×2` | 2.2 | TV1 | 0,8p |
| 6 | Tổng quan `GFL–R50–FPN` gốc & kiến trúc hệ thống V3 *(tách 3 lớp: Model/Train/Infer)* | 3 | TV1 | 1,2p |
| 7 | **Cải tiến chính (Model-centric):** `FPN_CARAFE_AMP` — cơ chế & khác biệt `FPN` gốc | 3 | TV1 | 1,2p |
| 8 | Suy luận `SAHI 2×2` + `Inner/Outer Gaussian Soft-NMS` *(tách inner vs outer)* | 3 | TV1 | 0,8p |
| 9 | Đối chứng tách nhân quả GĐ2 (`2×2`: `CARAFE` vs `DGQP`) & `DCNv2` | 3 | TV1 | 0,8p |
| 10 | **Dataset VisDrone2019-DET:** chia tập, `76` chuỗi video, 10 lớp, 4 cỡ vật, `iscrowd` | 4.1 | **TV2** | 1,0p |
| 11 | Dữ liệu nền V1 (`A1_1`, `TILES_DENS`) & bài học lọc nhãn (`B1/B2` ngắn gọn) | 4.1 | **TV2** | 0,7p |
| 12 | **Độ đo đánh giá:** `IoU`, `mAP/APs/AP75`, `@100` vs `@500`, FLOPs & **Bootstrap `K=76`** | 4.2 | **TV2** | 1,0p |
| 13 | **Cải tiến (Training-centric):** `HR 2000×1200` + phát hiện thiếu hội tụ `4.854v → 9.708v` | 3 | **TV2** | 1,0p |
| 14 | **Kết quả âm 1 (Thang đo):** `SNIP-MS` vs `MS-only` — vì sao xóa `55,12%` vật lớn | 3 / 5 | **TV2** | 0,8p |
| 15 | **Kết quả âm 2 (Gán nhãn):** `RFLA` vs `ATSS` — `73,69%` pos ngoài GT xung đột DFL | 3 / 5 | **TV2** | 0,8p |
| 16 | **Kết quả âm 3 (Tầng P2):** `CARAFE+P2` — `<8 px` tăng nhưng `8–16 px` sập `−1,31` | 3 / 5 | **TV2** | 0,8p |
| 17 | **Bảng kết quả tổng hợp V3 (`2×2` Lịch × Neck)** & kiểm định **Bootstrap 95% CI** | 4.3 | **TV2** | 1,0p |
| 18 | Phân tích chi tiết **10 lớp & 4 size bins** | 4.3 | **TV2** | 0,8p |
| 19 | **Tái lập 2 seed (`2026` & `2027`)** & xác nhận cuối trên **`test-dev` (`1.610` ảnh)** | 4.3 | **TV2** | 0,8p |
| 20 | **Chi phí & Đường cong Pareto** (`Params / FLOPs / VRAM / Latency`, `1p / 5p / 10p`) | 4.2 / 4.3 | TV1 | 0,8p |
| 21 | **Demo trực tiếp:** so sánh `C0 → DENS_SF → E212`, phóng to `<16 px`, TP/FP/FN | 4.4 | TV1 | 1,5p |
| 22 | Nhận xét, giới hạn trung thực & hướng phát triển *(Cảm ơn & Q&A)* | 5 | TV1 + TV2 | 0,6p |

*(Lưu ý: tổng thời lượng ~19 phút; nếu thầy giới hạn 15 phút thì gộp Slide 11 vào 10 và Slide 18 vào 17 để còn 20 slide vừa đẹp.)*

---

## 6. Sáu "quy tắc đỏ" tuyệt đối không vi phạm khi viết & nói

1. **Không dùng `@500` để tuyên bố vượt mốc `@100`:** luôn giữ `@100` là cột chính; `@500` là cột phụ cho cảnh đông (và không đánh đồng với official VisDrone toolkit).
2. **Không gọi `E211/E212` là "huấn luyện 12 epoch từ đầu":** nói đúng là *fine-tune `9.708` vòng (`~5,67` epoch trên `13.692` ảnh), khởi tạo lại optimizer/scheduler từ checkpoint `K09` (`A1_1 iter_9708.pth`)*.
3. **Không gộp `548 ảnh × 2 seed` thành `1.096` mẫu độc lập:** luôn tính bootstrap riêng trên `548` ảnh (`76` chuỗi) cho từng seed, rồi báo **trung bình 2 seed ± độ lệch giữa 2 seed**.
4. **Không phóng đại phạm vi `FPN_CARAFE_AMP`:** ghi nhận gain cho **toàn bộ cổ mạng `FPN_CARAFE_AMP`** (vì cũng đổi cấu trúc lateral `P6/P7`); riêng `AP75` (`+0,36`) và `APl` (`+2,02`) của `E212 vs E211` có CI cắt qua 0 nên **không** tuyên bố có ý nghĩa thống kê.
5. **Không so `C0` (1 lượt `1333×800`) với `E212` (5 lượt `2000×1200`) mà quên ghi chi phí:** luôn nêu rõ cả số đối chứng cùng 1 lượt `standard/full` (`21,38/12,52 → 24,22/14,22`) và mức tăng FLOPs.
6. **Minh bạch kỹ thuật:** ghi rõ `s2026` chạy Kaggle `2×T4` (`batch=4×2`), `s2027` chạy Modal `1×A100-40GB` (`batch=8`, tương đương kỳ vọng BN/GN); lỗi `ERROR` Kaggle ở `E211/E212` chỉ xảy ra tại Cell 8 tùy chọn `m4854` sau khi đã xong 100% train và 6/6 VAL chính; và `test-dev` đã từng được xem ở V1.
