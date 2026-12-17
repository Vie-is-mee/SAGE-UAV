# Tổng Quan Toàn Bộ Đồ Án CS331 — SAGE-UAV (V1 → V2 → V3)

> **Dành cho:** Thành viên 2 (**Nguyễn Minh Triết**) — tài liệu đọc một lần để nắm trọn vẹn bài toán, toàn bộ paper gốc & tham khảo, mọi ý tưởng đã thử, **kết quả thành công lẫn thất bại**, và tình hình hiện tại.
> **Cập nhật:** `17/12/2026` · **Khóa số liệu cứng:** `25/12/2026` *(dự kiến khóa sớm `18–19/12`)* · **Ngày bảo vệ:** `30/12/2026`
> **Nguồn sự thật:** Mọi con số dưới đây được trích trực tiếp từ các tệp JSON/log đo thật (`LICH_SU_THUC_NGHIEM.md`, `reports/tv1/RESULTS.md`, `reports/tv2/RESULTS.md`, `docs/v3/*.json`). **Không** tự ước lượng hay làm đẹp số liệu.
> **Đọc tiếp sau file này:** [PHAN_CONG_TV1_TV2_V3.md](PHAN_CONG_TV1_TV2_V3.md) *(chia việc 55/45 & phiếu điểm 100)* · [SO_TAY_BAO_VE_V3.md](SO_TAY_BAO_VE_V3.md) *(giải thích kỹ thuật từ gốc & 16 câu hỏi phản biện)*.

---

## Tóm tắt nhanh trong 60 giây

1. **Bài toán:** Phát hiện vật thể trên ảnh chụp từ drone (**VisDrone2019-DET**, 10 lớp) với nền detector **`GFL–ResNet50–FPN`** (MMDetection 3.3.0), trọng tâm là tăng độ chính xác tổng **`mAP`** và vật nhỏ **`APs`** ($< 32\times 32\text{ px}^2$) dưới trần chấm **`@100` hộp/ảnh**.
2. **Hành trình 3 phiên bản:**
   - **V1 *(đã bảo vệ vòng 1 ngày `08/12`)*:** Hướng **tăng cường dữ liệu (*data-centric*)** xuất phát từ paper `UAVGen` (CVPR 2026). Chốt `DENS_SF` đạt **`26,29 mAP / 18,90 APs`** trên VAL (`+4,91 / +6,38` so với baseline `C0 = 21,38 / 12,52`).
   - **V2 *(`12–15/12`, ĐÃ TẠM DỪNG)*:** Thử dùng **AnyDoor + LoRA** để sinh ảnh cho 3 lớp xe hiếm và vật nhỏ. Tạm dừng vì phiếu kiểm tra chất lượng sơ bộ (`select1-5088c5a7f9f4`) chỉ đạt **`4/45` mẫu** đạt đủ 6 tiêu chí.
   - **V3 *(`15/12 → nay`, HƯỚNG CHÍNH ĐỂ BẢO VỆ `30/12`)*:** Khóa cố định dữ liệu V1 (không sinh thêm ảnh), chuyển sang hướng **cải tiến mô hình & huấn luyện (*model- & training-centric*)** trực tiếp trên `GFL–ResNet50–FPN` để đáp ứng yêu cầu của thầy (mục *Phương pháp & điểm khác biệt* = **30/100 điểm**).
3. **Kết quả đột phá hiện tại (seed `2026`, `VAL 548 ảnh`, `5` lượt `@100`):**
   - Mô hình chốt **`E212` (`FPN_CARAFE_AMP 9.708v`, `large_soft/sliced`)** đạt **`30,69 mAP / 23,69 APs`** (cả hard NMS cũng đạt `30,12 / 23,02`).
   - Vượt V1 `DENS_SF` (`26,29 / 18,90`) tới **`+4,40 mAP / +4,79 APs`** (so với `K30` cùng seed `26,38 / 18,78`: **`+4,31 / +4,91`**), vượt ngưỡng mục tiêu tham vọng Mức A (`29,29 / 22,90`) **`+1,40 / +0,79`**.
4. **Đang chạy ngay lúc này:** 2 job train GPU **cuối cùng** của **seed `2027`** (`E217 HR-DENS` và `E218 FPN_CARAFE_AMP`) đang chạy song song trên Modal `A100-40GB` *(dự kiến xong ~`13:00–13:10` ngày `17/12`)*.
5. **Cổng `test-dev` vẫn đang ĐÓNG:** Chỉ mở **đúng 1 lần cuối** sau khi `E217–E218` xong và khóa xong trung bình 2 seed + bootstrap trên VAL. Sau đó **DỪNG train hoàn toàn** để tập trung báo cáo, slide, demo và luyện hỏi đáp.

```mermaid
flowchart LR
    C0["Baseline C0\nGFL-R50-FPN 1333x800\n1p: 21.38 / 12.52"] --> V1["V1: Data-centric (08/12)\nA1-1 + TILES_DENS + SAHI\nDENS_SF: 26.29 / 18.90 (2s)"]
    V1 --> V2["V2: AnyDoor + LoRA (12-15/12)\nSinh ảnh vật nhỏ/lớp hiếm\nPilot: 4/45 -> TẠM DỪNG"]
    V1 --> V3["V3: Model & Training-centric (15/12+)\nFPN_CARAFE_AMP + HR 2000x1200\n+ 9.708v + Soft-NMS\nE212 (s2026): 30.69 / 23.69"]
    V3 --> G4["GĐ4: Seed 2027 (đang chạy)\nE217 vs E218 trên Modal A100\n-> Bootstrap -> 1 lần test-dev"]
```

---

## Phần 1 · Mô tả bài toán & Bộ dữ liệu `VisDrone2019-DET`

### 1.1. Phát biểu bài toán
- **Đầu vào:** Ảnh màu RGB chụp từ flycam/UAV trên cao $I \in \mathbb{R}^{H \times W \times 3}$ (độ phân giải phổ biến `960×540` đến `2000×1500` px).
- **Đầu ra:** Tập các phát hiện $\{(b_i, c_i, s_i)\}$ gồm:
  - $b_i = (x_1, y_1, x_2, y_2)$: tọa độ khung bao (*bounding box*).
  - $c_i \in \{1, \dots, 10\}$: nhãn lớp trong 10 lớp VisDrone.
  - $s_i \in [0, 1]$: điểm tin cậy (*confidence score*).
- **Mục tiêu V3 (đăng ký trước trong [JOINT_ROADMAP_V3.md](JOINT_ROADMAP_V3.md)):**
  - **Mức A (tham vọng):** Trên `VAL 548 ảnh`, cắt lát `2×2` (`5` lượt/ảnh), chấm **`@100`**, trung bình **2 seed (`2026` & `2027`)** đạt **`≥ 29,29 mAP` và `≥ 22,90 APs`** (`≥ +3,0 mAP / +4,0 APs` so với V1 `DENS_SF 26,29 / 18,90`), cả 2 seed cùng chiều tăng, khoảng tin cậy 95% paired bootstrap (`N=548` ảnh & `K=76` chuỗi video) `> 0`, và xác nhận **1 lần** trên `test-dev`.
  - **Mức B (dự phòng):** Nếu chưa chạm Mức A thì **không** hạ ngưỡng rồi tự nhận đạt Mức A; khóa cấu hình tốt nhất có bằng chứng lặp lại 2 seed.

### 1.2. Tại sao ảnh UAV khó? (4 nút thắt chính)
1. **Vật thể siêu nhỏ:** Sau khi resize về `1333×800`, kích thước trung bình trên tập train chỉ `28,3 px` (trung vị `20,6 px`, **`36,4%` vật `< 16 px`** — đo ở `E013`). Khi đi qua backbone giảm kích thước `stride 8, 16, 32`, vật `< 8 px` gần như mất sạch chi tiết.
2. **Mật độ siêu dày & che khuất:** Một ảnh ngã tư có thể chứa `100–300+` xe máy/người đứng sát nhau. Ở tập `R1` mosaic, trung bình có tới `135,9` vật/ảnh (`608/750` ảnh vượt `100` vật).
3. **Lệch phân bố lớp & vùng `iscrowd`:** `car` chiếm `36,3%` trong khi `bus` chỉ `0,6%`. Ngoài ra `VAL` có `14.100` vùng `iscrowd` / `ignored region` (vật quá mờ, đám đông, ngoài 10 lớp).
4. **Tính phụ thuộc chuỗi video:** `548` ảnh `VAL` được cắt từ **`76` chuỗi video drone** (`1` đến `35` frame/chuỗi) → các frame cùng video giống góc quay, nên **bắt buộc** phải kiểm định thêm **cluster bootstrap theo `76` chuỗi**, không chỉ giả định 548 ảnh độc lập.

### 1.3. Cấu trúc chia tập & thống kê VisDrone2019-DET
| Tập dữ liệu | Số ảnh | Số nhãn dương (non-crowd) | `iscrowd` | Vai trò & quy tắc chống rò rỉ |
|---|---:|---:|---:|---|
| `TRAIN-FIT` | `5.474` | — | — | Train nền TV2 V1 & chia tập train chung |
| `TRAIN-MONITOR` | `997` | — | — | Dùng khai thác lỗi / chẩn đoán không chạm VAL |
| **Tổng `TRAIN` thật** | **`6.471`** | — | — | Dùng để train (không bao giờ trộn VAL) |
| `A1_1` *(Copy-Paste mosaic)* | `750` | — | — | 15 ô `256 px` mật độ ghép lưới `3×5` (`1280×768`) |
| `R1` *(Copy-Paste ngẫu nhiên)* | `750` | `101.956` | — | Dùng cho đối chứng TV1 & chuỗi B1/B2 của TV2 V1 |
| `TILES_DENS` (`s2026`) | `6.471` | `193.220` | `68.649` *(60.480 gốc + 8.169 cắt biên)* | 1 lát/ảnh (`select=density, min_vis=0,5, ρ=0,25`) |
| `TILES_DENS` (`s2027`) | `6.471` | `193.263` | `69.895` *(61.850 gốc + 8.045 cắt biên)* | Dùng cho GĐ4 `seed 2027` (`E217–E218`) |
| **`VAL`** (`76` chuỗi video) | **`548`** | **`38.759`** | **`14.100`** | Phát triển & chọn cấu hình *(ghi nhận rủi ro selection bias)* |
| **`Test-dev`** | **`1.610`** | — | — | Chỉ mở **1 lần** sau khi khóa VAL *(đã từng xem ở V1)* |

- **Phân bố 10 lớp trên `VAL` (`38.759` GT dương):** `car` `14.064` (`36,3%`), `pedestrian` `8.844` (`22,8%`), `people` `5.125` (`13,2%`), `motor` `4.886` (`12,6%`), `van` `1.975` (`5,1%`), `bicycle` `1.287` (`3,3%`), `tricycle` `1.045` (`2,7%`), `truck` `750` (`1,9%`), `awning-tricycle` `532` (`1,4%`), `bus` `251` (`0,6%`).
- **Phân bố 4 nhóm kích thước trên `VAL` (theo $\sqrt{w \cdot h}$):** `< 8 px`: **`2.342` (`6,0%`)** · `8–16 px`: **`9.608` (`24,8%`)** · `16–32 px`: **`14.625` (`37,7%`)** · `≥ 32 px`: **`12.184` (`31,4%`)**. *(Riêng nhóm `8–32 px` chiếm `24.233 / 38.759 = 62,5%`!)*
- **Khác biệt giao thức chấm (rất quan trọng khi so với paper):**
  - **Giao thức chính của nhóm (`@100`):** cắt tối đa `100` hộp có điểm cao nhất **chung cho cả 10 lớp** trên mỗi ảnh (`src/eval_maxdets.py`), rồi chấm `COCOeval`.
  - **Giao thức phụ (`@500`):** cắt `500` hộp/ảnh cho cảnh đông (chỉ dùng tham khảo, **không bao giờ** lấy số `@500` để tuyên bố vượt mốc `@100`, và không đồng nhất với official VisDrone toolkit).
  - **Giao thức bài báo `UAVGen` (`E027`):** `COCOeval` mặc định (`maxDets = 100` **cho từng lớp**). Cùng một tệp dự đoán `C0`, đổi từ `@100` chung sang giao thức bài báo đã tự tăng từ `21,38` lên **`23,03 mAP`** (`+1,65`)!

---

## Phần 2 · Toàn bộ Paper gốc & Paper tham khảo (24 tài liệu đã kiểm)

### 2A. Dataset, Framework & Detector gốc (Nền tảng V3)

| STT | Tên gọn & Hội nghị | Tác giả / Link đã kiểm | Ý tưởng cốt lõi (1 câu) | Nhóm dùng thế nào? |
|---:|---|---|---|---|
| 1 | **VisDrone** (TPAMI 2021) | Zhu et al. — [arXiv:2001.06303](https://arxiv.org/abs/2001.06303) · [GitHub](https://github.com/VisDrone/VisDrone-Dataset) | Bộ dữ liệu chuẩn phát hiện & theo dõi vật thể từ drone (10 lớp). | Bộ dữ liệu duy nhất của toàn đồ án (`VisDrone2019-DET`). |
| 2 | **MMDetection** (2019) | Chen et al. — [arXiv:1906.07155](https://arxiv.org/abs/1906.07155) | Thư viện mã nguồn mở PyTorch cho object detection. | Khóa cứng phiên bản `mmdet==3.3.0`, `mmcv==2.1.0`, `mmengine==0.10.4`, `torch==2.1.2+cu121`. |
| 3 | **ResNet** (CVPR 2016) | He et al. — [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) | Mạng tích chập có kết nối tắt (*residual/skip connection*). | Backbone `ResNet-50` (`norm_eval=True`, đóng băng BatchNorm). |
| 4 | **FPN** (CVPR 2017) | Lin et al. — [arXiv:1612.03144](https://arxiv.org/abs/1612.03144) | Kim tự tháp đặc trưng top-down kết hợp ngữ nghĩa tầng sâu và chi tiết tầng nông. | Cổ mạng gốc `P3–P7` (`stride 8..128`), dùng nearest-neighbor upsample — **đối chứng chính của `FPN_CARAFE_AMP`**. |
| 5 | **ATSS** (CVPR 2020) | Zhang et al. — [arXiv:1912.02424](https://arxiv.org/abs/1912.02424) | Chọn mẫu dương/âm thích nghi theo `mean + std` IoU của `topk=9` điểm gần nhất nằm trong GT. | Bộ gán nhãn mặc định của GFL (`0,0%` positive ngoài GT) — **đối chứng của `NWD` và `RFLA`**. |
| 6 | **GFL ★** (NeurIPS 2020) | Li et al. — [arXiv:2006.04388](https://arxiv.org/abs/2006.04388) · [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html) | **Detector gốc chính của đồ án:** gộp lớp + chất lượng hộp bằng `QFL` và học phân phối 4 biên rời rạc bằng `DFL`. | Nền tảng `gfl_r50_fpn_1x_coco.py` (đổi `num_classes=10`, linear LR scaling). |

### 2B. Paper khởi đầu nhánh tăng cường & sinh dữ liệu (V1 & V2)

| STT | Tên gọn & Hội nghị | Tác giả / Link đã kiểm | Ý tưởng cốt lõi | Nhóm kế thừa gì & **KHÔNG** lấy gì? | Kết quả |
|---:|---|---|---|---|---|
| 7 | **UAVGen** (CVPR 2026) | Li et al. — [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Visual_Prototype_Conditioned_Focal_Region_Generation_for_UAV-Based_Object_Detection_CVPR_2026_paper.html) · [Supp](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Li_Visual_Prototype_Conditioned_CVPR_2026_supplemental.pdf) | **Paper gốc ban đầu (V1):** chọn vùng tiêu điểm theo mật độ (`FRE-DP`), sinh ảnh bằng `VPC-DM` (`FLUX.1-dev + ControlNet`), sửa nhãn. | Kế thừa ý tưởng chọn vùng mật độ (`A1-1`) và sửa nhãn. **KHÔNG** tái tạo `VPC-DM` (chưa có mã/trọng số, không vừa T4 16 GB). | `A1-1` `+0,42 mAP` theo giao thức bài báo *(UAVGen gốc `+1,4`)*. |
| 8 | **AeroGen** (CVPR 2025) | Tang et al. — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_AeroGen_Enhancing_Remote_Sensing_Object_Detection_with_Diffusion-Driven_Data_Generation_CVPR_2025_paper.html) | Sinh dữ liệu ảnh viễn thám bằng diffusion có điều kiện. | Chỉ tham khảo làm mốc đối chiếu trong báo cáo V1 (`+0,4` theo bảng UAVGen). | Tham khảo |
| 9 | **Copy-Paste** (CVPR 2021) | Ghiasi et al. — [arXiv:2012.07177](https://arxiv.org/abs/2012.07177) | Cắt dán đối tượng đơn giản để tăng cường dữ liệu. | V1 thay `VPC-DM` bằng cắt dán vùng có kiểm soát lên lưới mosaic `3×5` (`A1_1`, `R1`). | Nhẹ (`108 s` CPU), không tạo ngoại hình mới. |
| 10 | **Context Copy-Paste** (ECCV 2018) | Dvornik et al. — [arXiv:1807.07428](https://arxiv.org/pdf/1807.07428#page=9) | Dán vật giữ đúng ngữ cảnh & tỷ lệ khung hình (*isotropic resize*). | V2 dùng kiểm tra thao tác co giãn giữ tỷ lệ (`E186`, scale tối đa `1,5`). | Chẩn đoán V2 |
| 11 | **AnyDoor** (CVPR 2024) | Chen et al. — [arXiv:2307.09481](https://arxiv.org/abs/2307.09481) | Chèn đối tượng *zero-shot* vào vị trí chỉ định dựa trên ảnh mẫu. | **Paper chính V2** (dán 3 lớp xe hiếm `bus/tricycle/awning-tricycle` theo ROI). | **TẠM DỪNG** (`4/45` mẫu đạt pilot). |
| 12 | **LoRA** (ICLR 2022) | Hu et al. — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) | Fine-tune tiết kiệm tham số bằng ma trận hạng thấp. | V2 gắn LoRA lên `18` module Q/V của AnyDoor (`117.504` tham số, `200` bước, `E174–E175`). | **TẠM DỪNG** cùng V2. |
| 13 | **DINOv2** (TMLR 2024) | Oquab et al. — [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) | Backbone trích đặc trưng tự giám sát mạnh. | Dùng làm encoder trích đặc trưng ảnh mẫu bên trong AnyDoor V2. | **TẠM DỪNG** cùng V2. |

### 2C. Paper cải tiến Kiến trúc, Gán nhãn & Huấn luyện (Trọng tâm V3)

| STT | Tên gọn & Hội nghị | Tác giả / Link đã kiểm | Ý tưởng cốt lõi | Nhóm kế thừa gì & **KHÔNG** lấy gì? | Kết quả V3 |
|---:|---|---|---|---|---|
| 14 | **CARAFE ★** (ICCV 2019) | Wang et al. — [arXiv:1905.02188](https://arxiv.org/abs/1905.02188) | Phóng to đặc trưng **theo nội dung ảnh**: nén kênh (`256→64`), dùng `3×3` dự đoán kernel `5×5` riêng cho từng pixel đích. | Dùng `FPN_CARAFE_AMP` (`P3–P7`, bọc `feature_reassemble` trong `fp32` cho AMP). **Lưu ý:** lớp này cũng đổi lateral `P6/P7`, nên ghi nhận gain cho **toàn bộ neck**. | **THÀNH CÔNG!** `+0,70/+0,71` (`4.854v`), **`+0,54/+0,57`** (`9.708v`, `p=0,0`, chỉ `+0,87%` FLOPs). |
| 15 | **GFLv2** (CVPR 2021) | Li et al. — [arXiv:2011.12885](https://arxiv.org/abs/2011.12885) | Thêm `DGQP` đọc hình dạng phân phối 4 biên (top-k) để chấm lại chất lượng hộp. | Cài `GFLv2Head` (`reg_topk=4, reg_channels=64, add_mean=True`, `QFL` `fp32`), giữ nguyên FPN để tách nhân quả (`E205`). | **KHÔNG RÕ → TẮT** (`28,12` vs `28,14`, CI cắt 0). |
| 16 | **DCNv2** (CVPR 2019) | Zhu et al. — [arXiv:1811.11168](https://arxiv.org/pdf/1811.11168) | Tích chập biến dạng (*deformable conv*) tự dịch lưới lấy mẫu theo hình dạng vật. | Thay `13` conv `3×3` ở `C3–C5` (`E193`). **KHÔNG** dùng feature mimicking. | **ÂM / LOẠI** (`+0,11/+0,28` std; `24,92` large). |
| 17 | **TPH-YOLOv5** (ICCVW 2021) | Zhu et al. — [CVF](https://openaccess.thecvf.com/content/ICCV2021W/VisDrone/papers/Zhu_TPH-YOLOv5_Improved_YOLOv5_Based_on_Transformer_Prediction_Head_for_Object_ICCVW_2021_paper.pdf) | Thêm tầng dự đoán độ phân giải cao `P2` (`stride 4`) cho vật siêu nhỏ VisDrone. | Kế thừa ý tưởng thêm `P2` trên GFL (`start_level=0, num_outs=6`, chuyển trọng số theo stride). **KHÔNG** dùng YOLOv5/Transformer head. | **ÂM / LOẠI** (`P2-SF` và `E215 CARAFE+P2`). |
| 18 | **QueryDet** (CVPR 2022) | Yang et al. — [arXiv:2103.09136](https://arxiv.org/pdf/2103.09136) | Cân bằng trọng số loss theo tầng (`RB`, `1..2,6`) khi thêm `P2` & khảo sát tăng độ phân giải trên VisDrone (Hình 4). | Kế thừa `RB` ở `P2RB-SF` và động lực **tăng cỡ ảnh `2000×1200`** (`HR-DENS`). **KHÔNG** dùng `QueryHead`/`CSQ`. | `P2RB` loại; **`HR 2000×1200` THÀNH CÔNG** (`+1,19/+2,06`). |
| 19 | **SNIP** (CVPR 2018) | Singh & Davis — [arXiv:1711.08189](https://arxiv.org/abs/1711.08189) | Huấn luyện đa tỷ lệ và che gradient các vật nằm ngoài khoảng kích thước hợp lệ. | Thử `RandomChoiceResize(1333/1666/2000)` + `SNIP(240)` với `ignore_iof_thr=0,5` (`E196`). | **ÂM / LOẠI** (`−1,30 mAP`; xóa `55,12%` pos `≥96 px`). |
| 20 | **RFLA** (ECCV 2022) | Xu et al. — [arXiv:2208.08738](https://arxiv.org/abs/2208.08738) | Gán nhãn bằng khoảng cách KLD giữa trường tiếp nhận Gaussian và GT để cứu vật siêu nhỏ. | Cài `RFLAAssigner` (`KLD`, HLA 2 giai đoạn `topk=3/1`) thay `ATSS` trên GFL (`E198`). | **ÂM / LOẠI** (`−2,35 mAP`, `AP75 −3,69`, xung đột DFL). |
| 21 | **NWD** (2021) | Wang et al. — [arXiv:2110.13389](https://arxiv.org/abs/2110.13389) | Dùng khoảng cách Wasserstein chuẩn hóa thay IoU cho vật nhỏ. | V1 thay IoU bằng `NWDOverlaps2D` bên trong `ATSS` (`K20 / E013`, giữ nguyên loss & NMS). | **ÂM / LOẠI** (`21,9 / 13,0`, giảm `APs`). |

### 2D. Paper Cắt lát & Hậu xử lý suy luận

| STT | Tên gọn & Hội nghị | Tác giả / Link đã kiểm | Ý tưởng cốt lõi | Nhóm dùng thế nào? | Kết quả |
|---:|---|---|---|---|---|
| 22 | **SAHI ★** (ICIP 2022) | Akyon et al. — [arXiv:2202.06934](https://arxiv.org/pdf/2202.06934) | Cắt ảnh thành lát chồng lấn lúc suy luận (và *sliced fine-tuning*) để bắt vật nhỏ. | Cắt lưới **`2×2` chồng `20%` + 1 lượt toàn ảnh (`5` lượt)**, kết hợp **lọc mép trong `2 px`** của nhóm. | **THÀNH CÔNG!** (kết hợp `SF_T` & `DENS_SF`). |
| 23 | **Soft-NMS ★** (ICCV 2017) | Bodla et al. — [arXiv:1704.04503](https://arxiv.org/abs/1704.04503) | Thay vì xóa thẳng hộp chồng lấp (`score=0`), hạ mềm điểm theo hàm Gauss $\exp(-\text{IoU}^2/\sigma)$. | Đặt **Gaussian Soft-NMS ($\sigma=0,5$)** ở **cả 2 tầng**: `inner` (trong lát) và `outer` (khi gộp 5 lát). | **THÀNH CÔNG!** **`+0,57 / +0,67`** trên `E212`. |
| 24 | **WBF** (IVC 2021) | Solovyev et al. — [arXiv:1910.13302](https://arxiv.org/abs/1910.13302) | Trộn trung bình có trọng số các hộp chồng lấp thay vì NMS. | Đối chứng trong `E019` trên `SF_T`. | **KHÔNG ĐẠT NGƯỠNG** (`+0,09/+0,07`, trong nhiễu). |

*(Ghi chú: trong `LICH_SU_THUC_NGHIEM.md` còn nhắc tới 1 đường link dự phòng `arXiv:2604.02966` và `RemDet` ở giai đoạn khảo sát nhưng nhóm không cài đặt thực nghiệm; phương pháp **Paired Bootstrap** là kỹ thuật thống kê cổ điển, nhóm chạy với `B=1.000`, `default_rng(2026)`.)*

---

## Phần 3 · Mọi ý tưởng & Toàn bộ lịch sử thử nghiệm (Thành công & Thất bại)

### 3.1. Giai đoạn V1 — Hướng Data-centric (đã bảo vệ vòng 1 ngày `08/12/2026`)

#### A. Đối chiếu baseline gốc `C0` với bài báo `UAVGen` (`E027–E028`)
- Bài báo `UAVGen` `"Real only"` (8×RTX 3080Ti, batch 16, LR 0,005, 12 epoch, `1333×800`, `COCOeval` mặc định): **`24,5 mAP / 42,1 AP50 / 15,4 APs`**.
- `C0` của nhóm (`2×T4`, batch 8, LR 0,005): **`21,38 / 12,52`** (giao thức `@100` chung) → **`23,03 / 14,00`** (`s2026`) và **`23,09 / 14,01`** (`s2027`) khi chấm lại bằng đúng giao thức bài báo (TB `23,06`).
- `C0_PLR` (`K43`, thử hạ LR theo bài báo `0,005 @ batch 16` → `0,0025` hiệu dụng): tụt xuống **`21,11 / 12,60`** → không dùng.
- *Kết luận trung thực:* chưa tái lập tuyệt đối con số `24,5` của bài báo (chênh `~1,4 mAP` do khác phần cứng/batch), nên mọi so sánh của nhóm đều đối chiếu trực tiếp với **`C0` tự chạy của nhóm**.

#### B. Các thử nghiệm TV1 trong V1 (`TRAIN 6.471` ảnh, `GFL–R50–FPN`, `1333×800`, `@100`)

| Mã / Tên | Ý tưởng | `VAL @100` (`mAP / APs`) | `Test-dev @100` (`mAP / APs`) | Kết quả |
|---|---|---:|---:|---|
| `C0` (`K05`) | Baseline gốc, `9.708v`, 1 lượt toàn ảnh | `21,38 / 12,52` *(5p: `22,23/14,85`)* | `17,49 / 8,44` *(5p: `19,13/11,25`)* | **MỐC GỐC** |
| `R1` | +750 mosaic Copy-Paste **ngẫu nhiên**, `9.708v` | 1p `21,32 / 12,69` · 5p `22,42 / 15,34` | 1p `17,41 / 8,49` · 5p `19,29 / 11,57` | Ngang `C0` |
| `A1-1` (`K09/K13`) | +750 mosaic Copy-Paste **mật độ (`FRE-DP`)**, 2 seed | `s26`: `21,79/13,10` (5p `22,51/15,40`)<br>`s27`: `21,59/13,09` (5p `22,46/15,45`) | `s26`: `17,65/8,81` (5p `19,50/11,76`)<br>`s27`: `17,51/8,62` (5p `19,45/11,63`) | **ĐẠT (Nền K09/K13)** |
| `A1-3` (`① SC-FRS`) | Chọn vùng có trọng số kích thước/độ phủ | 1p `21,70/12,99` · 5p `22,54/15,50` | 1p `17,64/8,66` · 5p `19,35/11,60` | Ngang `A1-1` (trong nhiễu) |
| `③ v1` / `③ v2 (A3)` / `D1400` | Chọn vùng theo lỗi teacher & tăng liều lượng 1.400 mosaic | `③ v1`: `21,2 / 12,6` *(A3/D1400 không đạt)* | — | **ÂM / LOẠI** |
| `COMB-A` (`①+③`) | Gộp `SC-FRS` + `EADA` | 1p `21,77/13,20` · 5p `22,65/15,75` | 1p `17,56/8,61` · 5p `19,44/11,77` | Ngang `A1-1` trên test-dev |
| `K20 NWD` (`E013`) | Thay IoU bằng `NWD` trong `ATSS` | `21,9 / 13,0` | — | **ÂM / LOẠI** (`APs −0,1`) |
| `E015` *size-gated* | Gộp hộp: `≥32 px` lấy toàn ảnh, `<32 px` lấy lát | `22,51 → 22,57` *(5/6 mô hình giảm nhẹ)* | **`19,50 → 18,66`** *(6/6 giảm `0,7–1,0`)* | **ÂM / LOẠI** |
| `E016` lưới `3×3` | Cắt lát `3×3` (10 lượt) thay `2×2` | **`19,63 / 12,30`** *(tụt mạnh so `22,51`)* | — | **ÂM / LOẠI** (lệch scale `~2,6×`) |
| `E017 SF_C` | Từ `A1-1`, +`4.854v` **không** thêm lát (đối chứng) | TB 2s 5p: `23,85 / 16,65` | TB 2s 5p: `20,07 / 12,29` | Đối chứng |
| `E017 SF_T` | Từ `A1-1`, +`4.854v` trên `~6.198` lát **ngẫu nhiên** | TB 2s 5p: `25,82 / 18,27` | TB 2s 5p: `21,24 / 12,69` | **ĐẠT (`+1,97` vs `SF_C`)** |
| `E019` lọc mép / merge | Ablation trên `SF_T` (TB 2 seed) | Tắt lọc mép: `25,36` (**`−0,46`**)<br>`GreedyNMM`: `22,72` (**`−3,10`**)<br>`WBF`: `25,91` (`+0,09`) | — | **Giữ NMS 0,6 + lọc mép 2 px** |
| `E018a SF_NAIVE` | Lát ngẫu nhiên, giữ box cắt biên `min_vis=0,1` | TB 2s 5p: `26,18 / 18,63` | TB 2s 5p: `21,29 / 12,80` | Tăng nhẹ (`+0,36` VAL) |
| `E018b SAGE_SF` | Lát chọn theo `①+③` (`ρ=0,25`, `iscrowd 0,5`) | TB 2s 5p: `26,26 / 18,87` | TB 2s 5p: `21,28 / 12,84` | Ngang `DENS_SF` (trùng `87,2%` lát) |
| **`E020 DENS_SF` ★** | Lát chọn theo **mật độ** (`TILES_DENS`, `ρ=0,25`) | **TB 2s: `26,29 / 18,90`**<br>*(`s26`: `26,38/18,78`, `s27`: `26,20/19,01`)* | **TB 2s: `21,31 / 12,80`**<br>*(`s26`: `21,34/12,86`, `s27`: `21,27/12,73`)* | **ĐẠT — MỐC CHỐT V1** |
| `E021 DENS_NAIVE` | Gộp lát mật độ + `naive 0,1` | TB 2s 5p: `26,23 / 18,83` | — | **BÃO HÒA / LOẠI** |

- **Phân rã mức tăng V1 (`C0 → DENS_SF`, `@100`, TB 2 seed):** `+0,31/+0,58` (`A1-1`) + `+0,80/+2,33` (cắt lát `2×2`, trong đó lọc mép `+0,46`) + `+1,36/+1,22` (`SF_C` train thêm) + `+1,97/+1,62` (`SF_T` fine-tune lát) + `+0,47/+0,63` (`DENS_SF` chọn lát mật độ) = **`+4,91 mAP / +6,38 APs`** trên VAL (`+3,82 / +4,36` trên `test-dev`).

#### C. Các thử nghiệm TV2 trong V1 *(tách riêng: chạy trên `TRAIN-FIT 5.474 + R1`, **KHÔNG trộn** vào bảng `6.471` ở trên!)*

| Mã / Tên | Ý tưởng | `VAL full @100` (`mAP / APs`) | `Test-dev full @100` | Kết quả |
|---|---|---:|---:|---|
| `R0_fit` | Teacher `GFL` thuần ảnh thật `5.474` ảnh | `19,80 / 11,40` (`AP75 20,40`) | — | Mốc TV2 V1 |
| `Fixed` (`K34`) | Trộn cố định `30%` `R1`, đủ `750` ảnh, 0 sửa hộp | `19,0 / 11,4` *(K34: `18,98/11,38`)* | `15,52 / 7,53` | Đối chứng |
| `B1-v1` | Luật loại nguyên ảnh tổng hợp nếu `n_review > 0` | Loại sạch **`750/750` ảnh** *(vì trần `top-100`)* | — | **ÂM → đổi sang `B1-v2`** |
| `B2-v1` / `E1` / `E2` (`K35–K37`) | Lọc Top-25% chất lượng (`188/750`) + lịch lều `30%` | `16,8 / 9,5` (`B2`), `16,9 / 9,7` (`E1`), `18,4 / 11,3` (`E2`) | — | **ÂM** *(phát hiện bias loại ảnh giàu vật nhỏ `78,7%`)* |
| `E3 B1-v2` (`K38`) | Cổng ổn định lật ngang: chỉnh `6.874/101.956` hộp (`6,7%`), cắt `−50,9%` ca chỉnh nhiễu vật `tiny` | TV2 eval: `19,2 / 11,7` (`AP75 19,8`) · `K38`: `19,23 / 11,87` | `15,71 / 7,68` | **ĐẠT** *(audit người chấm: `24/43 = 55,81%`)* |
| **`E4 SN-SCS` ★** | Lịch phân tầng thang đo giảm `40% → 20%`, giữ đủ `750` ảnh | **`19,0 / 11,8`** *(+2,2/+2,3 vs `B2-v1`)* | Chưa đo | **ĐẠT (nhánh TV2 gốc)** |
| `COMB-B` (`SN-SCS`) | Gộp `E3` (`B1-v2`) + đúng lịch `E4` (`SN-SCS`) | `18,9 / 11,5` | Chưa đo | **TRUNG TÍNH** *(chưa cộng hưởng ở 1 seed)* |
| `K41` (`cooloff 12%`) | `B1-v2` + lịch `cooloff` (`18%→0%`) *(TV1 chạy thêm, **KHÔNG phải `COMB-B SN-SCS`**)* | `19,95 / 11,64` | `16,83 / 8,32` | **ĐẠT (tách riêng)** |
| `K40/K42b` (`SAGE_FINAL_SF`) | Đủ `6.471` ảnh + `A1-1` + `cooloff` + `SF` (1 seed, 5p) | `26,29 / 18,77` | `21,19 / 12,76` | Ngang `DENS_SF` |

---

### 3.2. Giai đoạn V2 — Sinh ảnh `AnyDoor + LoRA` (`12–15/12/2026` — ĐÃ TẠM DỪNG)
- **Mục tiêu:** Dùng `AnyDoor` (CVPR 2024) + `LoRA` sinh thêm 3 lớp xe hiếm (`bus`, `tricycle`, `awning-tricycle`) thay cho Copy-Paste; dự kiến chia TV1 làm `AnyDoor` (`C1/C2/C3`), TV2 làm `GFL` (`C4 P2 / C5 warm-start / C6 làm sạch nhãn`).
- **Đã thực hiện:** `E152–E153` chẩn đoán teacher; `E168–E170` sinh ảnh AnyDoor frozen (`30` mẫu/lô) & đối chứng inpaint Telea (`E169`, `9` mẫu); `E174–E175` fine-tune LoRA (`200` bước, `117.504` tham số, `18` module Q/V, `27–34` mẫu). Toàn bộ output đã xác minh hash sạch.
- **Lý do tạm dừng ngày `15/12`:** Trên phiếu kiểm tra chất lượng sơ bộ `select1-5088c5a7f9f4` *(1 người chấm)*, chỉ **`4/45` mẫu** đạt đủ cả 6 tiêu chí ở mỗi nhánh. Tốn quá nhiều GPU mà chất lượng vật nhỏ chưa đủ tin cậy trước hạn `25/12`.
- **Ranh giới trung thực:** **Không** tuyên bố đã chứng minh AnyDoor làm giảm AP (vì chưa train detector trên ảnh AnyDoor); chỉ ghi *tạm dừng vì rào cản khả thi & chất lượng vật nhỏ*.

---

### 3.3. Giai đoạn V3 — Hướng `Model- & Training-centric` trên `GFL–R50–FPN` (`15/12 → nay`)

> **Thiết lập khóa chung (mọi nhánh seed `2026`):** cùng checkpoint xuất phát `K09` (`A1_1 iter_9708.pth`, SHA-256 `b865c8c8...`), cùng dữ liệu `train_fit + train_monitor + A1_1 + TILES_DENS` (`13.692` ảnh; `TILES_DENS = 6.471` lát / `193.220` pos), cùng `effective batch = 8`, `lr = 0,005`, AMP. **Lưu ý:** đây là **fine-tune thích nghi từ `K09`**, **không** phải train 12 epoch từ đầu!

#### A. Mở đầu V3 (`E191–E195`) — Sàng lọc `P2`, `DCN`, `HR` & `Soft-NMS`
| Mã / Tên | Thay đổi (`4.854v` từ `K09`) | `VAL 548 @100` (`mAP / APs`) | Kết quả |
|---|---|---|
| `P2-SF` / `P2RB-SF` (`E192`) | Thêm tầng `P2` ± `RB` ở `1333×800` (dữ liệu `6.198` lát `SF_T`) | `P2`: `26,15 / 18,65` · `P2RB`: `26,46 / 18,69` *(vs `K30 26,38/18,78`: `+0,08/−0,09`; VRAM `12.649 MB`)* | **ÂM / LOẠI** |
| `DCN-DENS` (`E193`) | Thay `13` conv `3×3` `C3–C5` bằng `DCNv2` | `std/sl`: `26,49 / 19,06` (`+0,11/+0,28`) · `large/sl`: `24,92 / 18,81` | **ÂM / LOẠI** |
| **`HR-DENS` (`E194`) ★** | Giữ `FPN` gốc, tăng cỡ ảnh train **`1333×800 → 2000×1200`** | `std/sl`: `27,49 / 19,69` · **`large/sl` (hard): `27,57 / 20,84`** (`+1,19/+2,06` vs `K30`) | **ĐẠT (Nền V3)** |
| `hr_multiscale` / `hr_flip` | Hậu xử lý CPU `10p` NMS 2 tỷ lệ / TTA lật ngang | `10p NMS`: `27,91 / 20,53` · `flip TTA`: `27,74 / 21,01` | Nhẹ / tốn 2× lượt |
| **`E195` Soft-NMS ★** | **Gaussian Soft-NMS ($\sigma=0,5$)** trên `HR-DENS` (inner & outer) | `1p large/full`: **`27,33 / 19,51`** · **`5p large_soft/sl`: `28,14 / 21,54`** · `10p HHS`: **`28,68 / 21,34`** | **ĐẠT (Chốt)** |

- **Phân rã `E195`:** `APl` tụt khi lên `2000×1200` chủ yếu do tăng độ phân giải (**`−7,47`**, `47,63 → 40,16`), chứ không phải do Soft-NMS (inner `−1,34`, outer `−0,19`). Chồng 3 tầng Soft-NMS (`Soft/Soft/Soft 10p`: `28,59/21,28`) hơi yếu hơn `Hard/Hard/Soft 10p` (`28,68/21,34`).

#### B. Giai đoạn 1 (Sàng lọc 3 trụ cột độc lập, `E196–E198`) & Giai đoạn 2 (Tách nhân quả `2×2`, `E205–E207`) — `4.854v`, `2000×1200`

| Mã / Tên | Thành phần | `hard 5p @100` (`mAP/APs/AP75/APl`) | `soft 5p @100` (`mAP/APs/AP75/APl`) | Cluster CI 95% (`K=76`, `soft mAP` vs `HR-DENS`) | Kết quả |
|---|---|---|---|---|---|
| `HR-DENS` `(0,0)` | `FPN` + `GFLHead` | `27,57 / 20,84 / 29,22 / 40,16` | `28,14 / 21,54 / 29,62 / 38,63` | — | Đối chứng |
| `E196 SNIP-MS` | Đa tỷ lệ + `SNIP(240)` + `ignore=0,5` | `26,27 / 19,91 / 27,90 / 36,74` | `27,02 / 20,68 / 28,43 / 36,26` | *(`A1 vs E196` hard: `+0,37 [+0,218, +0,498]`, `p=0,0`; soft: `[+0,019, +0,425]`)* | **ÂM / LOẠI** |
| `E207 A1 MS-only` | Tách riêng đa tỷ lệ (`ignore=-1`) | `26,64 / 20,10 / 28,14 / 39,97` | `27,25 / 20,78 / 28,59 / 39,14` | `[-1,200, -0,644]` *(hard: `[-1,266, -0,634]`)* | **ÂM / LOẠI** |
| `E198 RFLA-HR` | Thay `ATSS` bằng `RFLA` | `25,22 / 19,14 / 25,53 / —` (**`AP75 −3,69`**) | `25,58 / 19,51 / 25,79 / 35,77` | *(dù `ARs @500 +6,66`)* | **ÂM / LOẠI** |
| `E205 B2 DGQP-only` `(0,1)` | Chỉ thêm `DGQP` trên `FPN` gốc | `27,55 / 20,72 / 29,13 / 39,30` | `28,12 / 21,45 / 29,54 / 38,60` | `[-0,129, +0,076]` (`p=0,756`) | **KHÔNG RÕ → TẮT** |
| **`E206 B1 CARAFE-only` `(1,0)` ★** | Chỉ đổi neck **`FPN_CARAFE_AMP`** | **`28,27 / 21,55 / 30,03 / 43,93`** | **`28,78 / 22,18 / 30,41 / 42,00`** | **`[+0,360, +0,864]` (`p=0,000`)** · **`10/10` lớp tăng** | **ĐẠT (Chốt neck)** |
| `E197 CARAFE+DGQP` `(1,1)` | Gộp cả `CARAFE` + `DGQP` | `28,27 / 21,55 / 30,02 / 45,64` | `28,83 / 22,16 / 30,41 / 43,86` | vs `B1`: `[-0,080, +0,126]` (`p=0,360`) | Giữ `B1` gọn hơn |

#### C. Giai đoạn 3 — Lịch dài `9.708v` & `CARAFE+P2` (`E211, E212, E215`, `VAL 548`, seed `2026`)
*Lý do tăng lịch `4.854 → 9.708v`:* với `13.692` ảnh và batch `8`, `4.854v` chỉ bằng `2,84` epoch — đường cong loss đang rơi mạnh thì bị hạ LR quá sớm tại `3.236`. `E211` và `E212` chạy **fresh từ `K09`** (`load_from`, reset optimizer/scheduler), `9.708v` (`~5,67` epoch), hạ LR tại `[6472, 8899]`, loss cửa sổ cuối giảm từ `0,8724 → 0,8320` (`FPN`) và `0,8691 → 0,8290` (`CARAFE`).

| Mô hình | `hard 5p @100` | `soft 5p @100` (`mAP/AP50/AP75/APs/APm/APl`) | `soft 5p @500` (`mAP/APs/ARs`) | 4 size bins soft `<8 / 8–16 / 16–32 / 32+` | `10p HHS @100` (`mAP/APs/APl`) |
|---|---|---|---|---|---|
| `HR-DENS 4.854v` | `27,57 / 20,84` | `28,14 / 45,92 / 29,62 / 21,54 / 37,18 / 38,63` | `31,74 / 25,13 / 44,11` | `6,69 / 17,00 / 26,13 / 37,69` | `28,68 / 21,34 / 48,46` |
| `E206 B1 4.854v` | `28,27 / 21,55` | `28,78 / 46,99 / 30,41 / 22,18 / 37,89 / 42,00` | `32,35 / 25,84 / 44,69` | `7,24 / 17,34 / 26,89 / 38,47` | `29,17 / 22,14 / 48,90` |
| `E211 9.708v` (`FPN`) | `29,68 / 22,62` | `30,15 / 48,59 / 31,92 / 23,12 / 39,54 / 41,95` | `33,84 / 26,87 / 45,64` | `7,04 / 17,89 / 28,11 / 40,27` | `30,56 / 23,19 / 48,68` |
| **`E212 9.708v` (`CARAFE`) ★** | **`30,12 / 23,02`** | **`30,69 / 49,64 / 32,28 / 23,69 / 39,82 / 43,97`** | **`34,33 / 27,45 / 46,25`** | **`7,95 / 18,36 / 28,70 / 40,64`** | **`30,92 / 23,63 / 49,75`** |
| `E215 4.854v` (`CARAFE+P2`) | `27,77 / 21,38` | `28,17 / 45,76 / 29,47 / 21,84 / 36,73 / 40,81` | `31,92 / 25,86 / 45,48` | `7,56 / 16,03 / 26,70 / 37,46` | — |

- **Đủ 6/6 chế độ VAL `E212` vs `E211` (`@100`):** `E212` thắng ở **cả 6/6** trên cả `mAP` & `APs` (và cả `@500`): `standard/full` `24,22/14,22` vs `24,08/14,13` (`+0,14/+0,09`) · `standard/sliced` `29,40/21,77` vs `29,24/21,33` (`+0,16/+0,44`) · `large/full` `28,81/20,52` vs `28,31/19,98` (`+0,50/+0,54`) · `large/sliced` `30,12/23,02` vs `29,68/22,62` (`+0,44/+0,40`) · `large_soft/full` (1p) **`29,44/21,33`** vs `28,96/20,66` (`+0,48/+0,67`) · `large_soft/sliced` (5p) **`30,69/23,69`** vs `30,15/23,12` (`+0,54/+0,57`).
- **Paired Bootstrap GĐ3 (`B=1.000`, cụm `K=76` chuỗi video, `soft 5p @100`):**
  - `E212 vs E211`: **`mAP +0,54 [+0,213, +0,724]`, `APs +0,57 [+0,307, +0,899]`, `p≤0 = 0,0000`** *(hard: `mAP +0,44 [+0,122, +0,669]`, `APs +0,40 [+0,091, +0,745]`)*. Lưu ý: **`AP75` (`+0,36 [-0,269, +0,759]`) và `APl` (`+2,02 [-1,817, +8,907]`) cắt qua 0** — không tuyên bố có ý nghĩa thống kê!
  - `E212 vs E206 B1`: `mAP +1,91 [+1,625, +2,231]`, `APs +1,51 [+1,225, +1,946]`, `p≤0 = 0,0000` (`10/10` lớp tăng).
  - `E211 vs HR-DENS`: `mAP +2,01 [+1,690, +2,480]`, `APs +1,58 [+1,226, +2,161]`, `p≤0 = 0,0000` (`10/10` lớp tăng).
  - `E212 vs HR-DENS`: `mAP +2,55 [+2,194, +2,905]`, `APs +2,15 [+1,705, +2,851]`, `AP75 +2,66`, `APl +5,34`, `p≤0 = 0,0000`.
  - `E215 vs E206 B1`: **`mAP −0,61 [-0,932, -0,334]`, `p≥0 = 0,0000`**, `AP75 −0,94 [-1,491, -0,412]`, `APs −0,34 [-0,662, +0,024]` (`p≥0 = 0,034`).
- **AP trên 10 lớp (`soft 5p @100`, `E212` vs `E211` — tăng `9/10` lớp):** `pedestrian` `30,55` (`+0,58`), `people` `19,05` (`+0,94`), `bicycle` `13,71` (`+0,79`), `car` `60,80` (`+0,36`), `van` `39,53` (`+0,44`), `truck` `29,91` (`−0,38`), `tricycle` `21,75` (`+0,57`), `awning-tricycle` `13,41` (`+0,32`), `bus` `49,63` (`+1,26`), `motor` `28,53` (`+0,53`).
- **Độ phức tạp & Pareto (`model_cost_table.json`):**
  - `FPN`: `32,279M` params · `428,74` GFLOPs (`1344×800`) · `977,19` GFLOPs (`2016×1216`) · `10.797 MB` VRAM.
  - **`FPN_CARAFE_AMP`:** `37,885M` params (`+5.605.520`, trong đó `4,72M` là `lateral_convs.3` `2048→256`, `0,59M` là `lateral_convs.4`, còn **4 mô-đun CARAFE cộng lại chỉ `296.592` tham số = `+0,92%` toàn mạng!**) · **`985,66` GFLOPs (`+0,87%`, bước CARAFE chỉ `0,65` GFLOPs!)** · `11.005 MB` VRAM (`+1,9%`).
  - `CARAFE + P2`: `38,615M` params · **`2.695,11` GFLOPs (`2,73×`)** · **`50.847 MB` VRAM** (`A100-80GB`).
  - **Thống trị Pareto:** `E212 5p soft` (`4,928 TFLOPs/ảnh`: `30,69 / 23,69`) **vượt `E211 10p HHS` (`7,030 TFLOPs/ảnh`: `30,56 / 23,19`) `+0,13 mAP / +0,50 APs` trong khi tiết kiệm `29,9%` FLOPs!**

#### D. Tóm gọn phân rã đóng góp `C0 → E212` (để trả lời thầy "tăng từ đâu?")
- **Data-centric *(V1 khóa cố định)*:** `C0` (`21,38/12,52`) → `K30 DENS_SF` (`26,38/18,78`)
- **Training-centric *(V3)*:** `+HR 2000×1200` (`+1,19/+2,06`) + `+lịch 9.708v` (`+1,91/+1,51` trên `CARAFE`)
- **Model-centric thuần *(V3)*:** `+FPN_CARAFE_AMP` (`+0,54/+0,57` ở `9.708v`, `+0,87%` FLOPs) *(+ 5 đối chứng kiến trúc/gán nhãn âm)*
- **Inference-centric *(V3)*:** `+Inner/Outer Gaussian Soft-NMS` (`+0,57/+0,67`)
- *(Ghi chú: cùng **1 lượt `1333×800`**, `E212` đạt `24,22 / 14,22`, tức `+2,84 / +1,70` so với `C0`.)*

---

## Phần 4 · "Sổ tay Thất bại" — 13 ý tưởng đã loại & bài học rút ra

*(Cực kỳ quan trọng cho mục **STT 3 & 5** của phiếu điểm và phần trình bày của TV2!)*

1. **`③ v1 / A3 / D1400` (V1):** chọn vùng theo lỗi teacher & tăng liều 1.400 mosaic chạm trần `APs ≈ 13` (Copy-Paste không tạo ngoại hình mới).
2. **`K20 NWD` (V1):** thay IoU bằng NWD trong `ATSS` cho `21,9 / 13,0` (giảm `APs`, không cải thiện).
3. **`E015` *size-gated merge* (V1):** cắt cứng `32 px` giảm `19,50 → 18,66` trên `test-dev` vì trên `test-dev` cắt lát giúp cả `APm`.
4. **`E016` lưới `3×3` (V1):** tụt còn `19,63 / 12,30` do phóng `~2,6×` vượt khỏi thang đo lúc train.
5. **`E019` `GreedyNMM` / `WBF` (V1):** `GreedyNMM` phình hộp tụt `−3,10 mAP / −4,95 AP75`; `WBF` chỉ `+0,09` (trong nhiễu).
6. **`B1-v1` (TV2 V1):** loại sạch `750/750` ảnh vì trần `top-100` của teacher vs TB `135,9` vật/ảnh → chuyển sang `B1-v2` sửa cục bộ `6.874` hộp.
7. **`B2-v1` (TV2 V1):** lọc Top-25% chất lượng (`16,8 mAP` vs `19,0` cố định) do thiên lệch ẩn: loại đúng nhóm ảnh giàu vật nhỏ (`78,7%`).
8. **`E021 DENS_NAIVE` (V1):** bão hòa (`26,23` vs `26,29`) vì `TILES_DENS` đã giàu vật dương.
9. **`V2 AnyDoor + LoRA` (V2):** pilot chỉ `4/45` mẫu đạt đủ 6 tiêu chí → tạm dừng.
10. **`DCN-DENS` (V3):** chỉ `+0,11/+0,28` ở `1333×800`, tụt còn `24,92` ở `2000×1200`.
11. **`E205 B2 DGQP-only` (V3):** `28,12` vs `28,14` (`CI [-0,129, +0,076]`) — chưa có bằng chứng cải thiện có ý nghĩa thống kê → tắt.
12. **`E196 SNIP-MS` & `E207 MS-only` (V3):** đa tỷ lệ loãng bước ở `2000×1200` (`−0,93`), còn `SNIP(240)` **xóa sổ `55,12%` (`479/869`) positive `≥96 px`** trên lát `TILES_DENS` (kiểm toán `tv2_ignore_audit.json`, `orig_crowd` chỉ mất `0,20%`, `cut_crowd` mất `0,02%`).
13. **`E198 RFLA-HR` (V3) & `P2 / E215 CARAFE+P2` (V3):**
    - `RFLA`: tụt `−2,35 mAP / −3,69 AP75` vì kéo `73,69%` positive `<8 px` ra ngoài GT *(69,95% trên mẫu 5.178 GT của `tv2_ignore_audit.json`)*, xung đột với DFL (`l, t, r, b ≥ 0`), và đẩy `32+` từ `P3` sang `P4/P5`.
    - `P2/P2RB` & `E215 CARAFE+P2`: ở `2000×1200`, `E215` tăng `<8 px` (`7,24 → 7,56`) và `standard/full` (`+0,64/+0,99`), nhưng không có `RB` nên kéo `60,0%` positive về tầng `P2` mới khởi tạo → **`8–16 px` sập `−1,31`**, `mAP −0,61`, tốn `2,73×` FLOPs và `50,8 GB` VRAM. *(Lưu ý: `E215` chỉ `4.854v`, tắt `RB`, chạy `1×A100-80GB` vs `E206 2×T4`.)*

---

## Phần 5 · Tình trạng hiện tại & Bản đồ tệp quan trọng (17/12/2026)

### 5.1. Đang chạy & Việc còn lại
- **`E217` (`HR-DENS 9.708v s2027`):** `ap-tC7mG9iSeYoGungPtRbGYc` (Modal `A100-40GB`, `--detach`, đang `RUNNING`).
- **`E218` (`FPN_CARAFE_AMP 9.708v s2027`):** `ap-oVB76zgVXoYuxSq6GvDIOR` (Modal `A100-40GB`, `--detach`, đang `RUNNING`).
- *Sau khi xong (~`13:05` ngày `17/12`):* tải về → hậu kiểm hash + `548/548` ảnh → tính **trung bình 2 seed ± độ lệch seed** + bootstrap `K=76` riêng cho `s2027` *(không gộp `548×2`!)* → mở **`test-dev` đúng 1 đợt cuối** (`1.610` ảnh) → **KHÓA TOÀN BỘ SỐ LIỆU**.

### 5.2. Các điểm kỹ thuật phải minh bạch khi báo cáo
- **Lỗi `ERROR` Kaggle ở `E211/E212`:** chỉ xảy ra tại Cell 8 tùy chọn (`infer_m4854`, `KeyError: 'person'`) vì `MilestoneCheckpointHook` thiếu `dataset_meta` (đã vá trước `E217–E218`). Toàn bộ train `9.708v`, `iter_9708.pth`, 3 milestone và **6/6 VAL chính** hoàn tất 100% trước đó.
- **Khác phần cứng chéo seed:** `s2026` (`E211–E212`) chạy Kaggle `2×T4` (`batch=4×2`), `s2027` (`E217–E218`) chạy Modal `1×A100-40GB` (`batch=8`, tương đương kỳ vọng gradient vì `norm_eval=True` và `GroupNorm(32)`). Trong cùng seed `2027`, cả 2 mô hình đều chạy trên `A100-40GB`.
- **`FPN_CARAFE_AMP` attribution:** ghi nhận gain cho toàn bộ cổ mạng (vì cũng đổi lateral `P6/P7`).
- **`test-dev`:** đã từng được xem ở V1 (nên ghi rõ *"1 đợt xác nhận cuối cho V3"*, không gọi *"chưa từng quan sát tuyệt đối"*).

### 5.3. Lộ trình đọc & tệp quan trọng cho TV2
1. [TONG_QUAN_DU_AN_CHO_TV2.md](TONG_QUAN_DU_AN_CHO_TV2.md) — **file này** (nắm toàn cảnh).
2. [PHAN_CONG_TV1_TV2_V3.md](PHAN_CONG_TV1_TV2_V3.md) — **bảng phân công 55/45, phiếu 100 điểm & checklist việc làm của Triết (Mục 4B)**.
3. [SO_TAY_BAO_VE_V3.md](SO_TAY_BAO_VE_V3.md) — **giải thích kiến trúc/toán từ gốc & 16 câu hỏi phản biện (Q9–Q16 của TV2)**.
4. **Demo trực quan đã nâng cấp V3:** chạy `powershell -ExecutionPolicy Bypass -File demo\run_streamlit_demo.ps1` (Tab 1 so sánh `C0/DENS_SF/E211/E212/E215`, Tab 3 có sẵn biểu đồ Pareto, 10 lớp, 4 bin, Forest plot Bootstrap và bảng kiểm toán `SNIP/RFLA` của TV2).
5. **Dữ liệu & script TV2 trực tiếp làm việc:** `kaggle/v3/tv2_ignore_audit.py`, `kaggle/v3/stage3_analysis.py`, `docs/v3/stage3_analysis.json`, `docs/v3/tv2_ignore_audit.json`, `docs/v3/p2_hr_cpu_gate.json`, `docs/v3/model_cost_table.json`.
