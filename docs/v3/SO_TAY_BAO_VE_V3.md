# Sổ Tay Học & Luyện Bảo Vệ Đồ Án CS331 — SAGE-UAV V3

> **Mục đích:** Giúp **cả TV1 (Nguyễn Võ An Vi) và TV2 (Nguyễn Minh Triết)** hiểu sâu từ gốc rễ (không học vẹt, không sợ thầy hỏi vặn) mọi kiến trúc, công thức, dataset, độ đo, lý do thành công **và** lý do thất bại của từng thử nghiệm trong SAGE-UAV V3.
> **Mọi con số đều trích trực tiếp từ tệp JSON/log đo thật** (không tự bịa, không làm đẹp). Chú ý: số `seed 2027` (`E217–E218`) và `test-dev` sẽ được điền bổ sung sau khi khóa GĐ4.

---

## Phần 1 · Bức tranh toàn cảnh: Bài toán là gì & tại sao lại đi đường V3? *(STT 1, 2.1, 2.2 — 25đ)*

### 1.1. Bài toán phát hiện vật thể trên ảnh drone (UAV)
- **Đầu vào:** Một ảnh màu RGB chụp từ flycam/drone trên cao $I \in \mathbb{R}^{H \times W \times 3}$ (trong VisDrone kích thước phổ biến khoảng `960×540` đến `2000×1500` px).
- **Đầu ra:** Một danh sách các phát hiện $\{(b_i, c_i, s_i)\}$, trong đó:
  - $b_i = (x_1, y_1, x_2, y_2)$ là khung hình chữ nhật bao quanh vật (*bounding box*).
  - $c_i \in \{1, \dots, 10\}$ là một trong **10 lớp** của VisDrone (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`).
  - $s_i \in [0, 1]$ là độ tin cậy (*confidence score*).
- **Mục tiêu tối ưu của đồ án:** Tăng mạnh độ chính xác tổng thể **$mAP$** và đặc biệt là độ chính xác vật nhỏ **$AP_s$** (diện tích $< 32^2 = 1.024\text{ px}^2$) dưới hai ràng buộc thực tế:
  1. **Trần số hộp đánh giá `@100`:** chỉ chấm tối đa 100 khung có điểm cao nhất trên mỗi ảnh (khác với `@500` vốn dễ "nhồi" nhiều khung hơn trong cảnh đông).
  2. **Ràng buộc tính toán:** kiểm soát số phép tính (**FLOPs**), bộ nhớ GPU (**VRAM**) và độ trễ suy luận (**ms/ảnh**).

### 1.2. Tại sao ảnh UAV khó gấp nhiều lần ảnh thường (như COCO)?
1. **Vật siêu nhỏ:** Trong tập `VAL` VisDrone (`548` ảnh, `38.759` vật thật không phải `crowd`), có tới **`24.233` vật (`62,5%`)** có cạnh tương đương $\sqrt{w \cdot h}$ chỉ từ **`8` đến `< 32 px`**, và **`2.342` vật (`6,0%`)** thậm chí **`< 8 px`**! Một người đi bộ `8×8 px` đi qua 3–4 tầng giảm kích thước (`stride 8, 16, 32`) gần như tan biến thành 1 điểm ảnh duy nhất.
2. **Mật độ siêu dày & che khuất:** Một ảnh ngã tư có thể có `100–300+` xe máy/người đứng sát nhau, chồng lấp nhau. Nếu dùng `Hard NMS` truyền thống (xóa thẳng hộp chồng lấp), mô hình rất dễ xóa nhầm người đứng ngay cạnh.
3. **Chênh lệch tỷ lệ lớn & mất cân bằng lớp:** Trong `VAL`, `car` chiếm **`36,3%`** (`14.064`), `pedestrian` **`22,8%`** (`8.844`), còn `bus` chỉ **`0,6%`** (`251`) và `awning-tricycle` chỉ **`1,4%`** (`532`). Ngoài ra còn **`14.100` vùng `iscrowd` / `ignored region`** (quá nhỏ/mờ/ngoài 10 lớp).

### 1.3. Câu chuyện chuyển hướng V1 → V2 → V3 *(trả lời gọn khi thầy hỏi lịch sử đề tài)*
```mermaid
flowchart LR
    V1["V1: Data-centric\n(A1-1 mosaic + TILES_DENS + SAHI)\n21.38/12.52 -> 26.29/18.90"] --> V2["V2: Sinh ảnh Diffusion\n(AnyDoor + LoRA)\nPilot: 4/45 đạt 6 tiêu chí"]
    V2 -->|"Tạm dừng vì rào cản\nchất lượng vật nhỏ"| V3["V3: Model- & Training-centric\n(Khóa dữ liệu V1, nâng cấp GFL)\n26.38/18.78 -> 30.69/23.69 (s2026)"]
```
- **Lưu ý trung thực:** Nhóm **không** nói *"đã chứng minh AnyDoor làm giảm AP"* (vì chưa train detector trên ảnh AnyDoor). Nhóm nói đúng: *AnyDoor tạm dừng vì rào cản khả thi và chất lượng vật nhỏ ở phiếu kiểm tra sơ bộ (`4/45`, 1 người chấm)* → chuyển nguồn lực GPU sang cải tiến trực tiếp bộ phát hiện **GFL–ResNet50–FPN** (V3).

---

## Phần 2 · Cội nguồn kiến trúc gốc `GFL–ResNet50–FPN` *(STT 3 — phần nền của 30đ)*

### 2.1. Ba bộ phận của một bộ phát hiện 1 giai đoạn (*one-stage detector*)
1. **Backbone (`ResNet-50` — He et al., CVPR 2016):** Đọc ảnh gốc rồi nén dần kích thước để rút trích đặc trưng:
   - `C2` (`stride 4`): rất nét nhưng ít ngữ nghĩa (chỉ biết cạnh, góc, màu).
   - `C3` (`stride 8`), `C4` (`stride 16`), `C5` (`stride 32`): càng lên cao càng hiểu "đây là xe hay người", nhưng ảnh càng nhỏ (mờ chi tiết vật nhỏ).
   - *Nhớ chi tiết kỹ thuật:* trong MMDetection GFL, `backbone.norm_eval = True` ⇒ **BatchNorm bị đóng băng** bằng thống kê ImageNet. Đây là lý do vì sao `1×A100 (batch=8)` và `2×T4 (batch=4×2)` có kỳ vọng gradient tương đương!
2. **Neck (`FPN` — Lin et al., CVPR 2017):** Giống như việc "lấy kiến thức của người nhìn xa (`C5`) đổ ngược xuống ghép với mắt tinh của người nhìn gần (`C3`)":
   - Đường từ trên xuống (*top-down*): phóng to `P5` (`×2`) cộng với `C4` → `P4`; phóng to `P4` (`×2`) cộng với `C3` → `P3`.
   - Thêm 2 tầng rất thô `P6` (`stride 64`) và `P7` (`stride 128`) bằng conv `stride=2`.
   - **Điểm yếu chí mạng của `FPN` gốc trên ảnh UAV:** Bước phóng to `×2` dùng **nội suy lân cận gần nhất (*nearest-neighbor*)** — chỉ sao chép 1 ô thành 4 ô giống hệt nhau! Nó **mù nội dung** (không biết đâu là viền xe máy, đâu là mặt đường) và vùng nhìn chỉ là `1×1`, khiến vật nhỏ ở `P3` bị nhòe và sai lệch biên.
3. **Head (`GFLHead` — Li et al., NeurIPS 2020, *Generalized Focal Loss*):**
   - Trước GFL (như FCOS), mô hình dự đoán **2 số tách rời** lúc train (điểm lớp + điểm chất lượng hộp `centerness/IoU`) rồi nhân lại lúc test → sinh **lệch pha train–test** (một hộp rất chắc là "xe" nhưng vẽ lệch 1 nửa vẫn có thể lọt lên top!).
   - **GFL giải quyết bằng 2 ý tưởng đẹp:**
     - **QFL (*Quality Focal Loss*):** Gộp điểm phân loại và chất lượng hộp thành **1 vector mềm duy nhất**: mục tiêu của lớp đúng không phải là `1`, mà là **chính độ chồng lấp IoU thật** (ví dụ `0,72`)!
       $$\text{QFL}(\sigma) = -|y - \sigma|^{\beta}\bigl((1 - y)\log(1 - \sigma) + y\log(\sigma)\bigr)$$
     - **DFL (*Distribution Focal Loss*):** Thay vì ép mạng đoán 1 con số cứng cho 4 khoảng cách $(l, t, r, b)$ từ tâm điểm neo đến 4 cạnh hộp, GFL đoán **phân phối xác suất rời rạc** trên `reg_max + 1 = 17` mức (`0..16`, đơn vị `stride`), rồi lấy kỳ vọng:
       $$\hat{y} = \sum_{i=0}^{n} P(y_i)\, y_i$$
       - **CỰC KỲ QUAN TRỌNG (để giải thích vì sao `RFLA` hỏng!):** Vì $y_i \ge 0$, GFL **bắt buộc tâm điểm neo (prior) phải nằm BÊN TRONG hộp thật (GT)**! Nếu tâm điểm neo nằm ngoài GT thì có ít nhất 1 cạnh $l, t, r, b < 0$, bị cắt cụt (*clamp*) về `0`, làm mạng không bao giờ học được tọa độ đúng!
4. **Bộ gán nhãn (`ATSS` — Zhang et al., CVPR 2020):** Lúc train, chọn `topk = 9` điểm neo gần tâm GT nhất ở mỗi tầng, lấy ngưỡng IoU = `mean + std`, **chỉ giữ các điểm nằm BÊN TRONG hộp GT** (`0,0%` ngoài GT!).

---

## Phần 3 · Ba cải tiến THÀNH CÔNG trong V3 (tách sạch 3 lớp!) *(STT 3 — phần trọng tâm của 30đ)*

```mermaid
flowchart TD
    IN["Ảnh UAV đầu vào"] --> TR["TRAINING-CENTRIC\nTăng cỡ 1333x800 -> 2000x1200\nKéo dài lịch 4.854v -> 9.708v\n(fresh từ K09, LR hạ tại 6472 & 8899)"]
    TR --> BB["Backbone: ResNet-50\n(norm_eval=True, đóng băng BN)"]
    BB --> NK["MODEL-CENTRIC THUẦN\nNeck: FPN_CARAFE_AMP (P3-P7)\nTái tạo nội dung 3x3 -> kernel 5x5\n(+0.87% FLOPs, +1.9% VRAM)"]
    NK --> HD["Head: GFLHead gốc\n(QFL + DFL, ATSS, GroupNorm-32,\ntắt DGQP, không EMA)"]
    HD --> INF["INFERENCE-CENTRIC\nSAHI cắt lát 2x2 chồng 20% (5 lượt)\n+ Inner & Outer Gaussian Soft-NMS (sigma=0.5)"]
    INF --> OUT["E212 (s2026): 30.69 mAP / 23.69 APs\n(so V1 DENS_SF: +4.40 / +4.79)"]
```

### 3.1. Cải tiến 1 *(Model-centric thuần — TV1)*: `FPN_CARAFE_AMP` *(Wang et al., ICCV 2019)*
- **Ý tưởng cốt lõi:** Thay *nearest-neighbor* "mù nội dung" trong FPN bằng **CARAFE (*Content-Aware ReAssembly of FEatures*)**, gồm 2 mô-đun nhỏ:
  1. **Kernel Prediction Module (Dự đoán bộ lọc):**
     - Nén số kênh $C = 256 \to C_m = 64$ bằng conv $1\times 1$ (để cực nhẹ!).
     - Dùng conv $k_{\text{enc}} \times k_{\text{enc}} = 3\times 3$ đọc ngữ cảnh xung quanh để sinh ra bộ lọc phóng to kích thước $k_{\text{up}} \times k_{\text{up}} = 5\times 5$ **riêng cho từng vị trí pixel đích** (với hệ số phóng $\sigma = 2$, số kênh đầu ra là $\sigma^2 k_{\text{up}}^2 = 4 \times 25 = 100$).
     - Chuẩn hóa **Softmax** trên 25 trọng số của mỗi kernel (tổng bằng `1` để không làm đổi độ sáng/năng lượng đặc trưng).
  2. **Content-Aware Reassembly Module (Tái tạo đặc trưng):** Lấy tổng có trọng số của vùng $5\times 5$ trên bản đồ đặc trưng gốc quanh điểm đó theo đúng kernel vừa sinh → **vùng nhìn rộng gấp 5 lần** (`5×5` vs `1×1`) và **tự tập trung vào đúng hình dạng vật nhỏ**, giữ sắc nét biên!
- **Xử lý kỹ thuật quan trọng của nhóm (`FPN_CARAFE_AMP`):** Kernel CUDA `carafe_forward_cuda` của `mmcv 2.1.0` chưa hỗ trợ `FP16` khi bật `--amp` (gây crash). Nhóm bọc riêng bước `feature_reassemble` trong `autocast(enabled=False)` (`fp32`) rồi ép kiểu lại, đảm bảo train AMP ổn định trên cả T4 và A100.
- **Chi phí thật cực rẻ:** `+17,4%` params (`32,28M → 37,88M`, tăng `+5.605.520` tham số — trong đó `4,72M` là `lateral_convs.3` `3×3` `2048→256`, `0,59M` là `lateral_convs.4` `3×3` `256→256`, còn **cả 4 mô-đun CARAFE `upsample_modules.0..3` cộng lại chỉ đúng `296.592` tham số = `+0,92%` toàn mạng!**), **chỉ `+0,87%` FLOPs** (`977,19 → 985,66` GFLOPs @ `2016×1216`, riêng bước tái tạo CARAFE chỉ tốn **`0,65` GFLOPs**!) và **`+1,9%` VRAM** (`10.793 → 11.001 MB`).
- **Ghi nhận trung thực (rất quan trọng!):** Lớp `FPN_CARAFE` của MMDetection không chỉ thay upsample mà còn thay luôn cách nối tầng `P6/P7` (thêm `lateral_convs.{3,4}` và đổi `fpn_convs.{3,4}` từ `stride=2` sang `stride=1`). Khi nạp từ `K09`, `85,22%` `state_dict` khớp tên+shape (`82,11%` sạch ngữ nghĩa sau khi trừ `3,11%` tensor đổi stride). Do đó nhóm ghi nhận gain cho **toàn bộ cổ mạng `FPN_CARAFE_AMP`**, không khẳng định 100% chỉ do riêng toán tử CARAFE.
- **Bằng chứng nhân quả:** Ở `4.854v` (`E206` vs `HR-DENS`): **`+0,70 / +0,71`** (hard), **`+0,64 / +0,64`** (soft), `10/10` lớp tăng. Ở `9.708v` (`E212` vs `E211`): **`+0,44 / +0,40`** (hard), **`+0,54 / +0,57`** (soft, cluster `K=76` CI `[+0,213, +0,724]`, `p≤0 = 0,0000`), thắng **6/6** chế độ VAL ở cả `@100` và `@500`!

### 3.2. Cải tiến 2 *(Training-centric — TV2 phân tích hội tụ)*: Độ phân giải cao `2000×1200` + Lịch dài `9.708v`
- **Bước A — `HR 2000×1200` (`HR-DENS`):** Phóng kích thước ảnh train từ `1333×800` lên `2000×1200` (`1,5×` mỗi chiều ≈ `2,25×` diện tích ảnh, `977,19` vs `428,74` GFLOPs). Vật `8 px` trở thành `12 px` trước khi vào ResNet → giảm mất chi tiết, tăng ngay **`26,38/18,78 → 27,57/20,84`** (`+1,19 / +2,06`). *Đánh đổi:* `APl` (vật lớn `≥96 px`) tụt vì vật lớn bị phóng quá khổ (`47,63 → 40,16` ở `5p hard`).
- **Bước B — Kéo dài lịch `4.854 → 9.708` vòng (`E211`, `E212`):**
  - Tập train có `13.692` ảnh (`6.471` ảnh thật + `750` `A1_1` + `6.471` `TILES_DENS`). Với global batch `8`, `4.854` vòng chỉ bằng **`2,84` epoch**! Xem đường cong loss cho thấy ở `iter 3.236` loss vẫn đang rơi mạnh thì đã bị ép hạ LR (`×0,1`) quá sớm.
  - Nhóm tăng gấp đôi lên **`9.708` vòng (`~5,67` epoch)**, **khởi tạo lại hoàn toàn optimizer & scheduler** từ `K09` (*KHÔNG* resume từ `iter_4854.pth` đã tụt LR), hạ LR tại `[6472, 8899]`, warmup `500`.
  - Loss cửa sổ cuối giảm sâu: `FPN` từ `0,8724 → 0,8320`, `CARAFE` từ `0,8691 → 0,8290` (trước mốc `3.000`, loss khớp sát `0,9106` vs `0,9104` và `0,9079` vs `0,9079`, chứng minh tái lập tuyệt đối!).
  - Kết quả nhảy vọt **`+2,01 / +1,58`** trên `FPN` (`28,14/21,54 → 30,15/23,12`) và **`+1,91 / +1,51`** trên `CARAFE` (`28,78/22,18 → 30,69/23,69`), **`10/10` lớp tăng** ở cả hai!
  - *Nhớ nói rõ:* **đây là fine-tune từ `K09` (`A1_1 iter_9708.pth`), KHÔNG phải train 12 epoch từ đầu.**

### 3.3. Cải tiến 3 *(Inference-centric — TV1)*: `SAHI 2×2` + `Inner & Outer Gaussian Soft-NMS`
- **Cắt lát `SAHI 2×2` chồng `20%` (5 lượt/ảnh — Akyon et al., ICIP 2022, kế thừa V1):** Chạy 1 lượt toàn ảnh (bắt vật lớn) + 4 lát góc chồng `20%` (phóng to vật nhỏ) → lọc bỏ hộp chạm mép cắt trong `2 px` → gộp lại.
- **Gaussian Soft-NMS (Bodla et al., ICCV 2017):** Thay vì đặt điểm $s_i = 0$ khi $\text{IoU}(M, b_i) \ge N_t$ (`Hard NMS`), ta hạ mềm điểm theo hàm Gauss ($\sigma = 0,5$):
  $$s_i \leftarrow s_i \cdot \exp\!\left(-\frac{\text{IoU}(M, b_i)^2}{\sigma}\right)$$
  - Đặt ở **cả 2 tầng**: `inner` (bên trong mỗi lát) và `outer` (khi gộp 5 lát).
  - Trên `E212`, Soft-NMS tăng **`30,12/23,02 → 30,69/23,69`** (`+0,57 / +0,67`), riêng nhóm siêu nhỏ `<8 px` nhảy vọt **`6,62 → 7,95`** (`+1,33` AP)!
- **Lưu ý 10 lượt (`10p HHS`):** Gộp `5p std` + `5p large` đưa `E212` lên `30,92 / 23,63` (`+0,23 mAP` nhưng tốn thêm **`+43,9%` FLOPs** và giảm `0,06 APs` so với `5p soft`). Đặc biệt, **`E212 5p soft` (`4,928 TFLOPs/ảnh`: `30,69 / 23,69`) thắng luôn `E211 10p HHS` (`7,030 TFLOPs/ảnh`: `30,56 / 23,19`) với ít hơn `29,9%` FLOPs!**

---

## Phần 4 · Năm nhánh THẤT BẠI / ÂM & Tại sao chúng giúp đồ án đạt điểm xuất sắc *(STT 3 & 5)*

| Nhánh âm | Paper gốc | Kết quả (`VAL 548 @100`) | Nguyên nhân gốc rễ (đã kiểm chứng bằng code!) |
|---|---|---|---|
| **1. `E196 SNIP-MS` & `E207 A1 MS-only`** *(TV2)* | SNIP (CVPR 2018) | `MS-only`: `26,64 / 20,10` (`−0,93`)<br>`SNIP-MS`: `26,27 / 19,91` (`−1,30`) | (a) Train đa tỷ lệ `(1333/1666/2000)` làm loãng số bước ở cỡ lớn `2000×1200` (`−0,93`).<br>(b) Trên lát `TILES_DENS` (~60% ảnh gốc), khi phóng lên `2000×1200` vật bị phóng `~2×`, khiến `SNIP(240)` **xóa sổ `55,12%` (`479/869`) mẫu dương của vật lớn `≥96 px`** (`−0,37` thêm)! |
| **2. `E198 RFLA-HR`** *(TV2)* | RFLA (ECCV 2022) | `hard`: `25,22 / 19,14` (**`AP75 −3,69`**)<br>`soft`: `25,58 / 19,51` | `RFLA` giảm bỏ đói `<8 px` từ `46,56% → 0%`, **nhưng đẩy `73,69%` mẫu dương `<8 px` ra NGOÀI hộp GT** (`19,23%` cạnh DFL âm bị cắt cụt về 0!), đồng thời đẩy vật `32+` từ `P3` (`77,3%`) sang `P4/P5` (`82,3%`). Kết quả: tăng recall (`ARs @500 +6,66`) nhưng vẽ hộp lệch nặng (`AP75` sập `−3,69`)! |
| **3. `E205 B2 DGQP-only`** *(TV1)* | GFLv2 (CVPR 2021) | `soft`: `28,12 / 21,45` vs `28,14 / 21,54` | Tách riêng `DGQP` trên `FPN` gốc cho CI cluster `mAP [-0,129, +0,076]`, `APs [-0,278, +0,057]` — **chưa có bằng chứng cải thiện có ý nghĩa thống kê** (có thể do QFL ở `2000×1200` đã đủ giàu tín hiệu chất lượng). Tắt đi cho gọn mô hình. |
| **4. `DCN-DENS` (`E193`)** *(TV1)* | DCNv2 (CVPR 2019) | `std/sl`: `26,49 / 19,06` (`+0,11/+0,28`)<br>`large/sl`: `24,92 / 18,81` | Chỉ cải thiện rất nhỏ ở `1333×800` trong fine-tune ngắn `4.854v`, thua xa `HR-DENS` và tụt mạnh khi phóng `2000×1200`. |
| **5. `E215 CARAFE+P2`** *(TV2)* | TPH-YOLOv5 (2021), QueryDet (2022) | `soft`: **`28,17 / 21,84`** (`−0,61 mAP`, `AP75 −0,94` vs `E206`) | Tốn **`2,73×` FLOPs** (`2.695` GFLOPs) và **`50,8 GB` VRAM**. Không có cân bằng loss `RB`, `ATSS_P2` kéo **`60,0%` tổng mẫu dương** về tầng `P2` mới khởi tạo (từ `C2` ngữ nghĩa nông) → bin `<8 px` **tăng** `7,24 → 7,56` (`R50 +6,18%`), nhưng **`8–16 px` sập `17,34 → 16,03` (`−1,31`)** và `8/10` lớp giảm! `E212` (không `P2`) vẫn thắng `E215` ngay trên `<8 px` (`7,95` vs `7,56`). |

---

## Phần 5 · Dataset & Độ đo (20 điểm ăn chắc — TV2 chủ công!) *(STT 4.1 & 4.2)*

### 5.1. VisDrone2019-DET
- **Chia tập (chống rò rỉ dữ liệu):**
  - `TRAIN` (`6.471` ảnh) = `TRAIN-FIT` (`5.474`) + `TRAIN-MONITOR` (`997`).
  - `VAL` (`548` ảnh, thuộc **`76` chuỗi video drone**, từ `1` đến `35` khung hình/chuỗi): **`38.759` GT dương** + **`14.100` vùng `iscrowd`**. Dùng để phát triển và chọn cấu hình.
  - `Test-dev` (`1.610` ảnh): **chỉ mở 1 lần duy nhất sau khi khóa cấu hình trên VAL**. *(Ghi nhận trung thực: `test-dev` đã từng được xem ở V1 nên không gọi là "chưa từng quan sát tuyệt đối".)*
- **Phân bố 10 lớp trong `VAL` (`38.759` GT dương):** `car` `14.064` (`36,3%`), `pedestrian` `8.844` (`22,8%`), `people` `5.125` (`13,2%`), `motor` `4.886` (`12,6%`), `van` `1.975` (`5,1%`), `bicycle` `1.287` (`3,3%`), `tricycle` `1.045` (`2,7%`), `truck` `750` (`1,9%`), `awning-tricycle` `532` (`1,4%`), `bus` `251` (`0,6%`).
- **4 nhóm kích thước trong `VAL` (theo $\sqrt{w \cdot h}$):** `<8 px`: `2.342` (`6,0%`), `8–16 px`: `9.608` (`24,8%`), `16–32 px`: `14.625` (`37,7%`), `≥32 px`: `12.184` (`31,4%`).

### 5.2. Các độ đo & cách giải thích dễ hiểu trong 30 giây
- **IoU (*Intersection over Union*):** $\frac{\text{Diện tích giao}}{\text{Diện tích hợp}} \in [0, 1]$. Ví dụ `IoU ≥ 0,5` mới tính là đoán đúng (`TP`).
- **Precision (Độ chính xác):** $\frac{TP}{TP + FP}$ (trong những hộp báo ra, bao nhiêu là thật?).
- **Recall (Độ phủ):** $\frac{TP}{TP + FN}$ (trong những vật thật, tìm được bao nhiêu?).
- **AP (*Average Precision*):** Diện tích dưới đường cong Precision–Recall của 1 lớp (nội suy 101 điểm recall trong `COCOeval`).
  - **`AP50`:** AP tại `IoU = 0,50` (dễ tính — miễn chạm nửa hộp).
  - **`AP75`:** AP tại `IoU = 0,75` (khắt khe — bắt buộc vẽ hộp rất khít!).
  - **`mAP`:** trung bình cộng AP trên **10 ngưỡng IoU** (`0,50, 0,55, ..., 0,95`) và **10 lớp**.
  - **`APs / APm / APl`:** `mAP` riêng cho vật nhỏ ($< 32^2$), vừa ($32^2..96^2$), lớn ($\ge 96^2\text{ px}^2$).
- **`@100` vs `@500`:** `COCOeval` mặc định chấm tối đa `100` hộp/ảnh. Vì VisDrone có ảnh `> 100` vật, nhóm báo thêm `@500` làm chỉ số phụ cho cảnh đông (và **không bao giờ** lấy số `@500` đem so với ngưỡng `@100`!).
- **Paired & Video-Cluster Bootstrap (`B = 1.000`):**
  - *Tại sao cần?* Nếu mô hình A hơn B `+0,54 mAP`, thầy sẽ hỏi: *"Nhỡ may ăn may trên 1–2 cảnh dễ thì sao?"*
  - *Cách làm:* Bốc mẫu có hoàn lại `548` ảnh (hoặc chặt chẽ hơn: bốc mẫu có hoàn lại **`76` chuỗi video**, vì các frame trong cùng 1 video quay cùng 1 góc phố giống nhau!) lặp lại `1.000` lần; mỗi lần tính hiệu $\Delta = mAP_A - mAP_B$ trên **cùng** tập mẫu vừa bốc (*paired*). Lấy khoảng tin cậy 95% (`[2,5%, 97,5%]`). Nếu **cả 2 đầu đều `> 0`** (không chứa 0) ⇒ cải thiện có ý nghĩa thống kê, không phải ăn may!

---

## Phần 6 · Bộ 16 câu hỏi phản biện KHÓ nhất của thầy & cách trả lời ngắn gọn *(STT 7 — 5đ)*

### Dành cho TV1 (Nguyễn Võ An Vi)
1. **Q1:** *"Mấy em bảo làm model-centric, nhưng `+4,4 mAP` chủ yếu do tăng ảnh và tăng bước train đúng không?"*
   - **A:** Đúng một phần ạ, nên em gọi chính xác là **model- & training-centric** và tách sạch 3 lớp: riêng **model-centric thuần (`FPN_CARAFE_AMP`)** đóng góp **`+0,54 mAP / +0,57 APs`** ở `9.708v` (`p≤0 = 0,0000`, chỉ `+0,87%` FLOPs) kèm 5 đối chứng kiến trúc/gán nhãn âm; **training-centric** (`HR 2000×1200` + `9.708v`) đóng góp lớn nhất (`+1,19/+2,06` rồi `+1,91/+1,51`); **inference-centric** (`Soft-NMS`) đóng góp `+0,57/+0,67`.
2. **Q2:** *"CARAFE khác gì *nearest-neighbor* và *transposed convolution*?"*
   - **A:** *Nearest-neighbor* cố định, mù nội dung, vùng nhìn `1×1`. *Transposed conv* học được trọng số nhưng **dùng chung 1 bộ lọc cho mọi vị trí** và dễ tạo sọc bàn cờ (*checkerboard*), tốn nhiều tham số. **CARAFE** sinh **bộ lọc `5×5` riêng theo từng pixel dựa trên ngữ cảnh `3×3`**, lại nén kênh `256 → 64` trước nên chỉ thêm `0,65` GFLOPs!
3. **Q3:** *"Tại sao `CARAFE` chỉ thêm `0,87%` FLOPs mà tăng tới `17,4%` tham số (`32,3M → 37,9M`)?"*
   - **A:** Em đã kiểm trực tiếp từng tensor của `FPN_CARAFE_AMP`: tổng phần tăng là `+5.605.520` tham số, trong đó **cả 4 mô-đun CARAFE cộng lại chỉ `296.592` tham số (`5,3%` phần tăng, tức chỉ `+0,92%` toàn mạng!)**. Hơn `94,7%` còn lại nằm ở 2 lớp conv `3×3` kết nối ngang cho `P6/P7` (`lateral_convs.3` `2048→256` tốn `4,72M`, `lateral_convs.4` `256→256` tốn `0,59M`). Vì nằm ở tầng rất sâu (`stride 64/128`, kích thước không gian siêu nhỏ) nên chúng gần như không tốn FLOPs (`+0,87%`). Do đó tụi em ghi nhận trung thực gain cho **toàn bộ cổ mạng `FPN_CARAFE_AMP`**, không tách riêng mỗi phép phóng to.
4. **Q4:** *"Tại sao phải viết `FPN_CARAFE_AMP`? Sao không dùng thẳng `FPN_CARAFE` có sẵn?"*
   - **A:** Khi bật `--amp` (huấn luyện độ chính xác hỗn hợp FP16 trên T4/A100), kernel CUDA `carafe_forward_cuda` của `mmcv 2.1.0` chưa hỗ trợ `Half/FP16` và báo lỗi. Em bọc riêng bước `feature_reassemble` trong `fp32` (chỉ `0,65` GFLOPs nên hầu như không chậm đi) rồi ép kiểu lại.
5. **Q5:** *"Demo của em sao `E212` không chạy sống trên CPU laptop mà dùng dự đoán đã lưu?"*
   - **A:** Dạ vì `mmcv 2.1.0` bản CPU không biên dịch sẵn toán tử `CARAFE` (chỉ có trên CUDA). Em tách minh bạch 2 tab: tab **so sánh V3 ngoại tuyến** nạp đúng tệp dự đoán GPU thật đã chấm (`C0`, `DENS_SF`, `E211`, `E212`, `E215`), còn tab **chạy sống CPU** cho phép thầy tải ảnh bất kỳ để chạy `C0` / `E211` / `SAGE_FINAL_SF` thật; tuyệt đối không giả lập.
6. **Q6:** *"Tại sao không dùng `10p HHS` (`30,92`) mà chốt `5p soft` (`30,69`)?"*
   - **A:** `10p HHS` chỉ tăng `+0,23 mAP` (và thực ra `APs` giảm nhẹ `23,69 → 23,63`, `<8 px` giảm `7,95 → 6,78` do bỏ inner Soft-NMS) nhưng tốn thêm **`+43,9%` FLOPs** (`7,091` vs `4,928 TFLOPs/ảnh`). Hơn nữa `E212 5p` đã vượt `E211 10p` (`30,56 / 23,19`) trong khi tiết kiệm `29,9%` FLOPs.
7. **Q7:** *"Tắt `DGQP` (`GFLv2`) vì nó làm giảm điểm à?"*
   - **A:** Không khẳng định nó có hiệu ứng bằng đúng 0 hay làm giảm mạnh ạ — mà ở `4.854v`, tách riêng `B2` cho `28,12 / 21,45` so với `28,14 / 21,54` (`CI [-0,129, +0,076]`), tức **chưa có bằng chứng cải thiện có ý nghĩa thống kê**, nên theo nguyên tắc tiết kiệm & tối giản tụi em tắt `DGQP`.
8. **Q8:** *"Tại sao `C0` là `21,38` mà `E212` lên `30,69` (`+9,31`), có công bằng không?"*
   - **A:** Không so ngang 1–1 mà phải ghi rõ giao thức ạ: `C0` chạy 1 lượt `1333×800`, còn `E212` chạy 5 lượt `2000×1200`. Nếu ép `E212` về **đúng 1 lượt `1333×800`** thì đạt `24,22 / 14,22` (`+2,84 / +1,70`); còn so **cùng 5 lượt `2000×1200`** thì `E212` (`30,69`) hơn `E211` (`30,15`) `+0,54` và hơn `HR-DENS 4.854v` (`28,14`) `+2,55`.

### Dành cho TV2 (Nguyễn Minh Triết)
9. **Q9:** *"Tại sao phải chạy cluster bootstrap theo `76` chuỗi video thay vì chỉ bootstrap theo `548` ảnh?"*
   - **A:** Vì `548` ảnh VAL cắt từ `76` video drone (có video tới `35` frame giống góc quay). Bootstrap mức ảnh giả định 548 ảnh độc lập nhau nên có thể làm khoảng tin cậy hơi hẹp quá mức. Bootstrap theo cụm `76` chuỗi giữ nguyên sự phụ thuộc giữa các frame cùng cảnh; kết quả `E212 vs E211` vẫn có CI 95% **`[+0,213, +0,724]`** (`p≤0 = 0,0000`) ⇒ rất vững!
10. **Q10:** *"Có được gộp `548` ảnh của seed `2026` và `548` ảnh của seed `2027` thành `1.096` ảnh để chạy bootstrap không?"*
    - **A:** Tuyệt đối không ạ! Hai seed chấm trên **cùng một bộ `548` ảnh VAL**, không phải `1.096` ảnh độc lập. Tụi em chạy bootstrap riêng từng seed trên `548` ảnh / `76` chuỗi, rồi báo **trung bình 2 seed ± độ lệch giữa 2 seed**.
11. **Q11:** *"Trong `E212 vs E211`, `APl` tăng tận `+2,02` (`41,95 → 43,97`), sao không kết luận `CARAFE` giúp cải thiện vật lớn?"*
    - **A:** Vì trong VisDrone số lượng vật lớn `≥96×96 px` ở các lớp hiếm (`bicycle`, `awning-tricycle`) rất ít nên phương sai cực cao: CI 95% của `ΔAPl` là **`[-1,817, +8,907]`** (cắt qua 0), tương tự `AP75` (`[-0,269, +0,759]`). Tụi em chỉ kết luận có ý nghĩa thống kê cho `mAP` và `APs`.
12. **Q12:** *"Sao `RFLA` được đăng ECCV 2022 chuyên cho vật siêu nhỏ mà áp vào đây lại tụt `−2,35 mAP` và `−3,69 AP75`?"*
    - **A:** `RFLA` không sai — nó thật sự giảm tỷ lệ bỏ đói `<8 px` từ `46,56% → 0%` và tăng recall `@500` (`+6,66`). Nhưng khi áp sang **GFL**, `DFL` yêu cầu 4 khoảng cách biên `l, t, r, b ≥ 0` (tâm điểm neo phải nằm trong hộp). `RFLA` kéo `73,69%` mẫu dương `<8 px` ra **ngoài hộp GT**, gây `19,23%` cạnh âm bị cắt cụt về 0, đồng thời đẩy `32+` từ `P3` sang `P4/P5` (xung đột trọng số warm-start từ `K09`).
13. **Q13:** *"Tại sao `SNIP(240)` lại làm tụt điểm so với `MS-only` dù paper SNIP dùng để chống nhiễu scale?"*
    - **A:** Tụi em đã viết kiểm toán CPU trên `100` lát `TILES_DENS` thật: `orig_crowd` chỉ làm mất `0,20%` positive, `cut_crowd` mất `0,02%` (vô hại), nhưng vì lát `TILES_DENS` chỉ bằng ~60% khung hình nên khi resize lên `2000×1200` vật bị phóng `~2×`, khiến ngưỡng cố định `SNIP(240)` **xóa sổ `55,12%` (`479/869`) toàn bộ mẫu dương vật lớn `≥96 px`**.
14. **Q14:** *"Thêm tầng `P2` (stride 4) giúp `<8 px` tăng, sao lại loại `E215`?"*
    - **A:** Tầng `P2` làm tăng `<8 px` (`7,24 → 7,56`) và `standard/full` (`+0,64/+0,99`), nhưng vì không bật cân bằng loss `RB` nên `ATSS_P2` kéo **`60,0%` tổng mẫu dương** về tầng `P2` mới khởi tạo (đặc trưng `C2` còn nông), khiến **`8–16 px` sập `−1,31`**, `mAP` giảm `−0,61` (`p≥0 = 0,0000`), `8/10` lớp giảm, trong khi tốn **`2,73×` FLOPs** và **`50,8 GB` VRAM**. Trong khi `E212` không dùng `P2` vẫn đạt `<8 px = 7,95` (cao hơn `E215` `7,56`). Hướng mở tương lai là thử `P2 + RB + 9.708v`.
15. **Q15:** *"Seed `2026` chạy trên Kaggle `2×T4 (batch 4×2)`, seed `2027` chạy trên Modal `1×A100 (batch 8)` — có bị lệch không?"*
    - **A:** Tụi em đã kiểm trực tiếp config GFL: `backbone.norm_eval = True` (BN đóng băng), `neck` không có BN, `GFLHead` dùng `GroupNorm(32)` (độc lập kích thước batch/GPU), và `lr = 0,005` giữ nguyên (`effective batch = 8`) ⇒ tương đương kỳ vọng gradient. Quan trọng hơn, **trong cùng seed `2027` cả `HR-DENS` và `CARAFE` đều chạy trên `A100-40GB`**, nên so sánh nhân quả không lệch phần cứng; tụi em vẫn ghi chú minh bạch sự khác biệt phần cứng chéo seed.
16. **Q16:** *"Sao `E211` và `E212` trên Kaggle hiện trạng thái `ERROR`?"*
    - **A:** Cả hai chỉ báo lỗi ở **Cell 8 tùy chọn** (đánh giá chẩn đoán checkpoint trung gian `milestone_iter_4854.pth`) do `MilestoneCheckpointHook` thiếu `dataset_meta` (nên `init_detector` mặc định 80 lớp COCO → `KeyError: 'person'`). Toàn bộ `9.708` vòng train, `iter_9708.pth`, 3 milestone và **đủ 6/6 chế độ VAL chính** đã chạy xong 100% trước đó (đã kiểm `run_log.json`, SHA-256 và `548/548` ảnh). Tụi em đã vá `milestone_ckpt.py` trước khi chạy `seed 2027`.
