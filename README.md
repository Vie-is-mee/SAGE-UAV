# SAGE-UAV — Nghiên cứu cải thiện dữ liệu huấn luyện để phát hiện vật thể nhỏ từ ảnh drone

> **CẬP NHẬT 05/12/2026 (KHÓA TOÀN BỘ THỰC NGHIỆM NHÓM — NHÁNH TÍCH HỢP `feat/tv1-tv2-integration-20261204`):** Toàn bộ thực nghiệm GPU thật của **TV1** (`K01–K32`, `DENS_SF★` VAL `26,29/18,90`, test-dev `21,31/12,80`), **TV2** (`00B`, `tv3ddd`, `K33–K39`, `K41`, `K42a/b`: `B1-v2 full` `+0,49 APs / +0,46 AP75` vs `K34`; `TV2_COMB_B★` VAL `19,95` vượt `R0_fit` cả 6/6 chỉ số, test-dev `+1,31 mAP` vs `K34`) và **Tích hợp TV1+TV2** (`K40/K42b` `SAGE_FINAL_SF★`: VAL `@100` `26,29/18,77`, kỷ lục VAL `@500` **`29,92/22,61`**, test-dev `21,19/12,76` với `APl 38,85` `+1,30` vs `DENS_SF`) đã hoàn tất và khóa. Xem [reports/tv1/RESULTS.md](reports/tv1/RESULTS.md), [reports/tv2/RESULTS_TV2.md](reports/tv2/RESULTS_TV2.md), [reports/group/BAO_CAO_SAGE_UAV_NHOM.docx](reports/group/BAO_CAO_SAGE_UAV_NHOM.docx) và [reports/group/SLIDES_SAGE_UAV_NHOM.pptx](reports/group/SLIDES_SAGE_UAV_NHOM.pptx).

> **CẬP NHẬT 02/12/2026:** PR #1 (TV2) và PR #2 (TV1) **đã gộp vào main**. TV1 đã đăng kết quả GFL trên VisDrone tại [reports/tv1/RESULTS.md](reports/tv1/RESULTS.md) (số liệu nhóm báo cáo, chưa kiểm chứng độc lập checkpoint trong kho). Phần TV2 **B1/B2 hiện mới có kiểm thử nguyên mẫu CPU, chưa có APs/mAP riêng**. Nhánh tiếp tục tích hợp B1/B2: [hướng dẫn 02/12](docs/TV2_INTEGRATION_20261202.md). Các mô tả có ngày 21/11 bên dưới là **lịch sử**, không phải trạng thái GitHub mới nhất.

> **Đồ án CS331 / thị giác máy tính • Tài liệu cập nhật: 21/11/2026**
>
> **Tình trạng minh bạch:** Đây là kho nghiên cứu của nhóm, không phải bản phát hành UAVGen chính thức. Hiện trên nhánh main mới có tài liệu; **bộ mã nguyên mẫu SAGE-UAV đã được tạo trong gói ZIP riêng nhưng CHƯA được đưa lên kho này**. Gói nguyên mẫu đã qua **12/12 kiểm thử CPU với dữ liệu mô phỏng**, không có nghĩa đã huấn luyện GFL, đã tái hiện UAVGen hoặc đã tăng mAP/APs trên VisDrone.
>
> **Quy tắc lưu trữ từ 21/11/2026:** Mọi quyết định, kết quả, liên kết bằng chứng, vấn đề và ý tưởng làm slide được ghi vào **[PROJECT_NOTES.txt](PROJECT_NOTES.txt)** theo dạng nhật ký có ngày; không thay kết quả cũ bằng giả định mới.

## 1. Đề tài trong một phút

Bài toán: cho ảnh RGB chụp từ UAV/drone, tìm **loại đối tượng và khung bao vị trí** của từng người, xe đạp, ô tô, xe máy và các lớp mục tiêu khác. Điểm khó là nhiều vật thể cực nhỏ (chỉ vài điểm ảnh), đứng sát nhau hoặc bị che khuất trong nền phức tạp.

**Hướng nghiên cứu:** tăng chất lượng **dữ liệu để học** (data-centric object detection), không phát minh mô hình phát hiện mới. Nền tảng là bài **UAVGen, CVPR 2026**, chuyên **sinh ảnh drone có điều kiện theo bố cục và mẫu vật thể**. Nhóm đề xuất **SAGE-UAV — Scale-Aware Generative Enrichment for UAV Detection**, với 4 cải tiến độc lập về chọn vùng, sửa nhãn, chọn tình huống khó và phối trộn dữ liệu. Đầu ra cuối cùng vẫn là một bộ phát hiện đối tượng như **GFL–ResNet50 + FPN**; không cần chạy FLUX trên drone khi dự đoán.

**Câu hỏi khoa học:** Với **cùng ngân sách vùng/ảnh sinh và số lần cập nhật mô hình**, các quy tắc chọn/sửa/dùng dữ liệu có nâng được **APs** (độ chính xác vật thể nhỏ theo COCO), mAP và mức độ hiệu quả của dữ liệu so với đối chứng không?

## 2. Bài báo UAVGen gốc và tình trạng tài nguyên

- **Bài báo chính thức:** Wenhao Li, Zimeng Wu, Yu Wu, Zehua Fu, Jiaxin Chen, *Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection*, **CVPR 2026**, trang 3772–3782. [Trang CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Visual_Prototype_Conditioned_Focal_Region_Generation_for_UAV-Based_Object_Detection_CVPR_2026_paper.html) · [PDF bài báo](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Visual_Prototype_Conditioned_Focal_Region_Generation_for_UAV-Based_Object_Detection_CVPR_2026_paper.pdf) · [arXiv](https://arxiv.org/abs/2604.02966).
- **GitHub chính thức của tác giả:** https://github.com/Sirius-Li/UAVGen . **Đã kiểm tra ngày 21/11/2026:** nhánh công khai chỉ chứa README thông báo mã sẽ được phát hành sau; **chưa tìm thấy mã triển khai VPC-DM/FRE-DP, trọng số sẵn dùng hay tập ảnh tổng hợp 738 ảnh để tải trực tiếp tại đó**. Việc bài báo viết “source code is available” chưa tương đương việc kho đã có mã chạy được.
- **Dữ liệu chuẩn:** [VisDrone chính thức](https://github.com/VisDrone/VisDrone-Dataset) (dữ liệu ảnh và nhãn thật, không phải “data do UAVGen sinh”); [UAVDT](https://sites.google.com/view/grli-uavdt/). Không được ngầm cho rằng ảnh tổng hợp mà tác giả dùng đã được công bố thành bộ dữ liệu tải xuống.
- **Mô hình đối chứng có sẵn:** [MMDetection — GFL](https://github.com/open-mmlab/mmdetection/tree/main/configs/gfl), cấu hình và checkpoint **cho COCO**, không phải trọng số GFL đã huấn luyện trên VisDrone của nhóm. [MMDetection](https://github.com/open-mmlab/mmdetection).
- **Bài đọc thêm liên quan:** [AeroGen CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Tang_AeroGen_Enhancing_Remote_Sensing_Object_Detection_with_Diffusion-Driven_Data_Generation_CVPR_2025_paper.html) · [SAHI](https://github.com/obss/sahi) · [Simple Copy-Paste CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Ghiasi_Simple_Copy-Paste_Is_a_Strong_Data_Augmentation_Method_for_Instance_Segmentation_CVPR_2021_paper.html) · [OHEM CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html) · [Soft Teacher ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Xu_End-to-End_Semi-Supervised_Object_Detection_With_Soft_Teacher_ICCV_2021_paper.html) · [Class-Balanced Loss CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html).

**Lưu ý nguồn:** Các kết quả tác giả trích bên dưới từ **Bảng 1, Bảng 3, Bảng 4 và Hình 5** của bài CVPR 2026. Đây **không** phải số liệu chạy bởi nhóm.

## 3. UAVGen gốc hoạt động thế nào?

### A. VPC-DM — mô hình sinh ảnh có điều kiện bằng mẫu vật thể

1. Từ ảnh thật có nhãn, dùng bộ phát hiện đã huấn luyện để chọn các mẫu vật thể có hình dáng rõ, khung bao khớp và điểm tin cậy cao. Tiếp tục chọn mẫu gần trung tâm đặc trưng của từng lớp.
2. Đặt mẫu người/xe được chọn vào vị trí khung bao mong muốn, tạo **biểu diễn bố cục**.
3. Kết hợp **mô tả toàn cảnh**, **mô tả từng loại và tọa độ đối tượng**, **mẫu trực quan**; đưa điều kiện qua ControlNet vào mô hình sinh ảnh dựa trên **FLUX**.
4. Trong học sinh ảnh, tăng chú trọng vào vùng tiền cảnh chứa đối tượng, tránh để nền chiếm phần lớn tín hiệu học.

**Ý nghĩa:** Không chỉ ra lệnh “sinh một chiếc ô tô ở đây” bằng chữ; cung cấp cả **mẫu ô tô thật trông như thế nào**, giảm sai hình dạng ở vật thể nhỏ.

### B. FRE-DP — quy trình tập trung vùng đối tượng

1. Lấy tâm khung bao thật, gom các tâm bằng K-means.
2. Tìm vùng cố định có thể chứa trọn **nhiều đối tượng**; cắt vùng tập trung để huấn luyện/sinh, thay vì luôn sinh toàn ảnh ít đối tượng.
3. Sinh ảnh tại các vùng đó rồi ghép vào ảnh ở độ phân giải gốc.
4. Dùng một mô hình phát hiện để sửa nhãn tổng hợp (Label Refinement): **thiếu đối tượng, sinh thừa đối tượng, lệch vị trí**. Bài gốc đã dùng IoU và ngưỡng tin cậy **theo lớp**. Vì vậy “chọn vùng nhiều vật thể” và “lọc nhãn theo lớp” **không phải phát minh của SAGE-UAV**.

**Phân biệt mô hình:**
- FLUX/ControlNet/VPC-DM: tạo **dữ liệu huấn luyện**.
- Faster R-CNN: hỗ trợ chọn mẫu vật thể và rà soát nhãn.
- GFL–ResNet50+FPN: **mô hình phát hiện dùng để đo chất lượng dữ liệu**; RemDet-X chỉ kiểm chứng mở rộng.
- Khi triển khai phát hiện ngoài đời thực: **chỉ cần detector**, không bắt buộc sinh ảnh trên drone.

## 4. Kết quả thực nghiệm do tác giả UAVGen công bố

| Bộ dữ liệu / mô hình | Ảnh thật | Có thêm UAVGen | Chênh lệch |
|---|---:|---:|---:|
| VisDrone / GFL–ResNet50, mAP | 24,5 | 25,9 | +1,4 điểm |
| VisDrone / GFL–ResNet50, AP50 | 42,1 | 44,8 | +2,7 điểm |
| VisDrone / GFL–ResNet50, APs | 15,4 | 16,7 | +1,3 điểm |
| UAVDT / GFL–ResNet50, mAP | 14,5 | 16,6 | +2,1 điểm |
| VisDrone / RemDet-X, mAP | 29,8 | 30,2 | +0,4 điểm |

**Bảng loại bỏ thành phần trên VisDrone (mAP):** chỉ ảnh thật **24,5** → sinh đơn thuần thiếu điều kiện quan trọng **23,8** (xấu đi) → có mẫu trực quan và mã hóa bố cục **25,2** → thêm chọn vùng **25,5** → thêm hiệu chỉnh nhãn (đầy đủ) **25,9**. Điều này cho thấy **sinh nhiều ảnh không tự động tăng độ chính xác**.

**Ngân sách sinh ảnh trong bài:** từ **18.649 vùng sinh** tác giả ghép thành **738 ảnh đầy đủ** trên VisDrone; tác giả huấn luyện GFL–ResNet50 **12 chu kỳ**, thử các ngân sách ảnh sinh 100, 300, 500, 738. Với các độ phân giải vùng trong Bảng 4, **256** cho mAP 25,9, **512** cho 25,6, **1024** cho 25,3. Đây là kết quả phụ thuộc giao thức gốc, không phải quy tắc “256 luôn tốt nhất”.

**Chi phí tái hiện:** bài báo mô tả huấn luyện hệ sinh ảnh ở độ phân giải 512×512, tốc độ học 1e-5, 60.000 bước, batch 8 trên NVIDIA A800; không nên hứa sẽ tái hiện đầy đủ chỉ với T4×2 trong 21 ngày.

**Điểm cần kiểm tra khi so sánh:** tài liệu VisDrone2019-DET phổ biến liệt kê **6.471 train / 548 val / 1.610 test-dev**, còn bài UAVGen ghi **1.580 test** theo thiết lập của họ; không coi hai con số là cùng một tập kiểm tra khi chưa xác nhận danh sách ảnh và giao thức.

## 5. Bốn cải tiến SAGE-UAV — bản đề cương 2.0 (18/11/2026)

| Mã | Chủ trì | Vấn đề còn mở từ UAVGen | Ý tưởng đề xuất | Đối chứng bắt buộc |
|---|---|---|---|---|
| **① Chọn vùng thích nghi** | TV1 | Vùng đông chưa chắc ưu tiên vật thể **cực nhỏ** hoặc đa dạng bối cảnh | Chấm điểm theo kích thước, mật độ, ngữ cảnh, độ mới, trùng lặp, chi phí; chọn K vùng | ngẫu nhiên / mật độ / chỉ kích thước / đầy đủ |
| **② Sửa nhãn theo kích thước và độ ổn định** | TV2 | Cùng một lệch 2 px gây tác động rất khác trên khung 8×8 so với khung lớn | IoU + sai lệch tâm chuẩn hóa theo kích thước + so dự đoán ảnh gốc và ảnh lật; KEEP/ADJUST/REVIEW | LR dạng nền / chỉ kích thước / chỉ ổn định / đầy đủ |
| **③ Chọn tình huống khó theo lỗi** | TV1 | Tạo ảnh theo phân bố tĩnh chưa tập trung những ca mà detector hay bỏ sót | Từ **TRAIN-monitor** đếm lỗi theo lớp, cỡ, bối cảnh; ưu tiên ca khó nhưng giữ định mức đa dạng | ngẫu nhiên / cân bằng lớp / chỉ ca khó / ca khó có cân bằng |
| **④ Trộn ảnh thật/ảnh sinh theo chất lượng** | TV2 | Ảnh sinh sai nhãn có thể làm hại học; tỷ lệ trộn cố định không tối ưu mọi giai đoạn | Chấm chất lượng ảnh, lọc ảnh yếu; ít ảnh sinh đầu kỳ, nhiều hơn giữa kỳ, giảm cuối kỳ | ảnh thật / tỷ lệ cố định / chỉ lọc / chỉ lịch / đầy đủ |

**Ý tưởng ① có thể mô hình hóa:** Score(vùng) = mức rất nhỏ + mật độ + đa dạng/ngữ cảnh − trùng lặp − chi phí, có trọng số cần hiệu chỉnh và so tách thành phần. **Ý tưởng ②:** so khung theo IoU cùng khoảng cách tâm, ngưỡng riêng theo kích thước, kiểm tra độ nhất quán. **Ý tưởng ③:** lỗi từ chính phần TRAIN được tách ra, tuyệt đối không lấy từ test/validation để quyết định sinh thêm. **Ý tưởng ④:** chỉ có ý nghĩa nếu **giữ số lần cập nhật mô hình** bằng đối chứng.

**Tính mới:** Đây là **4 giả thuyết nhóm đề xuất**, chưa chứng minh mới tuyệt đối hay tăng APs. Cần đối chiếu thêm SAHI/OHEM/Soft Teacher/Class-Balanced Loss và chạy thí nghiệm công bằng. Bản 1.0 (8 tuần, 3 thành viên, cải tiến ④ tùy chọn) **đã được bản 2.0 thay thế**.

## 6. Dữ liệu và quy trình xử lý

**Tập chính:** VisDrone2019-DET, **10 lớp**: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor. Tải từ [kho VisDrone](https://github.com/VisDrone/VisDrone-Dataset), mục **Task 1: Object Detection in Images**: **train 6.471 ảnh, val 548 ảnh, test-dev 1.610 ảnh**. **Tập phụ (nếu còn tài nguyên):** UAVDT, giao thức và ánh xạ lớp riêng.

**Chuyển nhãn:** VisDrone gốc có mỗi đối tượng trên một dòng dạng (x, y, width, height, score, category, truncation, occlusion). Chuyển sang COCO với (x, y, width, height), mã lớp và thông tin ảnh; kiểm tra thứ tự toạ độ, vùng bỏ qua **category 0**, category **11 (others)**, các khung rỗng/vượt ảnh và tình huống bị cắt. Giữ báo cáo các trường hợp bị loại, vẽ ít nhất 20 ảnh để đối chiếu nhãn. Ghi nhớ: xử lý **ignore** trong COCO mặc định có thể khác giao thức chính thức VisDrone.

**Nhóm kích thước:** APs dùng chuẩn COCO; có thể thêm nhóm **“cực nhỏ” sqrt(diện tích khung) < 16 pixel trên ảnh gốc** để phân tích riêng, không tự đổi tên chỉ số này thành APs. Giữ nguyên hệ tọa độ và quy tắc thay đổi kích thước ảnh trong mọi thí nghiệm.

**Chống rò rỉ dữ liệu:** chỉ dùng **train** để sinh ảnh, chọn mẫu, lọc chất lượng, rút tín hiệu lỗi; dành **train-monitor** tách riêng hoặc đánh giá ngoài phần đã dùng học để lấy lỗi; chỉ dùng **val** để đo và chọn cấu hình theo kế hoạch đánh giá; **test** chỉ đánh giá cuối theo quyền truy cập nhãn. Không đưa bản sao hoặc ảnh tổng hợp nguồn từ val/test vào train.

**Bước tiền xử lý D0 cần có bằng chứng:** số ảnh/đối tượng mỗi lớp, phân bố kích thước, tỷ lệ che khuất, 20 hình minh họa, số nhãn không hợp lệ và danh sách ảnh bị loại.

## 7. Mô hình, đo lường và thiết kế thí nghiệm

**Đối chứng chính R0:** GFL–ResNet50 + FPN trên **chỉ ảnh thật**. GFL là bộ phát hiện một giai đoạn; ResNet50 trích đặc trưng, FPN kết hợp đặc trưng ở nhiều mức độ phân giải, đầu phát hiện dự đoán lớp + vị trí khung. Dùng cấu hình MMDetection chính thức làm nền, đổi 10 lớp và thiết lập VisDrone. Không dùng điểm 24,5 của tác giả như R0 nhóm.

**Đo bắt buộc:** mAP@[0.50:0.95], AP50, AP75, **APs**, AP theo lớp; ở tầng dữ liệu đo bao phủ vật thể cực nhỏ, đa dạng lớp, tỷ lệ trùng lặp, chất lượng nhãn/độ sửa nhầm và giờ GPU. Tăng **coverage vùng** chưa chứng minh tăng **APs**.

**Ma trận:**

| Mã | Cấu hình | Ý nghĩa |
|---|---|---|
| D0 | Kiểm tra dữ liệu, chuyển COCO | Chứng minh dữ liệu sạch |
| R0 | GFL + ảnh thật | Mốc nhóm tự huấn luyện |
| R1 | R0 + ảnh tăng cường đơn giản/Copy-Paste, cùng ngân sách | Mốc tăng dữ liệu giá rẻ |
| A1 | R1 + ① | Đo tác động chọn vùng của TV1 |
| B1 | R1 + ② | Đo tác động sửa nhãn của TV2 |
| A2 | R1 + ③ | Đo tác động chọn ca khó của TV1 |
| B2 | R1 + ④ | Đo tác động phối trộn của TV2 |
| COMB-A | R1 + ① + ③ | Kiểm tra tương tác của TV1 |
| COMB-B | R1 + ② + ④ | Kiểm tra tương tác của TV2 |
| FINAL | R1 + ① + ② + ③ + ④ | Đánh giá kết hợp |
| R5/R6/R7 | RemDet-X / UAVGen gốc / nhiều seed | **Mở rộng, có điều kiện** |

Để biết lợi ích thực sự đến từ phần nào: **chỉ đổi một yếu tố trong mỗi đối chứng**, giữ nguyên tập val, kiến trúc, số ảnh sinh, khởi tạo, hạt giống ngẫu nhiên, kích thước, số lần cập nhật và cấu hình học; lưu log, số liệu, trọng số và phiên bản mã. Một số cải tiến có thể giảm mAP hoặc APs: cần lưu cả kết quả âm tính.

## 8. Trạng thái thực tế của nhóm — 21/11/2026

**[NHÓM — tài nguyên đã soạn ngoài GitHub]** Đã có gói nguyên mẫu SAGE-UAV riêng: chuyển nhãn VisDrone→COCO, chọn vùng ①, kiểm thử quy tắc sửa nhãn ②, chọn ca khó ③, sinh lịch phối trộn ④, tài liệu chạy thử và cấu hình định hướng GFL. Ngày 21/11/2026 đã chạy **12/12 kiểm thử CPU** trên dữ liệu **mô phỏng**.

**[DEMO — KHÔNG phải kết quả mô hình]** Chọn cùng 5 vùng 128×128 trên 4 ảnh hình học mô phỏng: bao phủ vật thể cực nhỏ lần lượt random **5/14**, density **6/14**, scale_only **11/14**, full **10/14**; mức bao phủ lớp tương ứng 4/5, 3/5, 4/5, 5/5. Chỉ là phép thử chức năng và thể hiện đánh đổi bao phủ–đa dạng.

**[CHƯA LÀM trên VisDrone thật]** Chưa tải/kiểm tra bộ VisDrone trong kho; chưa có D0 số liệu thực; chưa huấn luyện R0 GFL, chưa có trọng số và mAP/APs; chưa có ảnh tổng hợp VPC-DM tác giả; chưa có 100 nhãn ảnh sinh do người kiểm tra; chưa chạy đối chứng A1/B1/A2/B2/FINAL trên GPU. Mô-đun ④ trong nguyên mẫu mới **xuất lịch**, chưa được kết nối bộ nạp dữ liệu MMDetection.

**[GITHUB]** Repo này tại thời điểm cập nhật chỉ lưu tài liệu. **Không suy ra code đã push từ việc có gói ZIP ở ChatGPT.** Bước tiếp theo là đưa mã vào nhánh riêng, rà soát .gitignore và lập Pull Request trước khi gộp.

## 9. Cài đặt và cách bắt đầu (sau khi mã nguyên mẫu được đưa lên repo)

Môi trường thử CPU (chạy từ thư mục gốc của bộ mã nguyên mẫu, không phải từ repo chỉ có README):

~~~powershell
python -m pip install -e ".[test]"
python scripts/make_demo_fixtures.py
python -m pytest -q
~~~

Sau khi tải VisDrone và đưa vào **data/raw/VisDrone2019-DET-train/{images,annotations}** và thư mục **val** tương tự:

~~~powershell
python -m sage_uav.cli prepare --raw data/raw --out data/processed/visdrone --split train --image-mode copy
python -m sage_uav.cli prepare --raw data/raw --out data/processed/visdrone --split val --image-mode copy
python -m sage_uav.cli regions --coco data/processed/visdrone/annotations/train.json --out experiments/A1 --k 100 --crop 512 --mode all --seed 42
~~~

**Chỉ khi đã có phần mã trên GitHub**, thiết lập GFL + MMDetection trong môi trường GPU tương thích rồi chạy thử 64–100 ảnh để phát hiện lỗi, sau đó huấn luyện R0 đầy đủ. **Không coi lệnh hướng dẫn trên là bằng chứng đã chạy GPU**. Tài nguyên mạnh hơn mới cân nhắc nhánh VPC-DM/FLUX. Nếu phải dùng Copy-Paste thay thế, luôn ghi tên bộ sinh thật và **không gọi là tái hiện UAVGen**.

## 10. Lịch 21 ngày (đề cương 2.0)

| Thời gian | TV1: chọn vùng & tình huống khó | TV2: nhãn & phối trộn | Bàn giao chung |
|---|---|---|---|
| **18–24/11** | D0 + ① | ② + thiết lập GFL | Mã, kiểm thử, ảnh minh họa; khởi động R0 |
| **25/11–01/12** | ③ + phân tích lỗi TRAIN-monitor | ④ + đánh giá chất lượng | Đối chứng từng mô-đun và R0/R1 nếu GPU đủ |
| **02–08/12** | Tích hợp ①③ | Tích hợp ②④ | Ma trận loại bỏ thành phần, demo, báo cáo, 12 slide |

Thứ tự ưu tiên ngay bây giờ: **(1) đưa mã nguyên mẫu lên nhánh riêng; (2) tải và kiểm tra VisDrone D0; (3) chạy R0; (4) tạo bộ ảnh R1 có nguồn gốc rõ; (5) mới đo A1/B1/A2/B2; (6) tích hợp, thuyết trình.**

## 11. Ghi chép để làm slide và báo cáo

Tệp bắt buộc: **[PROJECT_NOTES.txt](PROJECT_NOTES.txt)**. Mỗi lần học/chạy/sửa quyết định phải ghi:
1. Ngày giờ, công việc và người thực hiện.
2. Nhãn nguồn: **[PAPER]** tác giả công bố; **[TEAM_REAL]** nhóm chạy trên VisDrone thật; **[TOY]** kiểm thử mô phỏng; **[PLAN]** chưa làm; **[ISSUE]** vướng mắc; **[DECISION]** quyết định đã chốt.
3. Link bài báo, mã phiên bản Git, đường dẫn config/log/ảnh/checkpoint, tập dữ liệu và seed liên quan.
4. Số liệu có **đơn vị, tập đánh giá, cấu hình**; giải thích điều tăng/giảm; ít nhất một trường hợp thất bại nếu có.
5. Một câu rút ra dùng được cho slide, cùng số hình/bảng và nguồn.

**Nguyên tắc bắt buộc:** Không bao giờ biến số liệu UAVGen 24,5→25,9 thành số của nhóm; không dùng bảng dữ liệu mô phỏng để tuyên bố tăng APs; không nói “có code/weights tác giả” nếu chưa tìm thấy tệp được phát hành; khi trích kết quả phải nêu rõ bộ dữ liệu và giao thức đánh giá.

---
**Nguồn nội bộ:** Đề cương *SAGE-UAV 2 thành viên, 4 cải tiến, 21 ngày*, v2.0 ngày 18/11/2026 (ưu tiên); bản v1.0 8 tuần (để tham khảo lịch sử). Nội dung được kiểm tra lại với bài UAVGen CVPR 2026 và repo tác giả ngày 21/11/2026.


## 12. TV2 — Nhánh triển khai cải tiến ② và ④ (21/11/2026)

Nhánh `feat/tv2-b1-b2-20261121` bổ sung mã thực thi **B1/B2** của thành viên 2; chỉ gộp vào `main` sau khi đã xem xét yêu cầu gộp và kiểm thử tự động.

- [Hướng dẫn TV2, thí nghiệm B1/B2 và điều kiện chạy thật](docs/TV2_TASKS.md).
- [Báo cáo mô phỏng TV2](reports/TV2_TOY_RESULTS.md).
- [Nhật ký nghiên cứu](PROJECT_NOTES.txt) ghi kết quả, cảnh báo và công việc còn thiếu.
- Mã: `src/sage_uav/labels.py`, `src/sage_uav/mixing.py`, `src/sage_uav/tv2_cli.py`.
- Kiểm thử: `tests/test_tv2_labels.py`, `tests/test_tv2_mixing.py`.

Chạy trên nhánh TV2 (không cần GPU):

```bash
python -m pip install -e '.[test]'
python -m pytest -q
bash scripts/run_tv2_demo.sh
```

Windows PowerShell:

```powershell
python -m pip install -e ".[test]"
.\scripts\run_tv2_demo.ps1
```

**Giới hạn:** đầu vào `demo/tv2` là dữ liệu mô phỏng. Kết quả mô phỏng không chứng minh tăng APs/mAP; hiện chưa có bộ 100 ảnh sinh do người xác minh, chưa có trọng số GFL và chưa gắn lịch ④ vào MMDetection. `lr_proxy` là đối chứng IoU đơn giản, không phải thuật toán LR gốc tái hiện nguyên vẹn. Vì vậy trạng thái nghiên cứu vẫn là **chưa hoàn thành kiểm chứng trên VisDrone thật**.
