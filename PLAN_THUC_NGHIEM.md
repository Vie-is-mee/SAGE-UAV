# Lộ trình nghiên cứu và thực nghiệm UAVGen – phiên bản 1.0

**Thời điểm bắt đầu:** 13/11/2026. **Đề tài:** Phát hiện vật thể nhỏ từ ảnh UAV bằng dữ liệu bổ sung có chọn lọc. **Nguyên tắc:** Chỉ báo kết quả khi có dữ liệu, mã nguồn, nhật ký và cấu hình chạy.

## 0. Luận điểm nghiên cứu

Bài **UAVGen (CVPR 2026)** cải thiện độ chính xác phát hiện vật thể bằng cách tạo ảnh có điều kiện theo vật thể mẫu và vị trí, sinh vùng ảnh tập trung nhiều đối tượng, sau đó kiểm tra/hiệu chỉnh nhãn. Trên VisDrone, bài báo báo cáo GFL đạt mAP **24,5** với ảnh thật và **25,9** khi bổ sung ảnh UAVGen; AP vật thể nhỏ từ **15,4** lên **16,7**. Đây là kết quả của **tác giả**, không phải nhóm đã tái lập.

Kho chính thức vẫn chỉ có README thông báo sẽ công bố mã tại thời điểm kiểm tra. Việc tái hiện nguyên bản FLUX/ControlNet có thể đòi tài nguyên lớn và các chi tiết triển khai chưa được công bố. Vì vậy **không bắt đầu bằng việc huấn luyện FLUX từ đầu**.

**Đề xuất cần kiểm chứng (tên làm việc, không tuyên bố tính mới):** *Scale- and Coverage-Aware Focal Region Selection* (SC-FRS), tức **chọn vùng ảnh có xét kích thước và tỷ lệ bao phủ**. Vùng nào ưu tiên không chỉ tùy theo số vật thể mà còn theo số vật thể rất nhỏ chưa được chọn, phân bố lớp, và mức trùng lặp giữa các vùng.

Đề xuất có thể kết hợp **kiểm tra nhãn theo kích thước** ở giai đoạn sau. Cả chọn vùng lẫn kiểm tra nhãn đều phải so với các phương pháp đã công bố để đánh giá tính mới; không kết luận chỉ từ kết quả trên dữ liệu giả lập.

## 1. Kiến trúc và các thành phần

**Bộ phát hiện giữ nguyên để đối chứng:** `Ảnh → ResNet-50 → FPN → GFLHead → khung bao, lớp, độ tin cậy`. Mục tiêu là đo hiệu quả từ thay đổi dữ liệu, không trộn thêm thay đổi kiến trúc.

**Nhánh xử lý dữ liệu:** `Ảnh + nhãn VisDrone → xác định các vùng nhỏ cần chú ý → chọn vùng (ngẫu nhiên / nhiều vật thể / SC-FRS) → [sinh ảnh có điều kiện nếu có] → kiểm tra chất lượng và nhãn → ảnh huấn luyện bổ sung → GFL`.

**Bài tham khảo nền tảng:**
1. UAVGen, CVPR 2026: phương pháp sinh dữ liệu, chọn vùng, sửa nhãn – https://openaccess.thecvf.com/content/CVPR2026/html/Li_Visual_Prototype_Conditioned_Focal_Region_Generation_for_UAV-Based_Object_Detection_CVPR_2026_paper.html
2. Supplementary UAVGen: thực nghiệm loại bỏ từng thành phần, thuật toán sửa nhãn – https://openaccess.thecvf.com/content/CVPR2026/supplemental/Li_Visual_Prototype_Conditioned_CVPR_2026_supplemental.pdf
3. GFL, NeurIPS 2020: mô hình phát hiện nền – https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html
4. AeroGen, CVPR 2025: so sánh phương pháp tạo dữ liệu – https://openaccess.thecvf.com/content/CVPR2025/html/Tang_AeroGen_Enhancing_Remote_Sensing_Object_Detection_with_Diffusion-Driven_Data_Generation_CVPR_2025_paper.html
5. RemDet, AAAI 2025: kiểm tra mở rộng với mô hình chuyên cho UAV – https://ojs.aaai.org/index.php/AAAI/article/view/32490

## 2. Các giai đoạn và điểm dừng kỹ thuật

| Mốc | Việc phải thực hiện | Bằng chứng cần có | Điều kiện chuyển bước |
|---|---|---|---|
| P0 – Xong trong môi trường hiện tại | Kiểm thử mã chọn vùng và chuyển nhãn, chạy thí nghiệm trên bố cục giả lập | `results/cpu_pilot/summary.json`, `per_scene.csv`, hình vùng ảnh, 3 bài kiểm thử | Mã chạy được, số liệu rõ là giả lập |
| P1 – Nạp VisDrone (GPU chưa cần) | Tải train/val chính thức; đổi nhãn sang COCO; kiểm tra 20 ảnh và đối tượng có kích thước cực nhỏ; kiểm tra nhãn ignore | ảnh minh họa, JSON, thống kê lớp, lỗi chuyển nhãn | Ảnh và nhãn đúng; train/val không trùng |
| P2 – GFL gốc | Cài MMDetection, chạy 64 ảnh để thử, sau đó E1 toàn tập | mã, cấu hình, log, checkpoint, mAP/AP50/APs trên val | Có ít nhất một kết quả trên val tái lập được |
| P3 – Tăng dữ liệu thông thường | Dùng crop/resize và/hoặc copy-paste với nhãn đúng, giữ GFL và lịch huấn luyện | ảnh bổ sung, kết quả E2, tham số | Có đối chứng E1/E2 công bằng |
| P4 – Cải tiến vùng ảnh | So sánh ngẫu nhiên, chọn mật độ và SC-FRS trên nhãn **VisDrone thật** với số vùng/cỡ vùng bằng nhau | tỷ lệ bao phủ chung/cực nhỏ, theo lớp, độ trùng lặp, kiểm tra không rò rỉ | Chỉ chuyển sang huấn luyện nếu cải tiến có ý nghĩa trên dữ liệu thật |
| P5 – Đánh giá trên mô hình | Tạo dữ liệu bổ sung theo 2 chính sách chọn vùng, huấn luyện GFL ở cùng cấu hình | E3/E4, phân tích sai số, APs, mAP, 3 seed nếu đủ tài nguyên | APs/mAP cải thiện có độ ổn định và không đánh đổi quá lớn |
| P6 – Sinh ảnh UAVGen / RemDet | Khi mã FLUX khả dụng và đủ GPU, thay bản tăng cường đơn giản bằng ảnh sinh có điều kiện, kiểm tra nhãn và thử RemDet-X | mã sinh ảnh, nguồn ảnh, tài nguyên, kết quả so sánh | Thực nghiệm phải minh bạch phạm vi tái hiện |

**Cách đọc kết quả:** APs không đồng nghĩa với “tỷ lệ vùng ảnh chứa vật thể nhỏ”. P0 và P4 đo tỷ lệ khung bao được bao phủ, chưa phải độ chính xác của mô hình. P2/P3/P5 mới có thể cho kết quả mAP/APs.

## 3. Ma trận thực nghiệm khoa học

- **E0:** GFL–ResNet50, ảnh VisDrone thật. Đây là đối chứng huấn luyện.
- **E1:** E0 + tăng cường ảnh thông thường (nếu có, cùng số ảnh/ngân sách).
- **E2:** E0 + bổ sung vùng ảnh chọn bằng mật độ đối tượng.
- **E3:** E0 + bổ sung vùng ảnh chọn bằng SC-FRS, cùng số lượng vùng, cỡ vùng, cấu hình GFL và lịch huấn luyện với E2.
- **E4:** E3 + kiểm tra/hiệu chỉnh nhãn (khi có ảnh sinh thực sự); thử nhãn cố định và nhãn có xét kích thước.
- **E5 (tùy GPU):** trên RemDet-X, đối chiếu E0 và biến thể tốt nhất; không bắt buộc trước khi hoàn tất E3.

Để không đánh đồng ảnh cắt có sẵn với ảnh **mới được sinh ra**, mọi ảnh tăng cường phải ghi nguồn: `real_crop`, `copy_paste`, `generated_flux`, `generated_other`. Dữ liệu cắt từ ảnh thật không được gọi là “ảnh UAVGen tạo ra”.

**Điều kiện so sánh:** cùng tập train/val, cùng mô hình, cùng nguồn trọng số khởi tạo, cùng số vòng, cùng kích thước đầu vào, cùng số ảnh bổ sung, cùng quy tắc đánh giá; ghi rõ mọi điểm khác. Chỉ dùng tập val để phát triển; test-dev dùng sau khi chốt lựa chọn để tránh lựa chọn theo test.

**Ngưỡng mục tiêu đề xuất (chỉ là tiêu chí quản trị, không bảo đảm):** ưu tiên cải thiện APs ≥0,5 điểm trên val so với E2 và mAP không giảm quá 0,2 điểm. Với kết quả chính cần ít nhất 3 seed và phân tích trường hợp thua. Đích tham vọng dài hạn là **vượt 25,9 mAP** trên điều kiện tương đương UAVGen; muốn tuyên bố vượt cần khớp giao thức bài báo.

## 4. Tài nguyên cần có

- Máy hiện tại trong ChatGPT: Python trên CPU, không có GPU CUDA; phù hợp kiểm tra logic, ảnh, nhãn và chỉ số hình học.
- Máy GPU/Kaggle/Colab của bạn: tải VisDrone train (1,44 GB), val (0,07 GB); MMDetection 3.x, PyTorch + CUDA, đủ dung lượng làm việc. Để chạy GFL ở độ phân giải bài báo cần kiểm tra bộ nhớ thực tế.
- Chạy thử 64 ảnh trước khi chạy đủ tập. **Không có kết quả huấn luyện GFL nào được tạo trong P0.**

## 5. Việc làm theo thứ tự, không làm lan man

**Ngay bây giờ:** xem báo cáo P0, hiểu vì sao SC-FRS tăng bao phủ vật thể cực nhỏ nhưng đánh đổi bao phủ lớp; kiểm tra hình vùng được chọn. **Kế tiếp:** có train/val VisDrone thật, chuyển nhãn và thống kê. **Sau đó:** chạy E0 trên GPU. **Chỉ khi E0 ổn** mới đánh giá cải tiến trong ảnh thật. **Cuối cùng:** nếu điều kiện cho phép, xây dựng nhánh FLUX/ControlNet và thử RemDet-X.

### Mẫu báo cáo mỗi tuần

- Đã làm: mô tả việc có bằng chứng kèm đường dẫn, không chỉ “đang nghiên cứu”.
- Kết quả: bảng rõ xuất xứ và loại dữ liệu; ghi `chưa có` nếu chưa chạy.
- Lỗi/khó khăn: lỗi cụ thể, bước tái hiện, ảnh hưởng.
- Việc tuần sau: 2–3 nhiệm vụ kiểm tra được, người phụ trách và hạn.
