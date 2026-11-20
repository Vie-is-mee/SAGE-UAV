# BẢN ĐỒ ĐỌC BÀI BÁO DÀNH RIÊNG THÀNH VIÊN 1

## 1. UAVGen — CVPR 2026
- Nguồn: https://openaccess.thecvf.com/content/CVPR2026/html/Li_Visual_Prototype_Conditioned_Focal_Region_Generation_for_UAV-Based_Object_Detection_CVPR_2026_paper.html
- Phần đọc: Fig.2, phần FRE-DP và thủ tục vùng trọng tâm, bảng thí nghiệm kích thước vùng, cách dùng VPC-DM và label refinement.
- Cái tác giả đã có: tăng dữ liệu bằng mô hình sinh điều kiện, chọn vùng tập trung nhiều vật thể, kiểm tra/sửa nhãn.
- TV1 không được gọi “chọn vùng đông vật thể”, “cắt vùng 256px” là cải tiến mới. Cần chứng minh giá trị của **ngân sách vùng có xét kích thước/ngữ cảnh/độ trùng lặp**.
- Câu hỏi cần đối chiếu lại từ bản PDF gốc: thuật toán chọn vùng chính xác, những tham số tác giả sử dụng, lớp và kích thước nhóm vật thể.

## 2. SAHI — ICIP 2022
- Nguồn: https://arxiv.org/abs/2202.06934
- Phần đọc: ưu nhược điểm ảnh lát trong phát hiện vật thể nhỏ; ngữ cảnh và xử lý chồng lặp.
- Phân biệt: SAHI không đồng nghĩa phương pháp chọn ngân sách vùng **để tạo dữ liệu mới**. Hướng TV1 mượn trực giác về ngữ cảnh/tỷ lệ nhưng đề xuất tiêu chí tối ưu riêng, cần tìm các công trình gần hơn trước khi khẳng định mới.

## 3. OHEM — CVPR 2016
- Nguồn: https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html
- Phần đọc: chọn ví dụ khó trong giai đoạn huấn luyện để mô hình học hiệu quả.
- Phân biệt: cải tiến ③ dùng **lỗi ngoài tập train-fit, trên train-monitor**, phân bổ ngân sách tạo/chọn ảnh mới và giữ đa dạng lớp; chưa được chứng minh mới hoàn toàn, cần so với cả các kỹ thuật chủ động chọn dữ liệu khác.

## 4. AeroGen — CVPR 2025
- Nguồn: https://openaccess.thecvf.com/content/CVPR2025/html/Tang_AeroGen_Enhancing_Remote_Sensing_Object_Detection_with_Diffusion-Driven_Data_Generation_CVPR_2025_paper.html
- Phần đọc: sinh ảnh theo bố cục và cách đo chất lượng dữ liệu tổng hợp. Đừng cố tái tạo cả bộ sinh ảnh nếu điều này khiến không còn thời gian kiểm thử ①③.

## 5. GFL — NeurIPS 2020
- Nguồn: https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html
- Chỉ cần đủ hiểu đầu ra COCO predictions, nghĩa của bbox/score/nhãn, APs/mAP; checkpoint chủ yếu do TV2 dựng nhưng ③ phụ thuộc kết quả dự đoán TRAIN-MONITOR.

**Quy tắc:** nguồn và mục tiêu đọc đã xác định, còn chi tiết thuật toán/phép so sánh cần ghi trang/bảng sau khi mở trực tiếp toàn văn. Chỉ trích dẫn điều đã kiểm tra.
