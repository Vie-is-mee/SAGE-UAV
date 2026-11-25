# HỢP ĐỒNG DỮ LIỆU TV1 → TV2 (bản nháp để thống nhất)

TV1 chịu trách nhiệm sinh **yêu cầu vùng ảnh / yêu cầu tình huống lỗi**, TV2 phụ trách **chất lượng nhãn và lịch trộn dữ liệu**.

## selected_regions.json
Danh sách đối tượng gồm: `source_image_id` (ID COCO), `method`, `x`,`y`,`width`,`height` (điểm ảnh, tọa độ gốc), `source_split='train'`, `seed`, `budget`, `category_stats` (đếm vật thể được chứa trọn trong vùng). Không có ảnh được sinh trong tệp này. TV2 phải giữ provenance source ID và quyết định loại nhãn bị cắt/che khuất khi crop.

## hard_requests.json
Danh sách gồm `source_image_id`, `source_split='train-monitor'`, `error_counts`, `priority_score`, `target_classes`, `reason`, `checkpoint_id`, `synthetic`. Chỉ coi là yêu cầu có giá trị từ detector khi `synthetic=false` và checkpoint thật được xác minh ngoài tập monitor.

## Thống nhất điều kiện so sánh
- Budget: cùng số vùng/ảnh ở mỗi phương pháp, cùng kích thước ảnh, cùng seed huấn luyện GFL và tổng bước cập nhật.
- Định nghĩa tiny TV1: max(width,height) ≤12px cho thí nghiệm chọn vùng; APs chuẩn COCO là thước đo khác, không được dùng thay thế.
- `train_monitor` chỉ để quyết định sinh/chọn ảnh, official val chỉ để đánh giá/so sánh theo giao thức chốt trước.
- TV2 không phải đồng ý score do TV1 đặt là đúng; ② và ④ cần đánh giá chất lượng độc lập.
