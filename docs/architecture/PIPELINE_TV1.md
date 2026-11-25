# SƠ ĐỒ KIẾN TRÚC SAGE-UAV — RIÊNG TV1

```text
                                       VisDrone TRAIN
                                        |         |
                                        |         +-----> TRAIN-FIT -> R0 GFL (TV2/GPU)
                                        |                         |
                                        |                         +--predict--> TRAIN-MONITOR
                                        |                                         |
              +-------------------------+                                         v
              |                                                             [③ hard mining]
              v                                                              |  lỗi bỏ sót
        [① region selection]                                                  |  lỗi định vị
          random / density                                                    |  nhầm lớp
          scale / scale+context                                               v
              |                                                    chọn ảnh khó có đa dạng
              +------------------------------+----------------------------------+
                                             |
                                   yêu cầu tạo/chọn mẫu
                                             |
                                  (Copy-Paste hoặc UAVGen)
                                             |
                                      ảnh bổ sung
                                             |
                  +--------------------------+-----------------------+
                  |                                                  |
                TV2: ②                                              TV2: ④
             sửa/kiểm nhãn                                     chất lượng & lịch phối trộn
                  |                                                  |
                  +-------------------------+------------------------+
                                            |
                                    GFL train/eval
                                            |
                             official VisDrone VAL, mAP/APs
```

Hai mô-đun ①③ không thay thế GFL và không trực tiếp làm tăng APs trừ khi dữ liệu của chúng được sử dụng huấn luyện. Đo độ bao phủ hình học của ① và lỗi trên monitor của ③ trước khi GPU chỉ là phép kiểm tra tiền đề.

### Khác biệt cụ thể so với UAVGen gốc
- ①: trọng số mới ưu tiên tiny, ngữ cảnh và lớp chưa được bao phủ, loại vùng quá trùng khi ngân sách K cố định; cần ablation tách từng thành phần.
- ③: sử dụng phân tích lỗi của detector ngoài tập huấn luyện và chọn các trường hợp khó kèm đa dạng; UAVGen gốc không được coi là không có hoàn toàn các cơ chế gần giống nếu chưa kiểm tra đầy đủ tài liệu bổ sung.

### Giao diện phụ thuộc
Từ TV2 cần `predictions_train_monitor.json` được xuất từ checkpoint GFL chưa học monitor; TV1 trả `hard_requests.json` cùng `selected_regions.json`; TV2 hồi đáp tập ảnh đã sinh/chọn và nhãn để chấm APs ở cùng ngân sách.
