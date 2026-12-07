# CS331 — Phiếu nghiệm thu sản phẩm cuối (08/12/2026)

Nguồn: ảnh phiếu điểm do thành viên cung cấp 08/12/2026. Tổng 100 điểm; đánh giá riêng từng thành viên. Đây là tiêu chí kiểm tra sản phẩm, không phải điểm đã được giảng viên chấm.

| STT | Nội dung đánh giá theo phiếu | Điểm | Minh chứng cần có ở sản phẩm cuối |
|---|---|---:|---|
| 1 | Nêu được lý do, cơ sở thực hiện đề tài | 5 | Chương 1; slide mở đầu: khó khăn vật thể nhỏ, động cơ UAVGen |
| 2.1 | Phát biểu bài toán | 15 | Đầu vào ảnh RGB, đầu ra lớp + khung + điểm; 10 lớp, bài toán tối ưu APs và ràng buộc ngân sách |
| 2.2 | Hình minh họa cho bài toán | 5 | Ảnh VisDrone, phóng vật nhỏ, khung thật/dự đoán; phân biệt hình thật và sơ đồ |
| 3 | Phương pháp giải quyết: trình bày dễ hiểu và làm nổi bật điểm khác biệt so với các phương pháp khác | 30 | Sơ đồ thống nhất, UAVGen vs Copy-Paste, ①③ TV1, ②④ TV2, công thức đúng mã, giải thích SAHI/SF, không gán SAHI gốc cho nhóm |
| 4.1 | Thực nghiệm: Mô tả dataset | 10 | TRAIN 6471, FIT 5474, MONITOR 997, VAL 548, Test-dev 1610; lớp/kích thước, R1, nguồn dữ liệu, chống rò rỉ |
| 4.2 | Thực nghiệm: Độ đo đánh giá kết quả | 10 | IoU, AP/mAP/APs/AP50/AP75, coverage khác AP, ngưỡng @100 toàn ảnh khác COCO mỗi lớp; chi phí GPU và suy luận |
| 4.3 | Thực nghiệm: Kết quả các phương pháp | 5 | Bảng riêng TV1, TV2, cooloff; đối chứng công bằng, kết quả âm, seed, giao thức, phân biệt số đo và số bài báo |
| 4.4 | Thực nghiệm: Có chương trình demo, có thực nghiệm khác với tài liệu tham khảo | 5 | Demo TV1 chọn vùng + dự đoán đã lưu; TV2 trước/sau nhãn và biểu đồ lịch; chạy thử, ghi rõ dữ liệu thật/toy, không giả lập suy luận sống |
| 5 | Những nhận xét và kết luận rút ra được của học viên | 5 | Chương 5: B1-v1/B2-v1 thất bại, E4 phục hồi, COMB-B không cộng hưởng tại một seed, giới hạn TV1/TV2 |
| 6 | Nội dung slide trình bày đầy đủ, dễ hiểu, có đánh số trang | 5 | Slide đánh số 1–14 (hoặc số cuối thống nhất), tên người phụ trách, bảng có giao thức, biểu đồ có chú thích |
| 7 | Phần hỏi đáp | 5 | Từng thành viên luyện giải thích công thức, kiểm chứng, kết quả âm, chi phí và giới hạn; chỉ chấm chính thức khi bảo vệ |
| | Tổng | 100 | |

## Cổng nghiệm thu trước khi nộp
- [ ] Bản PDF LaTeX đủ 5 chương, không lỗi công thức; tài liệu tham khảo và liên kết bằng chứng.
- [ ] Một bộ slide nhóm có đánh số trang, phân rõ TV1 và TV2; thông tin thành viên/GVHD do nhóm xác nhận.
- [ ] Demo chạy được trên máy bảo vệ với dữ liệu thật đã lưu và ghi rõ chế độ ngoại tuyến; thiếu dữ liệu phải báo rõ.
- [ ] Mỗi kết quả ghi tên cấu hình, tập đánh giá, seed, ngân sách, cách giới hạn dự đoán, nguồn và độ xác minh.
- [ ] Không trộn K41 cooloff với COMB-B SN-SCS, không coi K40/K42b là FINAL đủ bốn cải tiến.
- [ ] Giữ riêng kết quả TV1 @100/@500 và TV2 evaluator gốc; không so trực tiếp với UAVGen nếu không khớp giao thức.
- [ ] Q&A và demo thực tế của từng thành viên được kiểm tra trực tiếp trước khi tự chấm hoàn tất.
