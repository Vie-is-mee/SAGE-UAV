# Trạng thái hợp nhất TV1 + TV2 — 08/12/2026

## Mã và thực nghiệm

Nhánh này kết hợp TV1 `648b59d51bd8844002adc4a85b921d195b7cce6b` và TV2 `edf38c95ad26dfbb1b41cdba555105340864fa3b`. Giữ mã GFL, COCO B1, sampler DDP của hai bên; giữ riêng `mixing.py` (có cooloff) và `mixing_v2.py` (SN-SCS nguyên bản). Không sửa snapshot thực nghiệm đã khóa.

| Hồ sơ | Phương pháp | VAL mAP/APs (%) | Test-dev mAP/APs (%) |
|---|---|---:|---:|
| TV1 DENS_SF | A1-1 + fine-tune lát + sliced @100, TB hai seed | 26,29 / 18,90 | 21,31 / 12,80 |
| TV1 K40/K42b SAGE_FINAL_SF | A1-1 + cooloff + fine-tune lát, sliced @100, một seed | 26,29 / 18,77 | 21,19 / 12,76 |
| TV1 K41 | B1-v2 + cooloff 12%, full @100, một seed | 19,95 / 11,64 | 16,83 / 8,32 |
| TV2 E4 | Nhãn R1 gốc + SN-SCS 30%, evaluator gốc | 19,0 / 11,8 | Chưa đo |
| TV2 COMB-B | Nhãn E3 + đúng lịch E4, evaluator gốc | 18,9 / 11,5 | Chưa đo |

Ba dòng TV1 lấy từ hồ sơ TV1, chưa tái kiểm chứng checkpoint độc lập trong lượt tích hợp. Hai dòng TV2 từ notebook đã nghiệm thu. K41 không phải COMB-B của TV2. SAGE_FINAL_SF là tích hợp một phần: không dùng SN-SCS và chưa xác nhận đủ ①②③④. DENS_SF có thêm 4.854 bước fine-tune, không so trực tiếp với 9.708 bước/suy luận toàn ảnh. Cần ghi riêng nguồn và giao thức.

- [TV1](../tv1/RESULTS.md), [giao thức UAVGen](../tv1/paper_protocol.json).
- [TV1 chạy thêm TV2/cooloff](../tv2/RESULTS_TV2.md).
- [TV2 tám lượt nghiệm thu và audit](../tv2/RESULTS.md).
- [Phiếu điểm 100](../../docs/FINAL_SUBMISSION_RUBRIC.md).

## Dùng chung mã nguồn

`python -m src.sage_uav.interop --fit-coco FIT.json --original-coco R1.json --mosaic-manifest synthetic_manifest.json --quality-manifest manifest.json --fixed-schedule fixed.json --out schedule.json`

Adapter kiểm tra FIT ID, nguồn vùng mosaic, điểm chất lượng, tập ID, số bước và ngân sách; giữ toàn bộ pool kể cả dòng rejected của B1 (proxy chứ không phải nhãn chuẩn). Chỉ sử dụng COCO gốc khi tính phân tầng; nhãn đã sửa dùng ở đầu vào train nếu muốn thử COMB-B. Xuất lịch và SHA256. Với tập A1-1 khác R1, phải tạo dự đoán Teacher và manifest mới trên chính tập đó, không tái sử dụng ID/điểm chất lượng của R1.

`python -m kaggle.runner --stages train --train-split train_fit --synthetic R1 --tv2-schedule /path/schedule.json --max-iters 9708 --batch 4 --gpus 2 --run-name NAME`

`cooloff` vẫn là mode riêng của TV1. `auto_coco` chỉ dùng điểm trung tính, không phải đánh giá chất lượng thật; không dùng với chế độ lọc chất lượng. Không chạy lại GPU chỉ để hợp nhất mã. 

## Sản phẩm cuối

Các tệp Word/PowerPoint đã commit trong PR4 là phiên bản lịch sử của TV1; phải đối chiếu bảng kết quả TV2 mới và phiếu điểm trước khi coi là bản nhóm chính thức. Báo cáo/slide đã xuất ngoài kho của TV2 cũng không tự động là bản nhóm mới. Không tự tạo kết quả Test-dev hoặc FINAL. 
