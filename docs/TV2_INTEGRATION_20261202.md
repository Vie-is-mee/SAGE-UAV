# Thành viên 2 — Kết nối B1/B2 với dữ liệu TV1 và GFL (02/12/2026)

> **Trạng thái:** Mã kết nối đã được xây dựng và kiểm thử bằng dữ liệu nhỏ mô phỏng. **CHƯA chạy B1/B2 trên VisDrone thật, CHƯA có kết quả APs/mAP riêng của TV2.** Không đồng nhất kết quả của TV1 với kết quả cải tiến ②/④.
>
> PR đang phát triển: `feat/tv2-coco-sampler-20261202`. Không gộp tự động vào main.

## 1. Thông tin mới từ kho hiện tại

- PR #1 (TV2 bản nguyên mẫu) đã gộp ngày 24/11; PR #2 (TV1) đã gộp ngày 25/11.
- TV1 đã đăng [kết quả GFL VisDrone VAL và test-dev](../reports/tv1/RESULTS.md); C0 **VAL full@100 mAP 21,38 / APs 12,52**. Các chỉ số này là **báo cáo của TV1**, chưa phải kiểm chứng độc lập từ checkpoint trong kho.
- TV1 đã có bộ sinh **Copy-Paste Mosaic thay thế VPC-DM**: `src/generator.py` xuất `instances.json`, `synthetic_manifest.json`, `images/`. Đây **không phải UAVGen gốc**.
- Bộ mã TV2 cũ có bộ so nhãn một ảnh và xuất lịch phối trộn, **chưa áp dụng vào huấn luyện**; phần bổ sung này tạo đường nối tới GFL.

## 2. B1 — Kiểm tra ảnh và nhãn COCO thực tế

Nguồn đầu vào bắt buộc:

1. `data/annotations/instances_train_fit.json` — tập TRAIN-FIT **không có dữ liệu VAL/TEST**, có tên ảnh thật.
2. `syn/R1/instances.json` — ảnh ghép do TV1 tạo và nhãn tổng hợp COCO.
3. `syn/R1/synthetic_manifest.json` — liệt kê `sources[].file_name` của từng ảnh ghép; mọi ảnh nguồn phải có trong TRAIN-FIT.
4. Hai tệp dự đoán COCO từ **cùng một checkpoint GFL**, trên ảnh tổng hợp: ảnh gốc và ảnh **lật ngang chưa đổi khung về hệ tọa độ gốc**.

Tạo dự đoán (GPU có MMDetection):

```bash
python scripts/tv2_predict_flip.py \
  --config /kaggle/working/runs/R0_fit/config.py \
  --checkpoint /kaggle/working/runs/R0_fit/work/iter_9708.pth \
  --synthetic-coco /kaggle/working/syn/R1/instances.json \
  --images /kaggle/working/syn/R1/images \
  --out /kaggle/working/tv2_teacher
```

**Chú ý:** đường dẫn trọng số ở trên là ví dụ, phải tra đúng checkpoint từ nhật ký Kaggle trước khi chạy. Nếu checkpoint thực nằm trong Kaggle Input, thay bằng đường dẫn thực. Không giả định mô hình/ảnh đã có sẵn ở máy cục bộ.

Chạy B1 kiểm tra ảnh tổng hợp:

```bash
python -m sage_uav.tv2_coco \
  --fit-coco /kaggle/working/data/annotations/instances_train_fit.json \
  --synthetic-coco /kaggle/working/syn/R1/instances.json \
  --manifest /kaggle/working/syn/R1/synthetic_manifest.json \
  --predictions /kaggle/working/tv2_teacher/predictions_original.json \
  --predictions-flip /kaggle/working/tv2_teacher/predictions_flip_raw.json \
  --out /kaggle/working/tv2/B1 \
  --mode full
```

Xuất: `audit.json`, `label_decisions.csv`, `manifest.json`, `excluded.json`, `metrics.json`.

- Mỗi nhãn có quyết định **KEEP / ADJUST / REVIEW**, mã lớp, hình chữ nhật trước/sau, độ tin cậy, tính nhất quán.
- Có ít nhất một nhãn hoặc dự đoán ở trạng thái REVIEW thì **loại toàn bộ ảnh tổng hợp khỏi tập đủ điều kiện tự động**, không âm thầm bỏ một nhãn trong khi vẫn dùng phần còn lại.
- Nhãn bỏ qua `iscrowd=1` đã có trong Mosaic phải được **giữ** khi xuất COCO.
- Mỗi ảnh có `source_image_ids` trỏ về TRAIN-FIT; bất kỳ ảnh nguồn nằm ngoài TRAIN-FIT làm **dừng** toàn bộ phép xử lý.
- `label_quality` ở đây là **điểm phù hợp với dự đoán GFL**, chỉ đóng vai trò **đại diện chất lượng**, không phải tỷ lệ nhãn thật được người xác minh.
- Mặc định **không xuất nhãn huấn luyện tự động**. Chỉ thêm `--allow-pseudo` nếu chủ động chấp nhận nhãn đề xuất chưa được người xác minh; kết quả ghi vào `pseudo_coco.json`, mang nhãn cảnh báo.

**Đánh giá 100 ảnh bằng người:** chạy thêm `--limit-images 100`, tạo bản COCO có khung được rà soát độc lập với cùng `image_id`, truyền `--human-coco /DUONG_DAN/human_verified.json`. Tệp tham chiếu **không được sinh từ chính bộ phát hiện**. So bốn chế độ `lr_proxy`, `scale_only`, `stability_only`, `full` trên **cùng ảnh/cùng dự đoán/checkpoint**; tính F1, sửa nhầm và tỷ lệ đưa kiểm tra. `lr_proxy` chỉ là đối chứng đơn giản theo IoU, **không phải tái lập chính xác LR gốc UAVGen**.

## 3. B2 — Sinh lịch và áp dụng trực tiếp cho trình huấn luyện

B1 tạo `manifest.json` có `real_image_ids` từ TRAIN-FIT và `synthetic` là các ảnh tổng hợp đủ điều kiện. Với 2 GPU, 4 ảnh/GPU và 9708 bước học, tỷ lệ cố định 0,3:

```bash
python -m sage_uav.tv2_cli mix \
  --input /kaggle/working/tv2/B1/manifest.json \
  --out /kaggle/working/tv2/B2 \
  --mode all --epochs 1 --steps 9708 --batch-size 8 \
  --seed 2026 --fixed-ratio 0.30 --min-quality 0.65
```

`--epochs 1` ở đây là **một dãy 9708 bước cho bộ lấy mẫu**, không phải “huấn luyện GFL một epoch”. Nếu muốn đường cong tăng/giảm theo giai đoạn, dùng nhiều phần (`--epochs 12 --steps 809` = 9708 bước), các cấu hình phải cùng tổng 9708 bước và 8 ảnh toàn cục mỗi bước. Đây là tham số minh họa: căn cứ chính là `max_iters` thật của đối chứng.

Khi các phương pháp có **cùng tỷ lệ ảnh sinh**, `fixed`, `quality_only`, `curriculum_only`, `full` có cùng **tổng lượt ảnh sinh và số bước cập nhật**, nhưng chính sách chọn ảnh/đường cong theo thời gian khác nhau. Nếu danh sách đã lọc rỗng, quy trình phải báo lỗi thay vì tự động bù ảnh khác.

Để GFL dùng lịch thật, **đóng gói chính xác những ảnh được B1 chấp nhận** thành bộ dữ liệu `syn/B2`:

```bash
# Chỉ chạy được nếu B1 trước đó có cờ --allow-pseudo và có ảnh đạt điều kiện.
python scripts/tv2_prepare_training_set.py \
  --b1-dir /kaggle/working/tv2/B1 \
  --source-images /kaggle/working/syn/R1/images \
  --out /kaggle/working/syn/B2
```

Công cụ kiểm tra `image_id` của tập ảnh chấp nhận phải khớp danh sách đủ điều kiện và tạo liên kết thư mục ảnh thay vì sao chép. Ảnh không tồn tại hoặc các mục còn cần rà soát sẽ làm chương trình báo lỗi. Nếu đã chạy một lần, phải chọn thư mục đầu ra mới thay vì ghi đè.

Sau đó cung cấp đúng một tập ảnh thật `train_fit`, một tập ảnh sinh đã chọn (COCO) và đường dẫn `schedule.json`:

```bash
python -m kaggle.runner --stages train --run-name TV2_B2_full \
  --train-split train_fit --synthetic B2 \
  --max-iters 9708 --batch 4 --gpus 2 --workers 2 \
  --tv2-schedule /kaggle/working/tv2/B2/full/schedule.json \
  --seed 2026 --load-from ''
```

**Điều kiện cần trước khi chạy lệnh trên:**

- Môi trường GFL/MMDetection và dữ liệu TRAIN-FIT, VAL đã chuẩn bị theo `kaggle/runner.py`.
- Bộ ảnh sinh B2 tại `/kaggle/working/syn/B2/instances.json`, `images/`; `instances.json` phải đúng ảnh và ID trong lịch.
- `--load-from ''` là ví dụ giữ khởi tạo từ cấu hình nền. Nếu đối chứng R0/R1 sử dụng trọng số bắt đầu cụ thể, phải thay bằng **chính xác cùng checkpoint khởi tạo**, không tự lấy trọng số mô hình đã học và làm sai điều kiện so sánh.
- `batch_size` của lịch = **số ảnh mỗi GPU × số GPU**; số bước của lịch phải bằng `--max-iters`.
- Bộ lấy mẫu `TV2ScheduleSampler` tính chỉ số từ **dataset thực sau khi MMDetection lọc ảnh**, không suy từ thứ tự COCO thô; nếu ảnh bị lọc/mất, chương trình dừng để kiểm tra.
- Khi có `--tv2-schedule`, Kaggle dùng vòng lặp theo số bước cập nhật (IterBasedTrainLoop) và tắt cơ chế ghép nhóm ảnh theo tỷ lệ khung vì có thể đổi thứ tự lịch.
- **Chưa kiểm thử tích hợp thực sự trên Kaggle T4×2.** Mới có kiểm thử CPU cho cách ánh xạ lịch sang mẫu và kiểm tra cấu hình; chi phí/độ ổn định GPU cần xác minh.

**Cảnh báo:** `sample_weight` từ lịch chưa được áp dụng trực tiếp vào hàm mất mát. Hiện mã B2 thực hiện **lấy mẫu có tính đến chất lượng**, không khẳng định đã có trọng số học ở cấp từng vật thể.

## 4. Thí nghiệm và bằng chứng để nộp

- B1: bảng 4 cách sửa nhãn trên **cùng 100 ảnh** được người rà soát, ca sửa đúng và ca sửa nhầm, tỉ lệ chờ kiểm tra.
- B2: bảng 4 cách trộn trên cùng `max_iters`, toàn bộ số lượt ảnh sinh giống nhau, cùng mô hình khởi tạo; sau đó điền APs/mAP VAL **từ log GFL thật**.
- Xuất `config.py`, `schedule.json`, `audit.json`, `label_decisions.csv`, `train.log`, `metrics.json`, checkpoint/đường dẫn trọng số, Git commit và phần cứng/seed.
- Đưa ca âm tính vào báo cáo thay vì bỏ qua.
- Sau mỗi thí nghiệm, thêm mục mới vào **`PROJECT_NOTES.txt`**, giữ nguyên lịch sử cũ.

**Thứ tự ưu tiên:** (1) sửa CI để kiểm thử TV1+TV2, (2) chạy B1 kiểm tra nguồn/cơ chế trên dữ liệu thật, (3) kiểm tra 100 ảnh, (4) chạy B2 trên GFL, (5) so sánh APs/mAP.
