from pathlib import Path
import json
root=Path(__file__).resolve().parents[2]
d=root/'docs/v3'
def read(n):return json.loads((d/(n+'.json')).read_bytes())
def summarize():
    late=read('hr_late')
    pairs=read('hr_soft_pairs')
    assert set(late)=={'soft','diou','ensemble'} and set(pairs)=={'hr_p2','hr_dcn','hr_both_p2'}
    assert all(x['n']==54800 and x['images']==548 for x in [*late.values(),*pairs.values()])
    hr=read('hr_dens')['results']
    rows=[('HR lớn',hr['large/sliced']['metrics']['@100']),('HR hai cỡ, NMS',read('hr_multiscale')['metrics'])]
    for source,key,label in [(late,'diou','HR hai cỡ, DIoU-NMS'),(late,'soft','HR hai cỡ, Soft-NMS'),(late,'ensemble','HR lớn + P2RB, NMS'),(pairs,'hr_p2','HR lớn + P2RB, Soft-NMS'),(pairs,'hr_dcn','HR lớn + DCN, Soft-NMS'),(pairs,'hr_both_p2','HR hai cỡ + P2RB, Soft-NMS')]:
        rows.append((label,source[key]['metrics']))
    lines=['# TV1 · Gộp dự đoán trên VisDrone VAL','',
    'Seed 2026, 548 ảnh, sliced 2×2, tối đa 100 box/ảnh. HR hai cỡ dùng cùng checkpoint HR-DENS ở 1333×800 và 2000×1200. P2RB và DCN dùng cỡ chuẩn. Từng nguồn đã lọc NMS và giới hạn 500 box. Các phép gộp này chỉ thay bước cuối. Không phục hồi được box đã bị loại trong mỗi nguồn.','',
    '| Phương án | AP | AP50 | AP75 | APs | APm | APl | ARs |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,m in rows:
        lines.append('| '+label+' | '+' | '.join(format(m[k],'.2f') for k in ('mAP','AP50','AP75','APs','APm','APl','ARs'))+' |')
    lines.extend(['','[Soft-NMS](https://arxiv.org/abs/1704.04503) Gaussian sigma 0,5 giảm điểm theo độ chồng lấp. [DIoU-NMS](https://arxiv.org/abs/1911.08287) tính thêm khoảng cách tâm, ngưỡng 0,6 giữ như NMS dự án. [TPH-YOLOv5](https://arxiv.org/abs/2108.11539) có thực nghiệm ensemble trên VisDrone. Nhóm thử gộp khác backbone hoặc khác tầng đặc trưng, dùng NMS và Soft-NMS thay cho WBF của tác giả.','',
    'Thời gian hai lượt HR đã đo riêng là 290,9 và 504,5 giây trên Kaggle, chưa tính gộp. Hai nguồn dùng 10 lượt dự đoán mỗi ảnh, ba nguồn dùng 15. Đây là khảo sát trên VAL đã dùng chọn phương án. So sánh cùng đầu vào để tách đóng góp hậu xử lý, không quy toàn bộ chênh lệch với K30 cho kiến trúc. Cần seed độc lập và test-dev sau khi khóa.','',
    'Chạy từ sage-uav trong môi trường e155 theo thứ tự hr_multiscale.py, hr_late.py, soft_pairs.py, late_report.py trong kaggle/v3.'])
    (d/'TV1_LATE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':summarize()
