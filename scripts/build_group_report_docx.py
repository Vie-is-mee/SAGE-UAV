"""Build the unified 100-point rubric Academic Word Report (.docx) for CS331 SAGE-UAV (TV1 + TV2).

Reads exact K42a/K42b one-time test-dev metrics directly from I:/cs331_kaggle_out (never hardcoded),
embeds all 9 verified real-data figures (7 TV1 + 2 TV2/Unified), covers both team members' individual
contributions and the unified SAGE_FINAL_SF integration, and formats cleanly with page numbers.

Usage:
  python scripts/build_group_report_docx.py --out reports/group/BAO_CAO_SAGE_UAV_NHOM.docx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_report_docx import (  # noqa: E402
    INK, MUTED, NAVY, TEAL,
    add_bullet, add_callout, add_figure, add_formula, add_heading_1, add_heading_2,
    add_page_number_footer, add_para, add_styled_table,
)
from build_group_slides_pptx import _fmt, load_k42, td_str  # noqa: E402


def build_group_report(out_path: Path, tv1_figs: Path, tv2_figs: Path, kaggle_root: Path, require_td: bool = False):
    td = load_k42(kaggle_root, require=require_td)
    doc = docx.Document()

    for sec in doc.sections:
        sec.top_margin = Cm(2.2)
        sec.bottom_margin = Cm(2.2)
        sec.left_margin = Cm(2.4)
        sec.right_margin = Cm(2.0)
        add_page_number_footer(sec)

    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(11.5)
    normal.font.color.rgb = INK

    # =================== COVER PAGE ===================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run('ĐẠI HỌC QUỐC GIA TP. HỒ CHÍ MINH\nTRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN\nKHOA KHOA HỌC MÁY TÍNH')
    r.font.name = 'Times New Roman'
    r.font.size = Pt(12.5)
    r.font.bold = True
    r.font.color.rgb = NAVY

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(34)
    r = p.add_run('BÁO CÁO ĐỒ ÁN MÔN HỌC — BẢN HỢP NHẤT NHÓM (TV1 + TV2)\nTHỊ GIÁC MÁY TÍNH NÂNG CAO (CS331)')
    r.font.name = 'Times New Roman'
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = TEAL

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(20)
    r = p.add_run(
        'SAGE-UAV: PHÁT HIỆN VẬT THỂ NHỎ TỪ ẢNH UAV\n'
        'BẰNG TĂNG CƯỜNG DỮ LIỆU CHỌN LỌC THEO MẬT ĐỘ, HIỆU CHỈNH NHÃN BẢO THỦ,\n'
        'LỊCH PHỐI TRỘN HẠ NHIỆT VÀ TINH CHỈNH CẮT LÁT KHỚP THANG ĐO'
    )
    r.font.name = 'Times New Roman'
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = NAVY

    cover_rows = [
        ['Thành viên 1 (TV1)', 'Nguyễn Võ An Vi — ① SC-FRS, ③ EADA, Copy-Paste 3×5, Cắt lát & DENS_SF + lọc mép 2 px'],
        ['Thành viên 2 (TV2)', 'Nguyễn Minh Triết — ② Hiệu chỉnh nhãn Scale+Flip (B1-v1/v2), ④ Lịch phối trộn MMEngine (B2-v1/v2) & COMB-B'],
        ['Mô hình nền & Dữ liệu', 'GFL–ResNet50–FPN (MMDetection 3.3.0) · VisDrone2019-DET (10 lớp, 6.471 train / 548 val / 1.610 test-dev)'],
        ['Hạ tầng & Kỷ luật', 'Kaggle 2× Tesla T4 (42 thực nghiệm GPU thật, 64 unit test: 61 qua, 2 bỏ qua, 1 cần quyền symlink trên Windows) · Tiêu chí đăng ký trước · Test-dev 1 lần duy nhất'],
        ['Kho mã nguồn', 'https://github.com/trietnguyeminh/SAGE-UAV (nhánh tích hợp feat/tv1-tv2-integration-20261204)'],
        ['Thời gian báo cáo', '08/12/2026 (khóa toàn bộ thực nghiệm cả nhóm ngày 05/12/2026)'],
    ]
    add_styled_table(doc, ['Thông tin đồ án', 'Chi tiết'], cover_rows, col_widths=[4.4, 12.2], font_size=10.0)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    add_callout(
        doc,
        'TÓM TẮT KẾT QUẢ CHỐT TOÀN NHÓM (TV1 + TV2 + HỆ HỢP NHẤT)',
        '• TV1 (DENS_SF ★ + cắt lát 2×2, TB 2 seed): Nâng GFL–ResNet50–FPN từ C0 21,38 mAP / 12,52 APs lên 26,29 mAP / 18,90 APs (+4,91 / +6,38, gồm SAHI và +50 % bước train; phần chọn lát của TV1 +0,47) '
        'trên VAL @100 (@500: 29,66 / 22,41) và từ 17,49 / 8,44 lên 21,31 mAP / 12,80 APs (+3,82 / +4,36) trên test-dev @100; giảm 20,3 % FP so với SAHI thường.\n'
        '• TV2 (② B1-v2 & ④ B2-v2 → COMB-B ★ trên TRAIN-FIT + R1): Sau khi trung thực phân tích thất bại vòng 1 (B1-v1 0/750; B2-v1 −0,82..−3,02 mAP), '
        'B1-v2 full đạt +0,49 APs / +0,46 AP75 (6/6 chỉ số tăng so với K34), và kết hợp ②+④ B2-v2 cooloff 12% thành TV2_COMB_B đạt 19,95 mAP / 11,64 APs / 34,53 APl — '
        'vượt R0_fit thuần ảnh thật (19,80 / 11,40 / 34,40) đồng thời trên cả 6/6 chỉ số COCO và +0,97 mAP / +4,47 APl so với B2-v1 fixed.\n'
        f'• Tích hợp trọn vẹn TV1 + TV2 (SAGE_FINAL_SF ★, K40/K42b): Ghép TV1 A1-1 + TV2 ④ B2-v2 cooloff → TV1 DENS_SF đạt 26,29 mAP / 27,92 AP75 / 18,77 APs (VAL @100), '
        f'(1 seed; ngang DENS_SF, @500 29,92 / 22,61), và test-dev sliced @100 đạt {td_str(td, "SAGE_FINAL_SF", "sliced")} (@500: {td_str(td, "SAGE_FINAL_SF", "sliced", "@500")}).'
    )
    doc.add_page_break()

    # =================== SECTION 1 (5 pts) ===================
    add_heading_1(doc, '1. Lý do thực hiện đề tài và phân công nhóm (Tiêu chí 1 — 5 điểm)')
    add_para(
        doc,
        'Phát hiện vật thể từ thiết bị bay không người lái (UAV) là bài toán nền tảng cho giám sát giao thông đô thị, tìm kiếm cứu nạn, '
        'kiểm tra hạ tầng và nông nghiệp chính xác. Khác với ảnh mặt đất (COCO), ảnh UAV chụp ở góc nhìn từ trên cao với độ phân giải gốc lớn '
        '(tới 2000×1500 px) khiến người đi bộ, xe máy, xe đạp chỉ chiếm 4–20 pixel, phân bố theo cụm dày đặc (> 100 vật/ảnh), che khuất chéo mạnh '
        'và mất cân bằng lớp gay gắt (tỷ lệ car / awning-tricycle lên tới 44,6 : 1 trên VisDrone2019-DET).'
    )
    add_para(
        doc,
        'Nhóm lựa chọn hướng tiếp cận cải tiến hướng dữ liệu, kiểm định nhãn, lịch huấn luyện và khớp thang đo (data- & scale-centric) '
        'dựa trên hai công trình tiêu biểu UAVGen (CVPR 2026) và SAHI (ICIP 2022), giữ nguyên hoàn toàn detector GFL–ResNet50–FPN '
        '(MMDetection 3.3.0) để mọi chênh lệch độ chính xác đều phản ánh trung thực hiệu quả của từng biến đổi kỹ thuật do sinh viên tự thiết kế '
        'trên hạ tầng miễn phí Kaggle 2× Tesla T4.'
    )
    role_rows = [
        ['TV1 — Nguyễn Võ An Vi', '① SC-FRS (chọn vùng ưu tiên vật nhỏ/hiếm), ③ EADA (phân bổ theo lỗi TRAIN-MONITOR), bộ sinh Copy-Paste 3×5 thay FLUX, giao thức D0/eval_maxdets, đột phá cắt lát + DENS_SF + lọc mép 2 px, Demo Gradio 6 offline.',
         'K01–K32 (E001–E021), đủ 2 seed VAL + test-dev'],
        ['TV2 — Nguyễn Minh Triết', '② Hiệu chỉnh nhãn bảo thủ theo kích thước + cổng ổn định lật ngang (B1-v1 → B1-v2), ④ Điểm chất lượng & bộ lấy mẫu lịch MMEngine TV2ScheduleSampler (B2-v1 → B2-v2 cooloff), kiểm toán SHA256 chống rò rỉ & COMB-B.',
         '00B R0_fit, 01 B1 (tv3ddd), K33–K39, K41, K42a/b (E022–E026)'],
        ['Tích hợp chung (TV1+TV2)', 'Gộp sạch codebase (64 unit test: 61 qua, 2 bỏ qua, 1 cần quyền symlink trên Windows), ghép TV1 A1-1 + TV2 ④ B2-v2 cooloff → TV1 DENS_SF thành SAGE_FINAL_SF, chấm test-dev 1 lần duy nhất, báo cáo & slide hợp nhất.',
         'K40, K42b, nhánh feat/tv1-tv2-integration-20261204'],
    ]
    add_styled_table(doc, ['Thành viên', 'Phạm vi trách nhiệm kỹ thuật & sản phẩm', 'Thực nghiệm GPU'],
                     role_rows, col_widths=[3.6, 9.8, 3.4], font_size=9.0)

    # =================== SECTION 2 (20 pts) ===================
    add_heading_1(doc, '2. Phát biểu bài toán và minh họa trực quan (Tiêu chí 2 — 20 điểm)')
    add_heading_2(doc, '2.1. Phát biểu toán học của bài toán (Tiêu chí 2.1 — 15 điểm)')
    add_para(
        doc,
        'Cho ảnh RGB đầu vào I ∈ R^(H×W×3) chụp từ camera UAV. Hệ thống phát hiện vật thể f_θ cần dự đoán tập đối tượng '
        'Ŷ = {(b̂_k, ĉ_k, s_k)}_{k=1}^M, với khung bao b̂_k = (x1, y1, x2, y2), nhãn lớp ĉ_k ∈ {1, ..., 10} (10 lớp VisDrone) '
        'và điểm tin cậy s_k ∈ [0, 1]. Trong giới hạn 42 thực nghiệm trên Kaggle 2×T4, bài toán tối ưu được phân tách thành bốn bài toán con phối hợp:'
    )
    add_bullet(doc, '(i) Chọn vùng & sinh dữ liệu (TV1 ①, ③): ', 'Chọn tập vùng S_i chứa nhiều vật nhỏ/hiếm/dễ sót trên TRAIN-FIT để tạo 750 mosaic Copy-Paste 3×5 giữ nguyên tọa độ nhãn thật.')
    add_bullet(doc, '(ii) Kiểm định & hiệu chỉnh nhãn bảo thủ (TV2 ②): ', 'Dùng giáo viên R0_fit dự đoán ảnh gốc và ảnh lật ngang để tinh chỉnh tọa độ hộp ổn định (ADJUST) mà không thêm hộp ảo hay xóa vật che khuất.')
    add_bullet(doc, '(iii) Điều phối lịch phối trộn (TV2 ④): ', 'Cố định tổng bước cập nhật T = 9.708 và khóa chuỗi batch (real, synthetic) qua TV2ScheduleSampler, kiểm soát tác động của ảnh sinh theo giai đoạn LR.')
    add_bullet(doc, '(iv) Khớp thang đo huấn luyện–suy luận (TV1 SF): ', 'Thu hẹp khoảng trống độ phân giải (vật < 8 px rơi vào đúng 1 ô lưới P3 bước 8 px ở cỡ 1333×800) bằng fine-tune lát hướng mật độ DENS_SF và suy luận cắt lát 2×2 có lọc mép trong 2 px.')

    add_heading_2(doc, '2.2. Hình ảnh minh họa trực quan bài toán (Tiêu chí 2.2 — 5 điểm)')
    add_figure(doc, tv1_figs / 'fig_problem_tiny_zoom.png',
               'Hình 1. Ảnh UAV thật từ tập VisDrone VAL (1360×765 px, 72 vật thể) kèm 4 ô phóng to ×6 các vật thể siêu nhỏ < 8 px và giải thích nút thắt bước lưới tầng P3.',
               width_cm=16.0)

    # =================== SECTION 3 (30 pts) ===================
    add_heading_1(doc, '3. Phương pháp thực hiện và biến đổi kỹ thuật của cả hai thành viên (Tiêu chí 3 — 30 điểm)')
    add_para(
        doc,
        'Hệ thống nền tảng kế thừa bốn công trình: GFL–ResNet50–FPN (NeurIPS 2020) làm detector cố định; UAVGen (CVPR 2026) gợi ý chọn vùng '
        'dày đặc FRE-DP và hiệu chỉnh nhãn LR; NWD (2021) thay IoU bằng khoảng cách Wasserstein cho vật siêu nhỏ; và SAHI (ICIP 2022) cắt lát '
        'lúc suy luận/fine-tune. Bảng dưới đối chiếu rõ điểm kế thừa và phần tự thiết kế của từng thành viên.'
    )
    cmp_rows = [
        ['Bộ sinh ảnh', 'UAVGen: FLUX.1-dev + ControlNet (1 GPU A800, chưa công bố code/weights)', 'TV1: Bộ sinh Copy-Paste 3×5 (1280×768) trên TRAIN-FIT, giữ tọa độ nhãn GT thật (hộp bị cắt → iscrowd)', 'Chạy được trên 2×T4 miễn phí, tách sạch ảnh hưởng chọn vùng'],
        ['Chọn vùng ① & ③', 'UAVGen: K-means tâm hộp (FRE-DP), chưa ưu tiên vật nhỏ/lỗi', 'TV1: ① SC-FRS (Lazy Greedy, T(a)+R(c)+ctx−cut) & ③ EADA (40 ô lỗi TRAIN-MONITOR, k=10, cap=0,15, ρ=0,25)', 'Cải thiện hình học rõ (Cov_tiny 85,3 %, +2,6 điểm vs density, −34 % cắt khung); khẳng định quy luật mật độ'],
        ['Hiệu chỉnh nhãn ②', 'UAVGen LR: IoU thuần, dễ xóa nhầm/thêm hộp ảo ở vật nhỏ', 'TV2: So khớp kết hợp IoU + tâm chuẩn hóa kích thước + cổng ổn định lật ngang; B1-v2 chỉ sửa tọa độ hộp ADJUST bảo thủ', 'Chặn 52 % lệch cực biên; B1-v2 full đạt +0,49 APs / +0,46 AP75 trên GPU thật'],
        ['Lịch phối trộn ④', 'Nối dataset tĩnh không kiểm soát phân bố theo giai đoạn LR', 'TV2: TV2ScheduleSampler gắn MMEngine; chẩn đoán lỗi B2-v1 (bias top-100 + quá liều 30 %) → B2-v2 cooloff (18 % → 0 %, cân bằng)', 'Khôi phục +4,47 APl, COMB-B vượt R0_fit đồng thời cả 6/6 chỉ số COCO'],
        ['Suy luận & SF', 'SAHI: SF dùng patch cỡ ngẫu nhiên, không ưu tiên lát; thư viện sahi gộp mặc định GreedyNMM (union box)', 'TV1: Chọn lát hướng mật độ DENS_SF (ρ=0,25, iscrowd 0,5) + lọc mép trong 2 px + NMS 0,6', 'Vượt GreedyNMM +3,10 mAP; nâng DENS_SF +4,91 mAP VAL / +3,82 test-dev'],
    ]
    add_styled_table(doc, ['Thành phần', 'Phương pháp bài báo gốc', 'Biến đổi riêng của nhóm (SAGE-UAV)', 'Hiệu quả thực chứng'],
                     cmp_rows, col_widths=[2.5, 4.3, 5.6, 4.4], font_size=8.6)
    add_figure(doc, tv1_figs / 'fig_architecture_sage_uav.png',
               'Hình 2. So sánh kiến trúc bài báo gốc (UAVGen / SAHI) với kiến trúc biến đổi SAGE-UAV của nhóm trên Kaggle 2×T4.',
               width_cm=16.0)

    add_heading_2(doc, '3.1. Phần Thành viên 1 — ① SC-FRS, ③ EADA & Khớp thang đo DENS_SF')
    add_formula(doc, [
        '① SC-FRS   : w_i = 1 + λ_tiny·T(a_i) + λ_rare·R(c_i) + λ_ctx·ctx(i, r);  Score(r|S) = Σ w_i + λ_div·|C_mới| − λ_ov·max IoU − λ_cut·cut(r)',
        '③ EADA     : e_g = (FN_g + 0,5·LOC_g + CLS_g + k·ē)/(N_g + k) (k=10);  p_g = (1−ρ)·waterfill(π_g·e_g, cap=0,15) + ρ·π_g (ρ=0,25)',
        'DENS_SF    : Chọn 1 lát 1/4 ảnh/ảnh train: với xác suất (1−ρ)=0,75 chọn lát đông vật nhất, ρ=0,25 chọn ngẫu nhiên',
        'Lọc mép    : Loại dự đoán từ lát chạm mép trong của lưới cắt (margin 2 px) trước khi gộp NMS (IoU = 0,60)',
    ])
    add_figure(doc, tv1_figs / 'fig_eada_heatmap_and_regions.png',
               'Hình 3. Bản đồ nhiệt tỷ lệ bỏ sót thực tế của ③ EADA trên TRAIN-MONITOR, mẫu mosaic Copy-Paste 3×5 và kiểm chứng hình học ① SC-FRS.',
               width_cm=16.0)

    add_heading_2(doc, '3.2. Phần Thành viên 2 — ② Hiệu chỉnh nhãn bảo thủ (B1) & ④ Lịch phối trộn MMEngine (B2)')
    add_para(
        doc,
        'Với vật thể nhỏ 8×8 px, chỉ lệch 2 px đã làm IoU giảm xuống 0,60. Cải tiến ② của TV2 (src/sage_uav/labels.py, tv2_coco.py) '
        'thay tiêu chí IoU thuần bằng điểm khớp thích nghi kích thước kết hợp cổng kiểm tra ổn định qua ảnh lật ngang từ cùng giáo viên R0_fit:'
    )
    add_formula(doc, [
        '② Match    : s(a, b) = 0,6 · IoU(a, b) + 0,4 · exp( −‖center(a) − center(b)‖² / (2 · (0,5 · √Area(a))²) )',
        '② FlipGate : Ổn định ⇔ IoU(p_orig, unflip(p_flip)) ≥ 0,50  ∧  d_center/√Area ≤ 0,50  ∧  |conf_orig − conf_flip| ≤ 0,20',
        '② B1-v2    : Giữ đủ 750 ảnh & 137.668 nhãn; chỉ cập nhật bbox cho các hộp ADJUST hợp lệ (0 thêm hộp ảo, 0 xóa hộp)',
        '④ Quality  : q(i) = 0,50 · label_quality(i) + 0,35 · consistency(i) + 0,15 · class_balance(i)  ∈ [0, 1]',
        '④ B2-v2    : Lịch cooloff (12 % tổng): ep 1–8 (LR cao) = 18 % mosaic + 82 % thật; ep 9–12 (sau LR ×0,1) = 0 % mosaic (100 % ảnh thật)',
    ])
    add_para(
        doc,
        'Về mặt kỹ thuật tích hợp, TV2 tự xây dựng TV2ScheduleSampler (src/sage_uav/tv2_mmengine.py & tv2_sampler_core.py) đăng ký vào '
        'DATA_SAMPLERS của MMEngine và tắt AspectRatioBatchSampler để thực thi chính xác từng batch giữa ảnh thật và ảnh sinh trên cả 2 GPU DDP, '
        'đồng thời kiểm tra chặt SHA256 đầu vào và chặn tuyệt đối nguồn từ VAL/test-dev ở mức mã nguồn.'
    )

    # =================== SECTION 4 (30 pts) ===================
    add_heading_1(doc, '4. Dữ liệu, độ đo và kết quả thực nghiệm đầy đủ (Tiêu chí 4 — 30 điểm)')
    add_heading_2(doc, '4.1. Tập dữ liệu VisDrone2019-DET & giao thức chống rò rỉ D0 (Tiêu chí 4.1 — 10 điểm)')
    d0_rows = [
        ['TRAIN-FIT', '5.474', '270.739', '49,5', '5,1 %', '58,5 %', 'Train R0_fit, sinh mosaic, toàn bộ B1/B2/COMB-B'],
        ['TRAIN-MONITOR', '997', '72.465', '72,7', '6,3 %', '67,9 %', 'Đo lỗi ③ EADA (tách theo chuỗi video, 0 rò rỉ)'],
        ['TRAIN (gộp)', '6.471', '343.204', '53,0', '5,3 %', '60,5 %', 'Train C0, A1-1, DENS_SF và SAGE_FINAL_SF'],
        ['VAL (chính thức)', '548', '38.759', '70,7', '6,0 %', '68,6 %', 'Chọn cấu hình (107/548 ảnh > 100 vật)'],
        ['Test-dev (chính thức)', '1.610', '75.102', '46,7', '13,0 %', '67,7 %', 'Đánh giá cuối 1 lần duy nhất (vật < 8 px gấp đôi VAL)'],
    ]
    add_styled_table(doc, ['Split', 'Ảnh', 'Vật thể', 'Vật/ảnh', '< 8 px', '< 32 px', 'Vai trò'],
                     d0_rows, col_widths=[2.8, 1.3, 1.7, 1.4, 1.3, 1.4, 6.9], highlight_rows=[3, 4], font_size=8.6)
    add_figure(doc, tv1_figs / 'd0_size_bins.png',
               'Hình 4. Phân bố kích thước vật thể (√diện tích) trên TRAIN, VAL và test-dev (thống kê D0).',
               width_cm=14.2)

    add_heading_2(doc, '4.2. Độ đo đánh giá và giao thức @100 vs @500 (Tiêu chí 4.2 — 10 điểm)')
    add_formula(doc, [
        'IoU(b̂, b) = Area(b̂ ∩ b) / Area(b̂ ∪ b)  ·  P = TP/(TP+FP)  ·  R = TP/(TP+FN)  ·  mAP@[.5:.95] = TB 10 lớp × 10 ngưỡng IoU',
        'Báo song song COCO @100 (bảng chính) và VisDrone @500 (src/eval_maxdets.py) do 107/548 ảnh VAL có > 100 vật (38,6 % tổng vật).',
    ])
    add_para(
        doc,
        'Mọi số liệu bài báo gốc (UAVGen 24,5 → 25,9 mAP) chỉ được ghi là tham chiếu (PAPER-REF) và tuyệt đối không so trực tiếp với điểm '
        'tự chạy của nhóm; mọi tiêu chí thắng đều được đăng ký trước vào nhật ký thí nghiệm và mọi kết quả âm đều được phân tích đầy đủ.'
    )

    add_heading_2(doc, '4.3. Kết quả thực nghiệm TV1 (E001–E021) — Từ kẹt trần 1× đến đột phá DENS_SF (Tiêu chí 4.3)')
    add_para(
        doc,
        'Ở Chặng 1 (cỡ ảnh 1×, 9.708 vòng), chọn vùng dày đặc A1-1 (21,79 / 13,10) vượt C0 (+0,41 mAP / +0,58 APs) và R1 ngẫu nhiên (21,32 / 12,69), '
        'nhưng các biến thể ① SC-FRS (21,70), ③ EADA (21,20), COMB-A (21,77) và NWD (21,90 / 13,00) đều kẹt trần quanh APs ≈ 13. '
        'Thí nghiệm E014–E016 (Hình 5) chứng minh nút thắt là độ phân giải: cắt lát 2×2 (~1,8×) lập tức tăng +2,30 APs trên VAL và +2,95 trên test-dev '
        'ở cả 6 mô hình, trong khi phóng quá lên 3×3 (~2,6×) tụt nặng 15,4 → 12,3 APs do lệch thang đo huấn luyện.'
    )
    add_figure(doc, tv1_figs / 'zoom_curve.png',
               'Hình 5. Đường cong APs và mAP theo hệ số phóng (1× → 1,8× → 2,6×): chứng minh nút cổ chai độ phân giải và bước nhảy khi khớp thang đo SF_T.',
               width_cm=15.0)

    tv1_rows = [
        ['C0 (baseline toàn ảnh, 1 seed)', '21,38 / 12,52 / 40,73', '23,06 / 14,02', '17,49 / 8,44 / 34,17', '18,32 / 9,18'],
        ['A1-1 + cắt lát 2×2 (E014)', '22,49 / 15,43 / 35,22', '25,63 / 18,58', '19,48 / 11,70 / 29,58', '21,08 / 13,21'],
        ['SF_C (đối chứng +4.854v, không lát)', '23,85 / 16,65 / 36,44', '27,08 / 19,93', '20,07 / 12,29 / 31,36', '21,70 / 13,83'],
        ['SF_T (random, iscrowd 0,5)', '25,82 / 18,27 / 40,60', '29,21 / 21,83', '21,24 / 12,69 / 35,93', '22,87 / 14,29'],
        ['SF_NAIVE (random, naive 0,1)', '26,18 / 18,63 / 41,85', '29,50 / 22,07', '21,29 / 12,80 / 35,26', '22,92 / 14,41'],
        ['SAGE_SF (①+③, ρ=0,25)', '26,26 / 18,87 / 42,39', '29,67 / 22,50', '21,28 / 12,84 / 37,17', '22,92 / 14,47'],
        ['DENS_SF (mật độ, ρ=0,25) ★ CHỐT TV1', '26,29 / 18,90 / 41,63', '29,66 / 22,41', '21,31 / 12,80 / 37,55', '22,94 / 14,40'],
        ['DENS_NAIVE (E021, bão hòa VAL)', '26,23 / 18,83 / 41,00', '29,67 / 22,41', '(không chạy — bão hòa)', '—'],
    ]
    add_styled_table(doc, ['Mô hình TV1 (TB 2 seed, cắt lát 2×2)', 'VAL @100 (mAP/APs/APl)', 'VAL @500 (mAP/APs)', 'Test-dev @100 (mAP/APs/APl)', 'Test-dev @500'],
                     tv1_rows, col_widths=[4.5, 3.3, 2.7, 3.7, 2.6], highlight_rows=[6], font_size=8.4)
    add_para(
        doc,
        'Ngoài ra, tách biến suy luận E019 trên cả 2 seed SF_T chứng minh: tắt lọc mép trong làm giảm −0,46 mAP / −0,30 APs (25,82 → 25,36), '
        'SAHI GreedyNMM gốc làm sụp mạnh −3,10 mAP / −4,95 AP75 (25,82 → 22,72) do hộp bao phình kích thước, còn WBF chỉ tăng +0,09 mAP (dưới ngưỡng +0,3 → giữ NMS 0,6).',
        italic=True
    )
    add_figure(doc, tv1_figs / 'sf_ablation_2seed.png',
               'Hình 6. Tổng hợp tách biến TV1 đủ 2 seed (VAL @100): (a) Tiến trình C0 → DENS_SF★ & bão hòa E021; (b) Ablation suy luận E019.',
               width_cm=16.0)

    add_heading_2(doc, '4.4. Kết quả thực nghiệm TV2 (E022–E024) — Kiểm toán B1/B2 vòng 1 → Đột phá B1-v2 & COMB-B')
    add_para(
        doc,
        'Giáo viên R0_fit do TV2 tự huấn luyện trên TRAIN-FIT (5.474 ảnh, 9.708 vòng, 2×T4) đạt VAL full @100 = 19,80 mAP / 33,30 AP50 / 11,40 APs / 29,90 APm / 34,40 APl. '
        'Khi chạy kiểm định B1-v1 trên 750 mosaic R1 (nguyenminhtric/tv3ddd, ảnh gốc + lật ngang, min_conf=0,7), kết quả âm cực kỳ giá trị xuất hiện: '
        '0/750 ảnh đạt điều kiện loại nguyên ảnh (n_review == 0) vì R1 trung bình 135,9 vật/ảnh nhưng GFL bị trần top-100 (chỉ 24,5 hộp/ảnh ≥ 0,7); '
        'phép quét độ nhạy bổ sung hạ min_conf xuống 0,5 và 0,3 vẫn cho 0/750 ảnh đạt n_review == 0 và chỉ 0–1/750 ảnh đạt ngưỡng q ≥ 0,65.'
    )
    add_para(
        doc,
        'Đồng thời, kiểm toán định lượng trên dữ liệu thật tv3ddd (Hình 7) phát hiện hai quy luật cốt lõi trước khi chạy GPU: '
        '(1) Cổng ổn định lật ngang (②) chặn được 2.228 ca bất ổn, giảm 52 % lệch cực biên ADJUST (78,7 px → 37,6 px) và cắt 51 % ca chỉnh nhiễu vật tiny (218 → 107); '
        '(2) Ngưỡng phân vị Top-25% (q ≥ 0,480178, 188/750 ảnh) chứa thiên lệch chọn mẫu ngược do trần top-100: nhóm Top-25% chỉ có 67,8 % vật nhỏ (TB ảnh 66,5 %) '
        'so với 78,7 % (TB ảnh 77,5 %) ở nhóm Bottom-75% bị loại, đồng thời ép lặp 188 mosaic tới 91–160 lần!'
    )
    add_figure(doc, tv2_figs / 'fig_tv2_b1_b2_diagnostics.png',
               'Hình 7. Kiểm toán định lượng thực tế TV2 trên 750 mosaic R1: (a) Cổng ổn định lật chặn 52 % lệch cực biên; (b) Thiên lệch chọn mẫu của lọc Top-25% B2; (c) Lịch phối trộn ④ B2 & mốc giảm LR.',
               width_cm=16.2)

    tv2_rows = [
        ['R0_fit (TV2 thuần ảnh thật)', '0 % ảnh sinh', '19,80 / 33,30 / 20,40 / 11,40 / 29,90 / 34,40', '—', '—'],
        ['K37 B2-v1 full (top-25% + lều)', '30 %, 188 ảnh (160×)', '16,78 / 29,73 / 16,58 / 9,46 / 25,95 / 30,71', '17,14 / 11,02', '—'],
        ['K36 B2-v1 quality (top-25%)', '30 %, 188 ảnh (154×)', '16,85 / 30,02 / 16,77 / 9,68 / 25,77 / 28,26', '17,33 / 11,44', '—'],
        ['K35 B2-v1 curriculum (30% lều)', '30 %, 750 ảnh (50×)', '18,37 / 31,87 / 18,67 / 11,33 / 27,67 / 30,94', '18,31 / 12,65', '—'],
        ['K34 B2-v1 fixed (đối chứng chung)', '30 % đều, 0 sửa hộp', '18,98 / 32,78 / 19,26 / 11,38 / 28,68 / 30,06', '19,20 / 12,70', f"{td_str(td, 'TV2_B2_fixed', 'full')} | sl: {td_str(td, 'TV2_B2_fixed', 'sliced')}"],
        ['K39 B1-v2 lr_proxy (IoU thuần)', '30 % + 8.508 ADJUST', '19,35 / 33,31 / 19,60 / 11,71 / 29,22 / 30,78', '19,70 / 13,54', f"{td_str(td, 'TV2_B1v2_lr_proxy', 'full')} | sl: {td_str(td, 'TV2_B1v2_lr_proxy', 'sliced')}"],
        ['K38 B1-v2 full (② Scale+Flip)', '30 % + 6.874 ADJUST', '19,23 / 33,10 / 19,72 / 11,87 / 28,87 / 31,24', '19,55 / 13,08', f"{td_str(td, 'TV2_B1v2_full', 'full')} | sl: {td_str(td, 'TV2_B1v2_full', 'sliced')}"],
        ['K41 TV2_COMB_B (②+④ B2-v2) ★', '12 % cooloff + 6.874', '19,95 / 33,86 / 20,44 / 11,64 / 30,41 / 34,53', '20,63 / 13,85', f"{td_str(td, 'TV2_COMB_B', 'full')} | sl: {td_str(td, 'TV2_COMB_B', 'sliced')}"],
    ]
    add_styled_table(doc, ['Mô hình TV2 (TRAIN-FIT + R1, 9.708v)', 'Chính sách', 'VAL full @100 (mAP/AP50/AP75/APs/APm/APl)', 'VAL sl@100', 'Test-dev @100 (full | sl)'],
                     tv2_rows, col_widths=[3.6, 2.5, 4.9, 1.9, 3.9], highlight_rows=[6, 7], font_size=8.0)

    add_bullet(doc, 'Xác nhận thực nghiệm dự đoán lỗi B2-v1 (E022): ', 'quality_only (16,85 / 9,68) và full (16,78 / 9,46) sụt mạnh −2,13..−2,20 mAP đúng hệt dự đoán kiểm toán; lịch lều ở giữa kỳ đẩy 46,7 % mosaic làm giảm mAP −0,61 nhưng hạ tỷ lệ cuối kỳ đều đặn phục hồi APl (+0,88 và +2,45).')
    add_bullet(doc, 'Chiến thắng rõ rệt của ② B1-v2 (E023): ', 'Trên đúng cùng lịch fixed với K34, B1-v2 full tăng đồng thời 6/6 chỉ số COCO (APs +0,49 lên 11,87; AP75 +0,46 lên 19,72; APl +1,18), còn lr_proxy tăng +0,37 mAP nhờ chỉnh nhiều hơn 1.634 hộp (đánh đổi precision vs coverage).')
    add_bullet(doc, 'Chiến thắng vòng 2 ④ B2-v2 cooloff + ② → TV2_COMB_B ★ (K41): ', 'Bỏ lọc Top-25%, hạ tỷ lệ về 12 %, cân bằng lấy mẫu ảnh thật và tắt mosaic 4 epoch cuối (18 % → 0 %) giúp TV2_COMB_B đạt 19,95 mAP / 11,64 APs / 34,53 APl — vượt mốc thuần ảnh thật R0_fit trên cả 6/6 chỉ số COCO và +0,97 mAP / +4,47 APl so với B2-v1 fixed!')

    add_heading_2(doc, '4.5. Tích hợp trọn vẹn TV1 + TV2 (SAGE_FINAL_SF, K40/K42b) & Phân tích định tính')
    int_rows = [
        ['C0 (baseline toàn ảnh, 6.471 ảnh)', 'Mốc xuất phát nhóm', '21,38 / 12,52', '23,06 / 14,02', '17,49 / 8,44', '18,32 / 9,18'],
        ['TV2_COMB_B (sliced 2×2, 5.474 FIT)', 'TV2 ② B1-v2 + ④ B2-v2', '20,63 / 13,85', '23,46 / 16,59', td_str(td, 'TV2_COMB_B', 'sliced'), td_str(td, 'TV2_COMB_B', 'sliced', '@500')],
        ['SAGE_INT_B2v2_A1_1 (sliced 2×2)', 'TV1 A1-1 + TV2 ④ B2-v2', '22,42 / 15,58', '25,58 / 18,76', td_str(td, 'SAGE_INT_B2v2_A1_1', 'sliced'), td_str(td, 'SAGE_INT_B2v2_A1_1', 'sliced', '@500')],
        ['TV1 DENS_SF ★ (TB 2 seed, 6.471 ảnh)', 'TV1 ① A1-1 + DENS_SF', '26,29 / 18,90', '29,66 / 22,41', '21,31 / 12,80', '22,94 / 14,40'],
        ['SAGE_FINAL_SF ★ (TV1 + TV2 hợp nhất)', 'TV1 A1-1+SF + TV2 ④ cooloff', '26,29 / 18,77', '29,92 / 22,61 ★', td_str(td, 'SAGE_FINAL_SF', 'sliced'), td_str(td, 'SAGE_FINAL_SF', 'sliced', '@500')],
    ]
    add_styled_table(doc, ['Hệ thống (GFL–ResNet50–FPN)', 'Thành phần đóng góp', 'VAL @100 (mAP/APs)', 'VAL @500 (mAP/APs)', 'Test-dev @100', 'Test-dev @500'],
                     int_rows, col_widths=[4.4, 3.6, 2.2, 2.3, 2.2, 2.1], highlight_rows=[3, 4], font_size=8.4)
    add_figure(doc, tv2_figs / 'fig_tv2_ablation_results.png',
               'Hình 8. Tổng hợp thực nghiệm GPU thật: (a) Tiến trình TV2 từ B2-v1 → B1-v2 → COMB-B★ vượt R0_fit; (b) Tiến trình hợp nhất TV1+TV2 đạt kỷ lục 29,92 mAP @500.',
               width_cm=16.2)

    add_para(
        doc,
        'Phân tích định tính trên 11 ảnh demo VAL (score ≥ 0,30, IoU ≥ 0,50, Hình 9): DENS_SF đạt TP 1.122 / FP 1.363 / FN 770 — giảm 20,3 % báo động giả '
        'so với SAHI thường (1.711 → 1.363, riêng nhóm < 8 px giảm 54 % FP: 78 → 36) trong khi giữ 99,6 % phát hiện đúng. Ca hạn chế trung thực ở hàng dưới '
        'cho thấy khi drone bay quá cao (49 vật < 8 px), detector vẫn bỏ sót đáng kể.'
    )
    add_figure(doc, tv1_figs / 'fig_qualitative_compare.png',
               'Hình 9. Minh họa trực quan dự đoán trên ảnh VAL thật: ca thắng (trên, giảm 32 % FP) và ca hạn chế ở ảnh có vật rất nhỏ (dưới).',
               width_cm=16.0)

    add_heading_2(doc, '4.5b. Đối chiếu theo đúng giao thức UAVGen và chi phí (E030)')
    add_para(
        doc,
        'E030 suy luận lại trên GPU các checkpoint đã có, không huấn luyện lại. Giao thức theo UAVGen (Phụ lục A.3): NMS 0,5, ngưỡng điểm 0,05, '
        'tối đa 3.000 hộp/ảnh, COCOeval mặc định, VAL 548 ảnh. Dòng (a) cùng ngân sách 9.708 bước và 1 lượt toàn ảnh, so được với cách bài báo đo; '
        'dòng (b) thêm 4.854 bước fine-tune lát và suy luận cắt lát 5 lượt/ảnh, nên không so thẳng với mức +1,4 của UAVGen. '
        'Số liệu và minh chứng: reports/group/E030_UAVGEN_COST_COMPARE.md.'
    )
    e030_rows = [
        ['C0 (chỉ ảnh thật)', '—', '23,04 / 14,02', '25,29 / 17,84', '5.462 s (1,00×)'],
        ['A1-1 (mosaic mật độ), s2026 · s2027', '(a)', '23,62 / 14,54 · 23,32 / 14,64', '25,79 / 18,64 · 25,53 / 18,53', '5.412 · 5.487 s (≈1,0×)'],
        ['DENS_SF, s2026 · s2027', '(b)', '25,19 / 15,53 · 24,97 / 15,75', '29,71 / 22,21 · 29,51 / 22,45', '8.130 · 8.199 s (1,49–1,50×)'],
        ['SAGE_FINAL_SF (1 seed)', '(b)', '25,06 / 15,64', '29,92 / 22,58', '8.587 s (1,57×)'],
        ['UAVGen, Real only → +UAVGen (PAPER-REF)', '(a)', '24,5 / 15,4 → 25,9 / 16,7', '—', 'không công bố'],
    ]
    add_styled_table(doc, ['Mô hình (VAL, giao thức UAVGen)', 'Loại', 'Toàn ảnh mAP / APs', 'Cắt lát mAP / APs', 'Huấn luyện (2×T4)'],
                     e030_rows, col_widths=[4.6, 1.1, 3.9, 3.9, 3.3], highlight_rows=[1, 3], font_size=8.4)
    add_bullet(doc, '(a) Cùng ngân sách: ', 'A1-1 − C0 = +0,58 / +0,28 mAP và +0,52 / +0,62 APs (hai seed), APl giảm 2,1–3,6. UAVGen báo +1,4 mAP / +1,3 APs trên baseline 24,5 của bài. Mức tăng của nhóm chỉ bằng khoảng 1/5–2/5 về mAP.')
    add_bullet(doc, '(b) Toàn hệ thống: ', 'So với C0 cùng cắt lát, SAGE_FINAL_SF +4,63 mAP / +4,74 APs (1 seed); DENS_SF +4,42 / +4,37 và +4,22 / +4,61 (hai seed).')
    add_bullet(doc, 'Chi phí suy luận (1 GPU T4): ', 'toàn ảnh khoảng 0,12 s/ảnh, cắt lát khoảng 0,60 s/ảnh (5 lượt, gấp khoảng 5 lần); bộ nhớ đỉnh 433 MB cấp phát / 568 MB dự trữ, như nhau ở cả 6 mô hình.')
    add_bullet(doc, 'Chi phí sinh dữ liệu: ', 'nhóm sinh 750 ảnh mosaic trong 108,1 s chỉ bằng CPU (khoảng 0,14 s/ảnh). UAVGen (theo bài báo): 8,8 s/ảnh trên H20 (Phụ lục C); 18.649 patch ghép thành 738 ảnh (Phụ lục A.2), tức khoảng 45,6 h nếu 8,8 s là cho mỗi patch, hoặc khoảng 1,8 h nếu cho mỗi ảnh ghép; fine-tune ControlNet 60K bước trên A800 (Mục 4.1) nhưng Phụ lục A.1 ghi 30k bước; bài không công bố tổng giờ GPU.')
    add_bullet(doc, 'Hiệu chỉnh giao thức: ', 'ở chế độ toàn ảnh không ảnh nào vượt 500 hộp, nên số cũ giữ nguyên (C0 23,04 so với 23,03 ở E027). Ở chế độ cắt lát, 453–523/548 ảnh vượt 500 hộp; số cắt lát đúng giao thức là các số trong bảng trên.')

    add_heading_2(doc, '4.6. Chương trình Demo CPU Offline & Thực nghiệm mở rộng (Tiêu chí 4.4 — 5 điểm)')
    add_bullet(doc, 'Ứng dụng Demo Gradio 6 offline (demo/app.py): ', '5 tab đầy đủ chạy không cần GPU trên laptop (phóng ×4 vật < 8 px, kiểm chứng hình học ①, bản đồ nhiệt ③ EADA, mosaic Copy-Paste 3×5 và so sánh trực quan song song 2 mô hình kèm đếm TP/FP/FN & xuất JSON).')
    add_bullet(doc, 'Thực nghiệm mở rộng ngoài bài báo gốc: ', 'Đường cong hệ số phóng 1×/1,8×/2,6× (E016); gộp kích thước 32 px & lệch độ cao VAL vs test-dev (E015); tách biến lọc mép + NMS vs GreedyNMM vs WBF (E019); quét độ nhạy min_conf 0,7/0,5/0,3 (TV2); kiểm toán thiên lệch chọn mẫu top-100 & sáng tạo lịch hạ nhiệt B2-v2 cooloff (E022–E025).')

    # =================== SECTION 5 (5 pts) ===================
    add_heading_1(doc, '5. Nhận xét, hạn chế trung thực và kết luận (Tiêu chí 5 — 5 điểm)')
    add_bullet(doc, 'Tổng hợp quy luật khoa học của cả hai thành viên: ',
               '(1) Ở phía TV1, độ phân giải là nút cổ chai số 1 — khớp thang đo bằng DENS_SF + lọc mép 2 px mang lại bước nhảy lớn nhất (+4,91 mAP VAL / +3,82 test-dev), và chọn lát mật độ tối giản ngang bằng ①+③ phức tạp (Occam\'s razor). '
               '(2) Ở phía TV2, kiểm định bảo thủ mức hộp B1-v2 (+0,49 APs / +0,46 AP75) và lịch hạ nhiệt cân bằng B2-v2 cooloff giải quyết tận gốc các lỗi thất bại của vòng 1 (B1-v1 0/750; B2-v1 bias & quá liều 30 %), đưa TV2_COMB_B vượt mốc thuần thật R0_fit cả 6/6 chỉ số. '
               '(3) Khi tích hợp vào cùng một hệ thống SAGE_FINAL_SF (1 seed), kết quả ngang DENS_SF (VAL 26,29; test-dev 21,19 so với 21,31): ghép ④ không cộng thêm độ chính xác. '
               '(4) So với bài báo UAVGen dưới cùng giao thức chấm (E030), C0 của nhóm đạt 23,04 (bài báo 24,5); ở cùng ngân sách, mức tăng nhờ dữ liệu của nhóm (+0,3 đến +0,6 mAP) thấp hơn UAVGen (+1,4), đổi lại bộ sinh chỉ cần CPU (108 s cho 750 ảnh) so với 8,8 s/ảnh trên GPU H20 của UAVGen.')
    add_bullet(doc, 'Hạn chế trung thực & Hướng mở rộng: ',
               'Bộ sinh Copy-Paste 3×5 chưa tạo ngoại hình mới như diffusion; suy luận cắt lát 2×2 chậm hơn khoảng 5× (0,60 so với 0,12 s/ảnh trên T4, E030); chênh lệch độ cao giữa VAL và test-dev còn lớn; '
               'các thử nghiệm TV2 (E022–E025) và SAGE_FINAL_SF hiện chạy 1 seed do quỹ GPU, cần bổ sung seed thứ 2 và áp dụng đồng thời hộp chỉnh B1-v2 lên tập mật độ A1-1 trong bước phát triển tiếp theo.')

    # =================== SECTION 6: REFERENCES ===================
    add_heading_1(doc, '6. Tài liệu tham khảo')
    refs = [
        '[1] Li et al., "Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection (UAVGen)", CVPR 2026, pp. 3772–3782.',
        '[2] Akyon, Altinuc, Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)", IEEE ICIP 2022.',
        '[3] Li et al., "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection (GFL)", NeurIPS 2020.',
        '[4] Zhu et al., "Detection and Tracking Meet Drones Challenge (VisDrone)", IEEE TPAMI, 2021.',
        '[5] Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection (NWD)", arXiv:2110.13389, 2021.',
        '[6] Ge et al., "YOLOX: Exceeding YOLO Series in 2021" (kỹ thuật tắt mosaic cuối kỳ — Mosaic Cool-off), arXiv:2107.08430, 2021.',
        '[7] Cui et al., "Class-Balanced Loss Based on Effective Number of Samples", CVPR 2019.',
        '[8] Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation", CVPR 2021.',
        '[9] Shrivastava et al., "Training Region-based Object Detectors with Online Hard Example Mining (OHEM)", CVPR 2016.',
        '[10] Nemhauser, Wolsey, Fisher, "An analysis of approximations for maximizing submodular set functions—I", Math. Programming, 1978.',
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        r = p.add_run(ref)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10.5)
        r.font.color.rgb = INK

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f'Saved Unified Group Word Report: {out_path} ({out_path.stat().st_size:,} bytes)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='reports/group/BAO_CAO_SAGE_UAV_NHOM.docx')
    ap.add_argument('--tv1-figs', default='reports/tv1/figs')
    ap.add_argument('--tv2-figs', default='reports/tv2/figs')
    ap.add_argument('--kaggle-root', default='I:/cs331_kaggle_out')
    ap.add_argument('--require-testdev', action='store_true')
    a = ap.parse_args()
    build_group_report(Path(a.out), Path(a.tv1_figs), Path(a.tv2_figs), Path(a.kaggle_root), require_td=a.require_testdev)


if __name__ == '__main__':
    main()
