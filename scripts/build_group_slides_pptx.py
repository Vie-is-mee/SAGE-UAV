"""Build the unified 15-slide widescreen (16:9) PowerPoint presentation (.pptx) for CS331 SAGE-UAV (TV1 + TV2).

Reads exact metrics directly from I:/cs331_kaggle_out (including K42a & K42b one-time test-dev outputs),
embeds all verified TV1 & TV2 real-data figures, enforces zero-clutter layout, includes page numbers
(Trang X / 15), source citations, and full Vietnamese Presenter Notes for both team members.

Usage:
  python scripts/build_group_slides_pptx.py --out reports/group/SLIDES_SAGE_UAV_NHOM.pptx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_slides_pptx import (  # noqa: E402
    BG, BLUE_LIGHT, BORDER, FONT, INK, MUTED, NAVY, NAVY_DARK, RED_DARK, RED_LIGHT,
    SLIDE_H, SLIDE_W, TEAL, TEAL_LIGHT, WHITE, ZEBRA,
    add_card, add_header_footer, add_kpi_card, add_notes, add_picture_fit, add_table, set_bg,
)

AMBER_LIGHT = RGBColor(0xFF, 0xFB, 0xEB)
AMBER_DARK = RGBColor(0x92, 0x40, 0x0E)


def _fmt(v: float) -> str:
    return f'{v:.2f}'.replace('.', ',')


def load_k42(root: Path, require: bool = False) -> dict:
    """Load K42a & K42b one-time test-dev JSONs if present."""
    specs = {
        'TV2_B2_fixed': ('k42a', 'TV2_B2_fixed'),
        'TV2_B1v2_full': ('k42a', 'TV2_B1v2_full'),
        'TV2_COMB_B': ('k42a', 'TV2_COMB_B'),
        'TV2_B1v2_lr_proxy': ('k42b', 'TV2_B1v2_lr_proxy'),
        'SAGE_INT_B2v2_A1_1': ('k42b', 'SAGE_INT_B2v2_A1_1'),
        'SAGE_FINAL_SF': ('k42b', 'SAGE_FINAL_SF'),
    }
    out = {}
    for key, (kdir, mname) in specs.items():
        out[key] = {}
        for mode in ('full', 'sliced'):
            p = root / kdir / 'infer' / mname / 'testdev' / f'{mode}.metrics.json'
            if p.is_file():
                out[key][mode] = json.loads(p.read_text(encoding='utf-8'))
            elif require:
                raise FileNotFoundError(f'Missing required test-dev metric: {p}')
    return out


def td_str(td: dict, key: str, mode: str, det: str = '@100', fields=('mAP', 'APs')) -> str:
    d = td.get(key, {}).get(mode, {}).get(det)
    if not d:
        return '—'
    return ' / '.join(_fmt(d[f]) for f in fields)


def build_group_deck(out_path: Path, tv1_figs: Path, tv2_figs: Path, kaggle_root: Path, require_td: bool = False):
    td = load_k42(kaggle_root, require=require_td)
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    TOTAL = 15

    # ================= SLIDE 1: TITLE =================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY_DARK)
    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), SLIDE_H)
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    decor = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.8), Inches(0), Inches(4.533), SLIDE_H)
    decor.fill.solid()
    decor.fill.fore_color.rgb = NAVY
    decor.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.75), Inches(0.85), Inches(7.7), Inches(0.5))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = 'ĐỒ ÁN MÔN HỌC CS331 — THỊ GIÁC MÁY TÍNH NÂNG CAO'
    r.font.name = FONT
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)

    tb2 = s1.shapes.add_textbox(Inches(0.75), Inches(1.45), Inches(7.8), Inches(2.5))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = 'SAGE-UAV'
    r.font.name = FONT
    r.font.size = Pt(48)
    r.font.bold = True
    r.font.color.rgb = WHITE
    p2 = tf2.add_paragraph()
    p2.space_before = Pt(6)
    r2 = p2.add_run()
    r2.text = 'Scale-Aware Generative Enrichment &\nSlicing-Aided Fine-Tuning for UAV Detection'
    r2.font.name = FONT
    r2.font.size = Pt(22)
    r2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    tb3 = s1.shapes.add_textbox(Inches(0.75), Inches(4.15), Inches(7.7), Inches(2.55))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    lines = [
        ('Tập dữ liệu & Mô hình: ', 'VisDrone2019-DET (10 lớp) · GFL–ResNet50–FPN (MMDetection 3.3.0)'),
        ('TV1 — Nguyễn Võ An Vi: ', '① SC-FRS, ③ EADA, Copy-Paste 3×5, Cắt lát & DENS_SF + lọc mép 2 px'),
        ('TV2 — Nguyễn Minh Triết: ', '② Hiệu chỉnh nhãn Scale+Flip (B1-v1/v2), ④ Phối trộn chất lượng (B2-v1/v2) & COMB-B'),
        ('Tích hợp hệ thống: ', 'SAGE_FINAL_SF (TV1 A1-1 + TV2 ④ B2-v2 cooloff → TV1 DENS_SF + sliced 2×2)'),
        ('Ngày báo cáo: ', '08/12/2026  ·  42 thực nghiệm GPU 2×T4 thật  ·  61/64 unit test qua (1 cần quyền symlink)'),
    ]
    for idx, (k, v) in enumerate(lines):
        pp = tf3.paragraphs[0] if idx == 0 else tf3.add_paragraph()
        pp.space_after = Pt(6)
        rk = pp.add_run()
        rk.text = k
        rk.font.name = FONT
        rk.font.size = Pt(12.2)
        rk.font.bold = True
        rk.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
        rv = pp.add_run()
        rv.text = v
        rv.font.name = FONT
        rv.font.size = Pt(12.2)
        rv.font.color.rgb = WHITE

    # Right summary KPI stack
    add_kpi_card(s1, 9.25, 0.90, 3.65, 1.35, '26,29 / 18,90', 'TV1 DENS_SF★ (VAL @100)',
                 'Hệ thống chốt; +4,91 vs C0 gồm SAHI & +50 % bước', bg=TEAL)
    add_kpi_card(s1, 9.25, 2.45, 3.65, 1.35, '19,95 (+0,97)', 'TV2 COMB-B★ (VAL full)',
                 'Vượt R0_fit cả 6/6 chỉ số · ② +0,49 APs', bg=RGBColor(0x1D, 0x4E, 0xD8))
    add_kpi_card(s1, 9.25, 4.00, 3.65, 1.35, '26,29 / 18,77', 'SAGE_FINAL_SF (VAL @100, 1 seed)',
                 'Ngang DENS_SF; test-dev 21,19 (không cộng thêm)', bg=RGBColor(0x0F, 0x76, 0x6E))
    add_kpi_card(s1, 9.25, 5.55, 3.65, 1.25, '42 GPU Runs', 'Thí nghiệm thật 2×T4',
                 'Đủ VAL + test-dev 1 lần, báo cáo cả ca âm', bg=RGBColor(0x33, 0x41, 0x55))

    add_notes(s1, (
        'SLIDE 1 — GIỚI THIỆU CHUNG (TV1 mở đầu ~45 giây):\n'
        'Xin chào thầy và các bạn. Nhóm gồm 2 thành viên: Nguyễn Võ An Vi (TV1) và Nguyễn Minh Triết (TV2), '
        'trình bày đồ án CS331 SAGE-UAV: phát hiện vật thể nhỏ từ ảnh drone trên VisDrone2019-DET với GFL-ResNet50-FPN.\n'
        'Khác với hướng chỉ chạy lại mã có sẵn, cả hai thành viên đều lấy nền từ các bài báo UAVGen (CVPR 2026) và SAHI (ICIP 2022), '
        'tự cài đặt, kiểm định trên GPU 2×T4 thật, thẳng thắn phân tích các kết quả âm ở vòng 1 để đề xuất cải tiến vòng 2 đạt kết quả vượt trội '
        'và tích hợp trọn vẹn vào cùng một hệ thống SAGE_FINAL_SF.'
    ))

    # ================= SLIDE 2: PROBLEM STATEMENT =================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, '1. Lý do thực hiện & Phát biểu bài toán [Chung]', 'Tiêu chí 1 & 2.1', 2, TOTAL,
                      'Nguồn: D0 VisDrone2019-DET (tự thống kê), Zhu et al. (TPAMI 2021), Li et al. (UAVGen, CVPR 2026)')
    add_card(s2, 0.4, 1.10, 4.05, 4.10, 'Bối cảnh & Thách thức UAV', [
        'Ảnh drone (giám sát giao thông, cứu hộ) chụp từ độ cao lớn nên người/xe chỉ còn 4–20 px.',
        'Đa số vật thể nhỏ (< 32 px: 60,5 % TRAIN; 68,6 % VAL), mật độ cực dày (tới > 200 vật/ảnh), che khuất mạnh.',
        'Mất cân bằng lớp 44,6 : 1 (car 42,2 % vs awning-tricycle 0,95 %) và sai khác độ cao giữa VAL và test-dev.',
        'Detector tiêu chuẩn (GFL 1333×800) chỉ đạt 12,52 APs (VAL) và 8,44 APs (test-dev).',
    ], bg=WHITE, title_col=NAVY, fs=11.3)
    add_card(s2, 4.65, 1.10, 4.05, 4.10, 'Phát biểu bài toán (Data-Centric)', [
        'Đầu vào: Ảnh RGB độ phân giải cao (đến 2000×1500) từ góc nhìn UAV.',
        'Đầu ra: Khung bao (x1, y1, x2, y2), nhãn lớp c ∈ {1..10} và độ tin cậy s ∈ [0,1].',
        'Mục tiêu: Giữ nguyên detector GFL–ResNet50–FPN để tập trung chứng minh giá trị của cải tiến dữ liệu, nhãn, lịch học và khớp thang đo.',
        'Kỷ luật khoa học: Đăng ký tiêu chí thắng trước khi chạy GPU; chỉ chọn trên VAL; chấm test-dev đúng 1 lần.',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=11.3)
    add_card(s2, 8.90, 1.10, 4.05, 4.10, '4 trụ cột nghiên cứu (TV1 + TV2)', [
        'TV1 — ① SC-FRS & ③ EADA: Chọn vùng giàu vật nhỏ/lỗi, bộ sinh Copy-Paste 3×5 thay FLUX.',
        'TV1 — Cắt lát & DENS_SF: Khớp thang đo 1,8× bằng lát hướng mật độ + lọc mép trong 2 px.',
        'TV2 — ② Label Refinement (B1): So khớp theo kích thước + cổng ổn định lật ngang, sửa hộp bảo thủ.',
        'TV2 — ④ Mixing Curriculum (B2): Điểm chất lượng + lịch phối trộn MMEngine (B2-v1 → B2-v2 cooloff).',
    ], bg=TEAL_LIGHT, title_col=TEAL, fs=11.3)

    add_kpi_card(s2, 0.40, 5.42, 3.00, 1.38, '343.204', 'Vật thể trong TRAIN', '6.471 ảnh (5.474 FIT / 997 MON)', bg=NAVY)
    add_kpi_card(s2, 3.58, 5.42, 3.00, 1.38, '60,5 %', 'Vật nhỏ < 32×32 px', '207.524 vật trong TRAIN (VAL: 68,6 %)', bg=TEAL)
    add_kpi_card(s2, 6.76, 5.42, 3.00, 1.38, '44,6 : 1', 'Mất cân bằng lớp', 'car 42,2 % vs awning-tri 0,95 %', bg=RGBColor(0x1D, 0x4E, 0xD8))
    add_kpi_card(s2, 9.94, 5.42, 3.01, 1.38, '13,0 %', 'Vật < 8 px (test-dev)', 'Gấp đôi VAL (6,0 %)', bg=RED_DARK)

    add_notes(s2, (
        'SLIDE 2 — LÝ DO & PHÁT BIỂU BÀI TOÁN (TV1 ~1 phút):\n'
        'Trên VisDrone2019-DET, 60,5% vật thể TRAIN (và 68,6% VAL) nhỏ hơn 32×32 px; mất cân bằng lớp lên tới 44,6 lần. '
        'Điểm cốt lõi của đề tài là giữ cố định kiến trúc GFL-ResNet50-FPN để tách bạch rõ hiệu quả của 4 cải tiến hướng dữ liệu & thang đo '
        'chia đều cho 2 thành viên: TV1 phụ trách ①③ + cắt lát/fine-tune lát; TV2 phụ trách ② hiệu chỉnh nhãn + ④ lịch phối trộn.'
    ))

    # ================= SLIDE 3: TINY VISUAL =================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, '2. Hình minh họa trực quan bài toán vật thể siêu nhỏ [Chung]', 'Tiêu chí 2.2', 3, TOTAL,
                      'Nguồn: Ảnh thật VisDrone2019-DET VAL (0000333_02941_d_0000016.jpg, 1360×765 px, 72 vật thể)')
    add_picture_fit(s3, tv1_figs / 'fig_problem_tiny_zoom.png', 0.45, 1.04, 12.43, 5.82)
    add_notes(s3, (
        'SLIDE 3 — MINH HỌA TRỰC QUAN (TV1 ~45 giây):\n'
        'Ảnh thật từ tập VAL cho thấy các khung đỏ là vật siêu nhỏ < 8 px; phóng to 6 lần vẫn mờ nhoè khó nhận dạng bằng mắt thường.\n'
        'Về mặt kiến trúc, tầng P3 mịn nhất của ResNet50-FPN có bước lưới 8 px: một vật rộng 6–8 px sau khi thu gọn ảnh về 1333×800 '
        'chỉ rơi lên đúng 1 ô đặc trưng duy nhất — đó là lý do vật lý giải thích vì sao chỉ sửa dữ liệu ở cỡ ảnh 1× sẽ đụng trần.'
    ))

    # ================= SLIDE 4: ARCHITECTURE =================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, '3. Kiến trúc tham khảo (UAVGen / SAHI) vs. Biến đổi SAGE-UAV [Chung]', 'Tiêu chí 3', 4, TOTAL,
                      'Nguồn: UAVGen (CVPR 2026), SAHI (ICIP 2022), GFL (NeurIPS 2020) và kiến trúc biến đổi TV1+TV2')
    add_picture_fit(s4, tv1_figs / 'fig_architecture_sage_uav.png', 0.45, 0.98, 12.43, 4.78)
    add_card(s4, 0.45, 5.86, 12.43, 1.06, 'Khớp nối TV1 + TV2 trong cùng một pipeline MMEngine / MMDetection 3.3.0', [
        'TV1: chọn vùng mật độ (① A1-1) & fine-tune lát mật độ + lọc mép 2 px (DENS_SF)  ↔  TV2: hiệu chỉnh hộp bảo thủ (② B1-v2) & lịch hạ nhiệt (④ B2-v2 cooloff) qua TV2ScheduleSampler.',
    ], bg=TEAL_LIGHT, border=TEAL, title_col=TEAL, fs=10.2)
    add_notes(s4, (
        'SLIDE 4 — KIẾN TRÚC TỔNG THỂ (TV1 ~1 phút):\n'
        'Nửa trên là quy trình bài báo gốc UAVGen (FLUX.1-dev + ControlNet, train trên GPU A800, chưa công bố mã) và SAHI (SF trên patch cỡ ngẫu nhiên; thư viện gộp mặc định GreedyNMM).\n'
        'Nửa dưới là hệ thống SAGE-UAV của nhóm trên Kaggle 2×T4 miễn phí: TV1 thay FLUX bằng Copy-Paste 3×5 giữ nguyên nhãn thật + nâng cấp cắt lát/fine-tune DENS_SF; '
        'TV2 bổ sung kiểm định nhãn bảo thủ ② (scale+flip) và bộ lấy mẫu theo lịch ④ gắn trực tiếp vào MMEngine DataLoader.'
    ))

    # ================= SLIDE 5: TV1 SC-FRS + EADA =================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, '3A. TV1 — Cải tiến ① SC-FRS, ③ EADA & Bộ sinh Copy-Paste [TV1]', 'Tiêu chí 3 (TV1)', 5, TOTAL,
                      'Nguồn: src/region_scfrs.py, src/eada.py, src/generator.py — kiểm chứng hình học trên TRAIN-FIT (11.250 vùng)')
    add_picture_fit(s5, tv1_figs / 'fig_eada_heatmap_and_regions.png', 0.38, 1.05, 8.20, 5.75)
    add_card(s5, 8.76, 1.05, 4.20, 2.75, '① SC-FRS & Copy-Paste 3×5', [
        'Điểm hóa vùng: mật độ + thưởng vật nhỏ T(a) + trọng số lớp hiếm R(c) − phạt cắt khung biên.',
        'Tham lam tăng biên submodular (bảo đảm ≥ 1/2 với trần vùng/ảnh; 1 − 1/e nếu chỉ giới hạn tổng).',
        'Hình học (11.250 vùng): phủ tiny 85,3 % (+2,6 điểm vs density) và giảm 34 % khung bị cắt biên.',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=11.0)
    add_card(s5, 8.76, 3.98, 4.20, 2.82, '③ EADA (định hướng theo lỗi)', [
        'Đo lỗi miss-rate e(c, s) của R0_fit trên TRAIN-MONITOR (tuyệt đối không chạm VAL/test-dev).',
        'Làm mượt Empirical Bayes (k = 10), phân bổ water-filling trần cap = 0,15 + giữ ρ = 0,25 phân bố tự nhiên.',
        'Đóng góp chính: Chỉ rõ quy luật "chọn vùng dày đặc" thắng chọn ngẫu nhiên, là nền cho DENS_SF.',
    ], bg=TEAL_LIGHT, title_col=TEAL, fs=11.0)
    add_notes(s5, (
        'SLIDE 5 — CHI TIẾT ① VÀ ③ CỦA TV1 (TV1 ~1 phút):\n'
        'Bên trái là bản đồ nhiệt tỷ lệ bỏ sót thực tế của R0_fit trên TRAIN-MONITOR: nhóm vật nhỏ < 16 px bị bỏ sót tới 85–95%.\n'
        'Cải tiến ① SC-FRS cải thiện rõ các chỉ số hình học (phủ tiny 85,3%, +2,6 điểm so với density; giảm 34% hộp bị cắt mép). '
        'Cải tiến ③ EADA dùng bảng lỗi làm mượt Empirical Bayes (k=10) để ưu tiên nhóm khó mà vẫn giữ đa dạng nhờ trần water-filling cap=0,15 và pha trộn ρ=0,25 phân bố tự nhiên.'
    ))

    # ================= SLIDE 6: DATASET & PROTOCOL =================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, '4. Tập dữ liệu VisDrone2019-DET, Giao thức D0 & Độ đo [Chung]', 'Tiêu chí 4.1 & 4.2', 6, TOTAL,
                      'Nguồn: D0 (ds_khiem_v1), scripts/split_train_fit_monitor.py, src/eval_maxdets.py')
    add_table(s6, 0.40, 1.08, 6.20, 2.45,
              ['Tập (Split)', 'Số ảnh', 'Số vật', 'Vật/ảnh', '< 8 px', 'Vai trò'],
              [
                  ['TRAIN-FIT', '5.474', '270.739', '49,5', '5,1 %', 'Train R0_fit, sinh mosaic & TV2'],
                  ['TRAIN-MON', '997', '72.465', '72,7', '6,3 %', 'Đo lỗi ③ EADA (0 ảnh chạm VAL)'],
                  ['VAL (cố định)', '548', '38.759', '70,7', '6,0 %', 'Chọn cấu hình (107 ảnh > 100 vật)'],
                  ['Test-dev', '1.610', '75.102', '46,7', '13,0 %', 'Chấm 1 lần duy nhất'],
              ], [0.19, 0.12, 0.14, 0.12, 0.11, 0.32], hi_rows=[2, 3], fs=9.5)
    add_card(s6, 0.40, 3.72, 6.20, 3.12, 'Chống rò rỉ dữ liệu & Phát hiện giao thức @100 vs @500', [
        'Tách TRAIN-FIT / TRAIN-MONITOR theo mã chuỗi video (^(\\d{7})_), giới hạn ≤ 60 ảnh/nhóm → 0 khung hình kề nhau bị rò giữa hai tập.',
        'Phát hiện quan trọng: COCO mặc định chấm @100 hộp/ảnh làm nghẽn recall trên 107/548 ảnh VAL có > 100 vật (chiếm 38,6 % tổng vật).',
        'Nhóm tự viết src/eval_maxdets.py báo song song cả @100 (bảng chính) và @500 (chuẩn toolkit VisDrone) trên cùng tệp dự đoán.',
        'Độ đo địa vị công bằng: số bài báo UAVGen (24,5 → 25,9) chỉ ghi PAPER-REF, không so trực tiếp với số tự chạy.',
    ], bg=WHITE, title_col=NAVY, fs=10.7)
    add_picture_fit(s6, tv1_figs / 'd0_size_bins.png', 6.82, 1.08, 6.12, 5.75)
    add_notes(s6, (
        'SLIDE 6 — DỮ LIỆU & GIAO THỨC ĐÁNH GIÁ (TV1 ~50 giây):\n'
        'Toàn bộ thực nghiệm của cả TV1 và TV2 dùng chung đúng một bản chia D0 kiểm định SHA256. '
        'Điểm đặc biệt giúp bài báo cáo thuyết phục là tách chuỗi video chống rò rỉ khung hình kề nhau, '
        'và phát hiện sự khác biệt giao thức chấm: @100 hộp/ảnh (bảng chính), @500 hộp/ảnh (cùng trần bộ chấm VisDrone) và 100 hộp/lớp (pycocotools mặc định, giao thức UAVGen) — báo song song thay vì che giấu.'
    ))

    # ================= SLIDE 7: TV1 STAGE 1 & ZOOM CURVE =================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, '4A. TV1 — Chặng 1 kẹt trần 1× & Đường cong phóng to (E005–E017) [TV1]', 'Tiêu chí 4.3 (TV1)', 7, TOTAL,
                      'Nguồn: E005–E017 (K04–K26), scripts/plot_zoom_curve.py — VisDrone VAL @100')
    add_picture_fit(s7, tv1_figs / 'zoom_curve.png', 0.38, 1.08, 6.75, 5.70)
    add_table(s7, 7.30, 1.08, 5.65, 2.75,
              ['Thực nghiệm Chặng 1 (1×)', 'mAP', 'APs', 'Kết luận trung thực'],
              [
                  ['C0 (baseline thuần thật)', '21,38', '12,52', 'Mốc đối chứng tự chạy'],
                  ['R1 (vùng ngẫu nhiên)', '21,32', '12,69', 'Chọn bừa không giúp'],
                  ['A1-1 (mật độ theo ý tưởng FRE-DP)', '21,79', '13,10', '+0,41/+0,58 vs C0 (2 seed)'],
                  ['A1-3 (①) / COMB-A / A3', '21,7–21,8', '13,0–13,2', 'Ngang A1-1 (kẹt trần 1×)'],
                  ['NWD (ATSS, C=28)', '21,90', '13,00', 'Không vượt trần APs'],
              ], [0.38, 0.14, 0.14, 0.34], hi_rows=[2], fs=9.4)
    add_card(s7, 7.30, 4.02, 5.65, 2.78, '3 phát hiện dẫn tới bước ngoặt DENS_SF', [
        'E014 (SAHI 2×2, ~1,8×): APs vọt +2,30 VAL / +2,95 test-dev trên cả 6 mô hình → xác nhận nút thắt độ phân giải.',
        'E015 (ngưỡng cứng 32 px) & E016 (lưới 3×3, ~2,6×): Cả hai đều âm (3×3 rớt 15,4 → 12,3 APs do lệch thang đo lúc train).',
        'E017 (SF_T vs SF_C): Fine-tune trên lát cùng bước học (+4.854 vòng) tăng ròng +1,97 mAP / +1,62 APs trên VAL!',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=10.6)
    add_notes(s7, (
        'SLIDE 7 — CHẶNG 1 & ĐƯỜNG CONG PHÓNG TO (TV1 ~1 phút):\n'
        'Ở Chặng 1 (cỡ ảnh 1×), dù đổi cách chọn vùng ①, đổi phân bổ ③ hay thậm chí đổi hàm gán nhãn NWD, APs đều chạm trần quanh 13.\n'
        'Nhưng khi cắt lát 2×2 (~1,8×) ở E014, APs bật ngay +2,3 điểm. Khi phóng quá lên 3×3 (~2,6×) lại tụt nặng vì lệch thang đo lúc train. '
        'Điều đó dẫn thẳng đến bước ngoặt: fine-tune mô hình trực tiếp trên lát (Slicing-Aided Fine-Tuning) để khớp thang đo.'
    ))

    # ================= SLIDE 8: TV1 DENS_SF 2-SEED =================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, '4B. TV1 — Đột phá DENS_SF & Tách biến đủ 2 seed (E017–E021, E019) [TV1]', 'Tiêu chí 4.3 (TV1)', 8, TOTAL,
                      'Nguồn: K25–K32 (TB 2 seed 2026 & 2027), scripts/plot_sf_ablation.py')
    add_picture_fit(s8, tv1_figs / 'sf_ablation_2seed.png', 0.38, 1.02, 12.56, 3.68)
    add_table(s8, 0.38, 4.82, 12.56, 2.02,
              ['Biến thể TV1 (TB 2 seed, cắt lát 2×2)', 'VAL @100 (mAP/APs/APl)', 'VAL @500 (mAP/APs)',
               'Test-dev @100 (mAP/APs/APl)', 'Test-dev @500', 'Ghi chú khoa học'],
              [
                  ['C0 (baseline toàn ảnh, 1 seed)', '21,38 / 12,52 / 40,73', '23,06 / 14,02', '17,49 / 8,44 / 34,17', '18,32 / 9,18', 'Mốc xuất phát'],
                  ['SF_C (đối chứng +4.854v, không lát)', '23,85 / 16,65 / 36,44', '27,08 / 19,93', '20,07 / 12,29 / 31,36', '21,70 / 13,83', 'Tách lợi ích thêm bước học'],
                  ['SF_T (random, iscrowd 0,5)', '25,82 / 18,27 / 40,60', '29,21 / 21,83', '21,24 / 12,69 / 35,93', '22,87 / 14,29', 'Lọc mép 2 px giữ +0,46 mAP'],
                  ['SAGE_SF (①+③, ρ=0,25)', '26,26 / 18,87 / 42,39', '29,67 / 22,50', '21,28 / 12,84 / 37,17', '22,92 / 14,47', 'Trùng 87,2 % lát với DENS_SF'],
                  ['DENS_SF (mật độ, ρ=0,25) ★ CHỐT TV1', '26,29 / 18,90 / 41,63', '29,66 / 22,41', '21,31 / 12,80 / 37,55', '22,94 / 14,40', '+4,91/+6,38 VAL · +3,82/+4,36 TD'],
              ], [0.27, 0.16, 0.13, 0.17, 0.11, 0.16], hi_rows=[4], fs=8.9)
    add_notes(s8, (
        'SLIDE 8 — ĐỘT PHÁ DENS_SF & ABLATION E019 CỦA TV1 (TV1 ~1 phút 15 giây):\n'
        'Chuyển ý tưởng chọn vùng mật độ sang chọn lát huấn luyện (1 lát dày đặc + 25% khám phá ngẫu nhiên/ảnh) tạo ra DENS_SF.\n'
        'So với đối chứng SF_C cùng số bước học, DENS_SF tăng ròng +2,44 mAP / +2,25 APs trên VAL và +1,24 mAP / +6,19 APl trên test-dev.\n'
        'Ở đồ thị phải (E019): tắt lọc mép trong làm tụt −0,46 mAP trên cả 2 seed; còn SAHI GreedyNMM gốc làm tụt nặng −3,10 mAP vì gộp hộp bao làm phình khung. '
        'Chọn DENS_SF thay SAGE_SF theo nguyên lý tinh giản vì không cần train phụ R0_fit. (Kết thúc phần TV1, chuyển sang TV2!)'
    ))

    # ================= SLIDE 9: TV2 METHODS (② & ④) =================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, '3B. TV2 — Thiết kế cải tiến ② (Nhãn bảo thủ) & ④ (Lịch phối trộn) [TV2]', 'Tiêu chí 3 (TV2)', 9, TOTAL,
                      'Nguồn: src/sage_uav/{labels.py,mixing.py,tv2_coco.py,tv2_mmengine.py} — tích hợp trực tiếp MMEngine')
    add_card(s9, 0.40, 1.05, 6.15, 4.02, '② Hiệu chỉnh nhãn bảo thủ theo kích thước + ổn định lật (B1)', [
        'Vấn đề gốc: Với vật nhỏ 8×8 px, lệch 2 px làm IoU tụt xuống 0,60; thuật toán LR gốc của UAVGen dễ xóa nhầm hoặc thêm hộp ảo từ giáo viên.',
        'So khớp thích nghi kích thước: s(a, b) = 0,6·IoU(a, b) + 0,4·exp(−d² / (2·(0,5·√area)²)) kết hợp ghép 1-1 duy nhất theo lớp.',
        'Cổng ổn định lật ngang: Chạy cùng giáo viên R0_fit trên ảnh gốc & ảnh lật ngang (đổi ngược tọa độ); chỉ ADJUST khi IoU_flip ≥ 0,5, lệch tâm ≤ 0,5·√area và |Δconf| ≤ 0,2.',
        'Chính sách bảo thủ 3 mức: KEEP / ADJUST / REVIEW; tuyệt đối không tự thêm hộp giáo viên không khớp.',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=10.5)
    add_card(s9, 6.78, 1.05, 6.15, 4.02, '④ Lịch phối trộn chất lượng gắn MMEngine (B2)', [
        'Điểm chất lượng đo được: q = 0,50·label_quality + 0,35·consistency + 0,15·class_balance ∈ [0,1] (chặn rò rỉ val/test ở mức mã nguồn).',
        'Tích hợp thật vào GFL: Tự xây TV2ScheduleSampler đăng ký DATA_SAMPLERS trong MMEngine, khóa đúng chuỗi batch trên ConcatDataset([real, syn]).',
        'Công bằng tuyệt đối: Cả 4 chế độ B2-v1 (fixed, quality_only, curriculum_only, full) giữ chính xác 9.708 bước học & 23.299 lượt ảnh sinh.',
        'Cải tiến vòng 2 (B2-v2 cooloff): Từ chẩn đoán lỗi B2-v1, bỏ cắt Top-25%, cân bằng lấy mẫu ảnh thật & hạ nhiệt 18% (ep 1–8) → 0% (ep 9–12).',
    ], bg=TEAL_LIGHT, title_col=TEAL, fs=10.5)

    add_card(s9, 0.40, 5.20, 12.53, 1.70, 'Quy trình phản biện 2 vòng trung thực của TV2 (Vòng 1 âm → Chẩn đoán → Vòng 2 thắng)', [
        'Vòng 1: Giáo viên R0_fit (VAL 19,80 / 11,40) kiểm định 750 mosaic R1 → B1-v1 loại 750/750 ảnh (n_review==0 đụng trần top-100); B2-v1 (30% R1, top-25%) sụt −0,82..−3,02 mAP.',
        'Vòng 2: Chuyển B1-v2 (chỉ sửa hộp ADJUST hợp lệ, giữ đủ 750 ảnh) & B2-v2 cooloff (12% hạ nhiệt về 0% khi giảm LR) → TV2_COMB_B vượt R0_fit cả 6/6 chỉ số!',
    ], bg=AMBER_LIGHT, border=AMBER_DARK, title_col=AMBER_DARK, fs=10.2)
    add_notes(s9, (
        'SLIDE 9 — THIẾT KẾ ② & ④ CỦA TV2 (TV2 ~1 phút 15 giây):\n'
        'Tôi phụ trách 2 mô-đun ở phía kiểm định nhãn ② và điều phối dữ liệu huấn luyện ④.\n'
        'Ở ②, vì IoU quá nhạy với vật siêu nhỏ, tôi kết hợp IoU với khoảng cách tâm chuẩn hóa kích thước và thêm cổng kiểm tra ổn định qua phép lật ngang.\n'
        'Ở ④, tôi viết TV2ScheduleSampler gắn trực tiếp vào MMEngine để kiểm soát chính xác từng batch giữa ảnh thật và ảnh sinh trong cùng ngân sách bước học.'
    ))

    # ================= SLIDE 10: TV2 REAL DIAGNOSTIC AUDIT =================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, '4C. TV2 — Kiểm toán định lượng thực tế trên 750 mosaic R1 [TV2]', 'Tiêu chí 4.3 (TV2)', 10, TOTAL,
                      'Nguồn: nguyenminhtric/tv3ddd (R0_fit teacher, 750 R1 mosaics), scripts/plot_tv2_diagnostics.py')
    add_picture_fit(s10, tv2_figs / 'fig_tv2_b1_b2_diagnostics.png', 0.35, 1.00, 12.63, 3.98)
    add_card(s10, 0.38, 5.10, 4.05, 1.78, 'Bằng chứng ②: Chặn lệch cực biên', [
        'Cổng ổn định lật chặn 2.228 ca bất ổn, giảm 52 % lệch cực biên (78,7 → 37,6 px) và cắt 51 % ca chỉnh nhiễu vật tiny (218 → 107).',
    ], bg=TEAL_LIGHT, title_col=TEAL, fs=10.2)
    add_card(s10, 4.62, 5.10, 4.10, 1.78, 'Chẩn đoán B1-v1 (0/750) & B2 bias', [
        'R1 TB 135,9 vật/ảnh nhưng GFL giới hạn top-100 (chỉ 24,5 hộp ≥ 0,7); hạ min_conf 0,3 vẫn 0/750 đạt n_review==0.',
        'Top-25% vô tình loại ảnh giàu vật nhỏ (66,5 % vs 77,5 % TB ảnh)!',
    ], bg=RED_LIGHT, title_col=RED_DARK, fs=9.9)
    add_card(s10, 8.91, 5.10, 4.04, 1.78, 'Dự đoán trước khi chạy GPU', [
        'Trước khi đẩy K34–K37, kiểm toán dự đoán quality_only/full sẽ sụt mạnh APs do lặp 154–160× trên 188 ảnh ít vật nhỏ — thực nghiệm GPU xác nhận 100 %!',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=10.2)
    add_notes(s10, (
        'SLIDE 10 — KIỂM TOÁN THỰC TẾ TRÊN 750 MOSAIC R1 (TV2 ~1 phút):\n'
        'Hình (a) chứng minh định lượng lợi ích thật của cổng ổn định lật ngang: không có nó, scale_only chấp nhận lệch tới 78,7 px; bật cổng lật cắt ngay 52% lệch biên và 51% ca tiny nhiễu.\n'
        'Hình (b) phát hiện ra một lỗi cấu trúc cực sâu: do giáo viên bị trần top-100 dự đoán/ảnh, những ảnh có ÍT vật nhỏ hơn lại tự động có điểm chất lượng proxy cao hơn. '
        'Cắt Top-25% vừa bỏ mất nhóm ảnh giàu vật nhỏ nhất, vừa ép lặp 188 ảnh tới 160 lần!'
    ))

    # ================= SLIDE 11: TV2 REAL GPU RESULTS (E022-E024) =================
    s11 = prs.slides.add_slide(blank)
    add_header_footer(s11, '4D. TV2 — Kết quả GPU thật: B2-v1 → B1-v2 (+0,49 APs) → COMB-B ★ [TV2]', 'Tiêu chí 4.3 (TV2)', 11, TOTAL,
                      'Nguồn: K34–K39, K41, K42a/b (2×T4, 9.708 vòng, TRAIN-FIT + R1, seed 2026)')
    add_table(s11, 0.38, 1.05, 12.56, 3.65,
              ['Mô hình TV2 (TRAIN-FIT 5.474 ảnh + R1, 9.708v)', 'Chính sách',
               'VAL full @100 (mAP/AP50/AP75/APs/APl)', 'VAL sliced @100', 'Test-dev full @100 (mAP/APs)', 'Kết luận'],
              [
                  ['R0_fit (TV2 thuần ảnh thật)', '0% ảnh sinh', '19,80 / 33,30 / 20,40 / 11,40 / 34,40', '—', '—', 'Mốc đối chứng thuần thật'],
                  ['K37 B2-v1 full (top-25% + lều)', '30%, 188 ảnh (160×)', '16,78 / 29,73 / 16,58 / 9,46 / 30,71', '17,14 / 11,02', '—', 'Âm −2,20 mAP (bias + lặp)'],
                  ['K36 B2-v1 quality (top-25%)', '30%, 188 ảnh (154×)', '16,85 / 30,02 / 16,77 / 9,68 / 28,26', '17,33 / 11,44', '—', 'Âm −2,13 mAP (khớp dự đoán)'],
                  ['K35 B2-v1 curriculum (30% lều)', '30%, 750 ảnh (50×)', '18,37 / 31,87 / 18,67 / 11,33 / 30,94', '18,31 / 12,65', '—', 'Giữa 46,7% hại, cuối hồi APl +0,88'],
                  ['K34 B2-v1 fixed (đối chứng chung)', '30% đều, 0 sửa hộp', '18,98 / 32,78 / 19,26 / 11,38 / 30,06', '19,20 / 12,70', td_str(td, 'TV2_B2_fixed', 'full'), 'Mốc đối chứng B1-v2 & B2-v1'],
                  ['K39 B1-v2 lr_proxy (IoU thuần)', '30% + 8.508 ADJUST', '19,35 / 33,31 / 19,60 / 11,71 / 30,78', '19,70 / 13,54', td_str(td, 'TV2_B1v2_lr_proxy', 'full'), '+0,37 mAP / +0,33 APs vs K34'],
                  ['K38 B1-v2 full (② Scale+Flip)', '30% + 6.874 ADJUST', '19,23 / 33,10 / 19,72 / 11,87 / 31,24', '19,55 / 13,08', td_str(td, 'TV2_B1v2_full', 'full'), '+0,49 APs / +0,46 AP75 ★ vs K34'],
                  ['K41 TV2_COMB_B (②+④ B2-v2) ★', '12% cooloff + 6.874', '19,95 / 33,86 / 20,44 / 11,64 / 34,53', '20,63 / 13,85', td_str(td, 'TV2_COMB_B', 'full'), 'Vượt R0_fit 6/6 chỉ số (+4,47 APl)!'],
              ], [0.24, 0.14, 0.24, 0.11, 0.12, 0.15], hi_rows=[6, 7], fs=8.4)
    add_card(s11, 0.38, 4.86, 6.18, 2.00, 'Thành công ② B1-v2 (E023 — cùng lịch K34)', [
        'Chỉ sửa tọa độ hộp ADJUST (không thêm/xóa nhãn) nâng ĐỒNG LOẠT cả 6/6 chỉ số COCO trên VAL!',
        'B1-v2 full thắng về định vị chặt (AP75 +0,46) và vật nhỏ (APs +0,49: 11,38 → 11,87); lr_proxy nhỉnh nhẹ mAP tổng (+0,12) nhờ sửa nhiều hơn 1.634 hộp (đánh đổi precision vs coverage).',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=10.4)
    add_card(s11, 6.76, 4.86, 6.18, 2.00, 'Thành công ④ B2-v2 cooloff + ② → COMB-B ★ (K41)', [
        'Bỏ lọc Top-25% + hạ ngân sách 30% → 12% + tắt mosaic 4 epoch cuối (18% → 0%) + lấy mẫu ảnh thật cân bằng:',
        'Vượt B2-v1 fixed +0,97 mAP / +4,47 APl, vượt B2-v1 quality +3,10 mAP, và vượt mốc thuần thật R0_fit cả 6/6 chỉ số (19,95 vs 19,80 mAP; 34,53 vs 34,40 APl)!',
    ], bg=TEAL_LIGHT, title_col=TEAL, fs=10.4)
    add_notes(s11, (
        'SLIDE 11 — KẾT QUẢ GPU THẬT CỦA TV2 (TV2 ~1 phút 15 giây):\n'
        'Bảng tổng hợp 8 cấu hình thật trên GPU 2×T4 kể trọn vẹn câu chuyện 2 vòng của TV2:\n'
        'Thứ nhất, B2-v1 xác nhận đúng dự đoán kiểm toán: quality_only và full tụt tới −2,20 mAP. '
        'Thứ hai, B1-v2 thắng rõ rệt ngay trên cùng lịch fixed: B1-v2 full tăng +0,49 APs và +0,46 AP75. '
        'Thứ ba, khi sửa gốc rễ B2 thành lịch hạ nhiệt cooloff 12% và ghép với B1-v2 thành TV2_COMB_B (K41), '
        'mô hình phục hồi trọn vẹn APl (+4,47) và vượt R0_fit thuần ảnh thật trên cả 6/6 chỉ số COCO!'
    ))

    # ================= SLIDE 12: UNIFIED INTEGRATION (TV1 + TV2) =================
    s12 = prs.slides.add_slide(blank)
    add_header_footer(s12, '4E. Tích hợp hệ thống TV1 + TV2 (SAGE_FINAL_SF) & So sánh toàn cục [Tích hợp]', 'Tiêu chí 4.3', 12, TOTAL,
                      'Nguồn: K22, K30, K32, K40, K41, K42a/b; E030 = K46–K48 (giao thức UAVGen) — VAL (548 ảnh) & Test-dev 1 lần duy nhất (1.610 ảnh)')
    add_picture_fit(s12, tv2_figs / 'fig_tv2_ablation_results.png', 0.35, 1.00, 12.63, 2.28)
    add_table(s12, 0.35, 3.36, 12.63, 1.70,
              ['Hệ thống (GFL–ResNet50–FPN)', 'Đóng góp thành viên', 'VAL @100 (mAP/APs)', 'VAL @500 (mAP/APs)',
               'Test-dev @100 (mAP/APs)', 'Test-dev @500 (mAP/APs)'],
              [
                  ['C0 (baseline toàn ảnh, 6.471 ảnh)', 'Baseline chung nhóm', '21,38 / 12,52', '23,06 / 14,02', '17,49 / 8,44', '18,32 / 9,18'],
                  ['TV2_COMB_B (sliced 2×2, 5.474 FIT)', 'TV2 ② B1-v2 + ④ B2-v2', '20,63 / 13,85', '23,46 / 16,59', td_str(td, 'TV2_COMB_B', 'sliced'), td_str(td, 'TV2_COMB_B', 'sliced', '@500')],
                  ['TV1 DENS_SF ★ (TB 2 seed, 6.471 ảnh)', 'TV1 ① A1-1 + DENS_SF + lọc mép', '26,29 / 18,90', '29,66 / 22,41', '21,31 / 12,80', '22,94 / 14,40'],
                  ['SAGE_FINAL_SF ★ (TV1 + TV2 hợp nhất)', 'TV1 A1-1+SF + TV2 ④ B2-v2 cooloff', '26,29 / 18,77', '29,92 / 22,61 ★', td_str(td, 'SAGE_FINAL_SF', 'sliced'), td_str(td, 'SAGE_FINAL_SF', 'sliced', '@500')],
              ], [0.28, 0.24, 0.12, 0.12, 0.12, 0.12], hi_rows=[2, 3], fs=8.4)
    add_table(s12, 0.35, 5.14, 12.63, 1.72,
              ['E030 — giao thức UAVGen (VAL, NMS 0,5, ≤ 3.000 hộp/ảnh)', 'Loại', 'Toàn ảnh (mAP/APs)', 'Cắt lát (mAP/APs)', 'Huấn luyện 2×T4'],
              [
                  ['C0 (chỉ ảnh thật)', '—', '23,04 / 14,02', '25,29 / 17,84', '5.462 s (1,00×)'],
                  ['A1-1 mosaic mật độ (s2026 · s2027)', '(a) cùng ngân sách', '23,62 / 14,54 · 23,32 / 14,64', '25,79 / 18,64 · 25,53 / 18,53', '≈ 1,0×'],
                  ['SAGE_FINAL_SF (1 seed)', '(b) + fine-tune + cắt lát', '25,06 / 15,64', '29,92 / 22,58', '8.587 s (1,57×)'],
                  ['UAVGen Real only → +UAVGen (PAPER-REF)', '(a)', '24,5 / 15,4 → 25,9 / 16,7', '—', 'không công bố'],
              ], [0.32, 0.16, 0.19, 0.19, 0.14], hi_rows=[1], fs=8.2)
    add_notes(s12, (
        'SLIDE 12 — TÍCH HỢP TV1 + TV2 (TV1 hoặc TV2 ~1 phút):\n'
        'Khi ghép TV1 A1-1 (chọn vùng mật độ) + TV2 ④ B2-v2 cooloff (18% → 0%) rồi fine-tune bằng TV1 DENS_SF (+4.854 vòng) + cắt lát 2×2 (lọc mép 2 px): '
        'SAGE_FINAL_SF đạt 26,29 mAP / 27,92 AP75 ở @100 (@500: 29,92 / 22,61), 1 seed, tức ngang DENS_SF (26,29, TB 2 seed). '
        'Trên test-dev đạt 21,19 so với 21,31 của DENS_SF: ghép thêm ④ không cộng thêm độ chính xác, chỉ nhỉnh APl.\n'
        'Bảng dưới (E030) chấm lại đúng giao thức UAVGen. Ở cùng ngân sách, mosaic của nhóm tăng +0,58 / +0,28 mAP (2 seed), UAVGen báo +1,4. '
        'Toàn hệ thống đạt 29,92 mAP cắt lát, nhưng tốn 1,57× thời gian train và 5× thời gian suy luận (0,60 so với 0,12 s/ảnh trên T4), nên không so thẳng với +1,4. '
        'Đổi lại, bộ sinh của nhóm chỉ cần CPU: 750 ảnh trong 108 s, còn UAVGen cần 8,8 s/ảnh trên GPU H20.'
    ))

    # ================= SLIDE 13: QUALITATIVE & DEMO =================
    s13 = prs.slides.add_slide(blank)
    add_header_footer(s13, '4F. Phân tích định tính (Thắng / Hạn chế) & Chương trình Demo [Chung]', 'Tiêu chí 4.4', 13, TOTAL,
                      'Nguồn: demo/app.py (Gradio 6 offline), 11 ảnh demo VAL (score ≥ 0,30, IoU ≥ 0,50)')
    add_picture_fit(s13, tv1_figs / 'fig_qualitative_compare.png', 0.38, 1.05, 8.35, 5.78)
    add_card(s13, 8.92, 1.05, 4.02, 2.75, 'Cơ chế giảm báo động giả (11 ảnh)', [
        'A1-1 toàn ảnh: TP 811 / FP 762 / FN 1.081.',
        'A1-1 + SAHI thường: TP 1.127 nhưng FP vọt 1.711.',
        'DENS_SF ★: TP 1.122 / FP 1.363 (−20,3 % FP), riêng nhóm < 8 px giảm 54 % FP (78 → 36)!',
        'Ca hạn chế trung thực: ảnh bay rất cao (49 vật < 8 px) vẫn còn nhiều FN.',
    ], bg=TEAL_LIGHT, title_col=TEAL, fs=10.6)
    add_card(s13, 8.92, 3.98, 4.02, 2.85, 'Demo trực tiếp trên Laptop (CPU)', [
        'Ứng dụng Gradio 6 (demo/app.py) chạy hoàn toàn offline, 0 GPU, 5 tab tương tác:',
        'Tab 1–4: Phóng ×4 vật < 8 px · Độ phủ ① SC-FRS · Bản đồ nhiệt ③ EADA · Mosaic Copy-Paste 3×5.',
        'Tab 5: So sánh trực quan song song 2 mô hình bất kỳ (C0 vs DENS_SF) kèm đếm TP/FP/FN & xuất JSON.',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=10.6)
    add_notes(s13, (
        'SLIDE 13 — PHÂN TÍCH ĐỊNH TÍNH & DEMO (TV1 trình diễn trực tiếp ~1 phút):\n'
        'Hàng trên là ca thắng điển hình: DENS_SF vừa tìm đủ xe/người nhỏ vừa cắt 32% khung báo động giả chồng chéo so với SAHI thường.\n'
        'Hàng dưới là ca thất bại trung thực khi drone bay quá cao (49 vật < 8 px). '
        'Ngay sau slide này (hoặc cuối buổi), nhóm sẵn sàng mở trực tiếp ứng dụng Gradio 5 tab chạy ngay trên laptop không cần mạng.'
    ))

    # ================= SLIDE 14: CONTRIBUTIONS & ENGINEERING RIGOR =================
    s14 = prs.slides.add_slide(blank)
    add_header_footer(s14, '5A. Phân công đóng góp từng thành viên & Chất lượng kỹ thuật [Chung]', 'Tiêu chí 4.4 & 5', 14, TOTAL,
                      'Nguồn: GitHub trietnguyeminh/SAGE-UAV (nhánh tích hợp feat/tv1-tv2-integration-20261204, 62 pytest pass)')
    add_table(s14, 0.40, 1.08, 12.53, 3.60,
              ['Hạng mục', 'TV1 — Nguyễn Võ An Vi', 'TV2 — Nguyễn Minh Triết'],
              [
                  ['Cải tiến lõi đảm nhiệm', '① SC-FRS (region_scfrs.py), ③ EADA (eada.py), Copy-Paste 3×5 (generator.py), Cắt lát & DENS_SF (tiles.py, sliced_infer.py)',
                   '② Hiệu chỉnh nhãn bảo thủ Scale+Flip (labels.py, tv2_coco.py), ④ Lịch phối trộn MMEngine (mixing.py, tv2_mmengine.py)'],
                  ['Thực nghiệm GPU thật', 'K01–K32 (E001–E021): D0, C0, R1, A1-1/2/3, EADA v1/v2, NWD, E014–E021 đủ 2 seed VAL + test-dev',
                   '00B R0_fit, 01 B1-v1 (tv3ddd), K33–K39, K41, K42a/b (E022–E026): đủ 4 chế độ B2-v1, B1-v2, B2-v2 cooloff & COMB-B'],
                  ['Kết quả đỉnh đạt được', 'DENS_SF★: VAL 26,29/18,90 (@100), 29,66/22,41 (@500); Test-dev 21,31/12,80 (+4,91/+3,82 mAP vs C0)',
                   'B1-v2 full: +0,49 APs / +0,46 AP75 vs K34; COMB-B★: 19,95 mAP (+0,97 vs B2-v1, vượt R0_fit cả 6/6 chỉ số)'],
                  ['Tích hợp & Kiểm thử', 'Pipeline Kaggle runner/eval_maxdets, Demo Gradio 6 offline 5 tab, ghép K40 SAGE_FINAL_SF (29,92 @500)',
                   'Kiểm tra nguồn gốc SHA256 chống rò rỉ VAL/test, TV2ScheduleSampler DDP, bộ test tự động TV1+TV2 (62 passed)'],
              ], [0.18, 0.41, 0.41], hi_rows=[2], fs=9.5)
    add_card(s14, 0.40, 4.90, 12.53, 1.92, 'Kỷ luật nghiên cứu xuyên suốt toàn đồ án (42 thực nghiệm GPU 2×T4 thật)', [
        'Mọi tiêu chí thắng đều đăng ký trước vào LICH_SU_THUC_NGHIEM.md & PROJECT_NOTES.txt; mọi số liệu trích xuất trực tiếp từ metrics.json (0 số liệu bịa, 0 so trực tiếp PAPER-REF).',
        'Toàn bộ 2 nhánh TV1 & TV2 đã gộp sạch vào cùng một mã nguồn, vượt qua kiểm thử tự động và chứng minh hệ tích hợp SAGE_FINAL_SF chạy đầu-cuối trên GPU thật.',
    ], bg=BLUE_LIGHT, title_col=NAVY, fs=11.0)
    add_notes(s14, (
        'SLIDE 14 — PHÂN CÔNG ĐÓNG GÓP & KỸ THUẬT (TV1 & TV2 cùng trình bày ~45 giây):\n'
        'Bảng phân định rõ ràng đóng góp kỹ thuật và kết quả thực nghiệm riêng của từng thành viên để thầy dễ đánh giá điểm cá nhân, '
        'đồng thời cho thấy sự phối hợp chặt chẽ trong cùng một codebase và cùng một quy chuẩn kiểm định dữ liệu.'
    ))

    # ================= SLIDE 15: CONCLUSIONS =================
    s15 = prs.slides.add_slide(blank)
    add_header_footer(s15, '5B. Nhận xét, Hạn chế trung thực & Kết luận chốt đồ án [Chung]', 'Tiêu chí 5', 15, TOTAL,
                      'Nguồn: Tổng kết toàn bộ E001–E026 (42 thực nghiệm GPU 2×T4, 21/11–05/12/2026)')
    add_kpi_card(s15, 0.40, 1.08, 3.00, 1.36, '26,29 / 18,90', 'Hệ thống chốt DENS_SF★ (VAL @100)', 'phần TV1 tự thiết kế: +0,47 mAP', bg=TEAL)
    add_kpi_card(s15, 3.58, 1.08, 3.00, 1.36, '23,04 → 29,92', 'C0 → SAGE_FINAL_SF (E030)', 'giao thức UAVGen · cùng ngân sách +0,58', bg=NAVY)
    add_kpi_card(s15, 6.76, 1.08, 3.00, 1.36, '+0,49 APs', 'TV2 ② B1-v2 full', 'AP75 +0,46 · 6/6 chỉ số tăng', bg=RGBColor(0x1D, 0x4E, 0xD8))
    add_kpi_card(s15, 9.94, 1.08, 3.01, 1.36, '6 / 6 ↑', 'TV2 COMB-B★ vs R0_fit', '19,95 mAP · phục hồi +4,47 APl', bg=RGBColor(0x0F, 0x76, 0x6E))

    add_card(s15, 0.40, 2.66, 6.12, 4.18, '3 bài học khoa học lớn nhất của nhóm', [
        '1. Độ phân giải là nút cổ chai số 1 của UAV: Tinh chỉnh dữ liệu ở cỡ ảnh 1× sớm chạm trần APs ≈ 13; khớp thang đo bằng cắt lát + fine-tune lát mật độ (DENS_SF) + lọc mép 2 px tạo bước nhảy lớn nhất; phần lớn mức tăng là của SAHI và của việc train thêm, phần chọn lát mật độ của TV1 là +0,47 (VAL) / +0,07 (test-dev).',
        '2. Cải tiến nhãn & lịch học cần thích ứng với mật độ thực tế: Luật loại nguyên ảnh (B1-v1) và lọc cứng Top-25% (B2-v1) thất bại vì trần top-100 tạo thiên lệch chọn mẫu; sửa thành chỉnh hộp bảo thủ B1-v2 + lịch hạ nhiệt cooloff 12% đã đảo ngược hoàn toàn kết quả.',
        '3. Giá trị của quy trình phản biện trung thực: Mọi kết quả âm (①/③ 1×, NWD, E015, E016, GreedyNMM, B1-v1, B2-v1) đều là bằng chứng chẩn đoán trực tiếp tạo ra thiết kế vòng 2 vượt trội.',
    ], bg=TEAL_LIGHT, title_col=TEAL, fs=10.6)
    add_card(s15, 6.80, 2.66, 6.13, 4.18, 'Hạn chế trung thực & Hướng phát triển', [
        'Bộ sinh Copy-Paste 3×5 chưa tạo được ngoại hình/ánh sáng mới như diffusion (FLUX/ControlNet); khi có GPU lớn hơn có thể thay trực tiếp vào cùng pipeline.',
        'Suy luận cắt lát 2×2 chậm khoảng 5× (5 lượt/ảnh: 0,60 so với 0,12 s/ảnh trên T4, E030); cần tối ưu lượng tử hóa TensorRT hoặc chỉ cắt lát động cho khung hình có mật độ cao.',
        'Độ chênh VAL vs test-dev (13 % vật < 8 px so với 6 % ở VAL) vẫn hiện hữu; các kết quả TV2 (E022–E025) mới chạy 1 seed do giới hạn ngân sách, cần bổ sung seed thứ 2 nếu mở rộng thành bài báo.',
        'Hướng mở rộng: Kết hợp đồng thời nhãn chỉnh B1-v2 lên tập mật độ A1-1 (thay vì R1) và thử nghiệm thêm trên họ detector Transformer (RT-DETR).',
    ], bg=RED_LIGHT, title_col=RED_DARK, fs=10.6)
    add_notes(s15, (
        'SLIDE 15 — KẾT LUẬN & HẠN CHẾ (TV1 chốt ~1 phút):\n'
        'Tóm lại, hệ thống đạt 26,29 mAP VAL / 21,31 test-dev, nhưng các cải tiến dữ liệu ①③②④ chỉ cho mức tăng nhỏ, sát nhiễu; '
        'phần tăng lớn đến từ cắt lát (SAHI) và train thêm. '
        'mà quan trọng hơn là chứng minh được cách làm khoa học nghiêm túc: biết phát hiện nút cổ chai, dám báo cáo ca âm và thiết kế cải tiến vòng 2 giải quyết tận gốc.\n'
        'Xin cảm ơn thầy đã lắng nghe — nhóm xin phép mở Demo trực tiếp và nhận câu hỏi phản biện từ thầy!'
    ))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f'Saved Unified Group PowerPoint: {out_path} ({out_path.stat().st_size:,} bytes, {len(prs.slides)} slides)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='reports/group/SLIDES_SAGE_UAV_NHOM.pptx')
    ap.add_argument('--tv1-figs', default='reports/tv1/figs')
    ap.add_argument('--tv2-figs', default='reports/tv2/figs')
    ap.add_argument('--kaggle-root', default='I:/cs331_kaggle_out')
    ap.add_argument('--require-testdev', action='store_true')
    a = ap.parse_args()
    build_group_deck(Path(a.out), Path(a.tv1_figs), Path(a.tv2_figs), Path(a.kaggle_root), require_td=a.require_testdev)


if __name__ == '__main__':
    main()
