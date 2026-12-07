"""Build a clean, widescreen (16:9), 10-slide PowerPoint presentation (.pptx) for CS331 SAGE-UAV (TV1).

Every slide adheres strictly to phieu_danh_gia_do_an.png:
  - Concise readable text, high-contrast academic navy/emerald theme, zero clutter
  - All real-data figures & architecture diagram embedded cleanly with aspect-ratio preservation
  - Page numbers (Trang X / 10) + source citations in the footer of every content slide
  - Full Vietnamese speaker notes embedded in the PowerPoint Presenter Notes pane

Usage:
  python scripts/build_slides_pptx.py --out reports/tv1/SLIDES_SAGE_UAV_TV1.pptx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Palette
NAVY = RGBColor(0x12, 0x2B, 0x4A)
NAVY_DARK = RGBColor(0x0B, 0x1D, 0x35)
TEAL = RGBColor(0x06, 0x76, 0x55)
TEAL_LIGHT = RGBColor(0xEC, 0xFD, 0xF5)
BLUE_LIGHT = RGBColor(0xEF, 0xF6, 0xFF)
RED_LIGHT = RGBColor(0xFE, 0xF2, 0xF2)
RED_DARK = RGBColor(0x99, 0x1B, 0x1B)
BG = RGBColor(0xFC, 0xFC, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
ZEBRA = RGBColor(0xF1, 0xF5, 0xF9)

FONT = 'Calibri'
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_notes(slide, text: str):
    notes = slide.notes_slide
    tf = notes.notes_text_frame
    tf.text = text


def add_header_footer(slide, title: str, badge: str, page_num: int, total: int, source: str):
    set_bg(slide, BG)
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.88))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Emerald left accent stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.14), Inches(0.88))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.35), Inches(0.14), Inches(10.4), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT
    r.font.size = Pt(22)
    r.font.bold = True
    r.font.color.rgb = WHITE

    # Right section pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.85), Inches(0.22), Inches(2.2), Inches(0.42))
    pill.fill.solid()
    pill.fill.fore_color.rgb = TEAL
    pill.line.fill.background()
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = pp.add_run()
    pr.text = badge
    pr.font.name = FONT
    pr.font.size = Pt(11.5)
    pr.font.bold = True
    pr.font.color.rgb = WHITE

    # Footer separator line
    fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.35), Inches(7.04), Inches(12.63), Inches(0.015))
    fline.fill.solid()
    fline.fill.fore_color.rgb = BORDER
    fline.line.fill.background()

    # Source left
    fs = slide.shapes.add_textbox(Inches(0.35), Inches(7.08), Inches(10.5), Inches(0.32))
    fstf = fs.text_frame
    fstf.vertical_anchor = MSO_ANCHOR.MIDDLE
    fsp = fstf.paragraphs[0]
    fsr = fsp.add_run()
    fsr.text = f'Nguồn: {source}'
    fsr.font.name = FONT
    fsr.font.size = Pt(9.5)
    fsr.font.italic = True
    fsr.font.color.rgb = MUTED

    # Page number right
    fp = slide.shapes.add_textbox(Inches(11.0), Inches(7.08), Inches(1.98), Inches(0.32))
    fptf = fp.text_frame
    fptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    fpp = fptf.paragraphs[0]
    fpp.alignment = PP_ALIGN.RIGHT
    fpr = fpp.add_run()
    fpr.text = f'Trang {page_num} / {total}'
    fpr.font.name = FONT
    fpr.font.size = Pt(10.5)
    fpr.font.bold = True
    fpr.font.color.rgb = NAVY


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    assert img_path.exists(), f'Missing image: {img_path}'
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    w, h = max_w, max_w / aspect
    if h > max_h:
        h = max_h
        w = max_h * aspect
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_card(slide, left, top, width, height, title, bullets, bg=WHITE, border=BORDER, title_col=NAVY, fs=12.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.color.rgb = border
    box.line.width = Pt(1.2)

    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.10)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(5)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT
    r0.font.size = Pt(fs + 1.5)
    r0.font.bold = True
    r0.font.color.rgb = title_col

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        if isinstance(b, tuple):
            lead, rest = b
            rl = p.add_run()
            rl.text = f'• {lead}'
            rl.font.name = FONT
            rl.font.size = Pt(fs)
            rl.font.bold = True
            rl.font.color.rgb = INK
            rr = p.add_run()
            rr.text = rest
            rr.font.name = FONT
            rr.font.size = Pt(fs)
            rr.font.color.rgb = INK
        else:
            r = p.add_run()
            r.text = f'• {b}'
            r.font.name = FONT
            r.font.size = Pt(fs)
            r.font.color.rgb = INK
    return box


def add_kpi_card(slide, left, top, width, height, big_val, label, sub, bg=NAVY, val_col=WHITE, txt_col=WHITE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.fill.background()
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.space_after = Pt(2)
    r1 = p1.add_run()
    r1.text = big_val
    r1.font.name = FONT
    r1.font.size = Pt(20)
    r1.font.bold = True
    r1.font.color.rgb = val_col

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_after = Pt(1)
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT
    r2.font.size = Pt(11.5)
    r2.font.bold = True
    r2.font.color.rgb = txt_col

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = FONT
    r3.font.size = Pt(9.5)
    r3.font.color.rgb = RGBColor(0xD1, 0xFA, 0xE5) if bg in (NAVY, TEAL, NAVY_DARK) else MUTED


def add_table(slide, left, top, width, height, headers, rows, col_fracs, hi_rows=None, fs=10.5):
    hi_rows = set(hi_rows or [])
    shape = slide.shapes.add_table(1 + len(rows), len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for j, frac in enumerate(col_fracs):
        tbl.columns[j].width = Inches(width * frac)

    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(fs)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for i, rvals in enumerate(rows):
        is_hi = i in hi_rows
        bg = TEAL_LIGHT if is_hi else (ZEBRA if i % 2 == 1 else WHITE)
        for j, v in enumerate(rvals):
            c = tbl.cell(i + 1, j)
            c.fill.solid()
            c.fill.fore_color.rgb = bg
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(v)
            r.font.name = FONT
            r.font.size = Pt(fs)
            r.font.bold = is_hi
            r.font.color.rgb = TEAL if is_hi else INK
    return shape


def build_deck(out_path: Path, figs_dir: Path):
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    TOTAL = 11

    # ================= SLIDE 1: COVER =================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY_DARK)
    # Right emerald decorative accent panel
    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), SLIDE_H)
    acc.fill.solid()
    acc.fill.fore_color.rgb = TEAL
    acc.line.fill.background()

    # University / Course label
    tb = s1.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(11.8), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = 'TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN (UIT)  •  ĐỒ ÁN MÔN HỌC CS331 — THỊ GIÁC MÁY TÍNH NÂNG CAO'
    r.font.name = FONT
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x6E, 0xE7, 0xB7)

    # Main Title
    t_box = s1.shapes.add_textbox(Inches(0.8), Inches(1.45), Inches(11.8), Inches(2.5))
    tf = t_box.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.space_after = Pt(10)
    r1 = p1.add_run()
    r1.text = 'SAGE-UAV'
    r1.font.name = FONT
    r1.font.size = Pt(46)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = 'Chọn vùng dữ liệu theo kích thước – lỗi và Huấn luyện khớp thang đo trên ảnh lát\ncải thiện phát hiện vật thể nhỏ trong ảnh UAV'
    r2.font.name = FONT
    r2.font.size = Pt(22)
    r2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    # 3 summary KPI pills on cover
    add_kpi_card(s1, 0.8, 4.25, 3.65, 1.35, '26,29 mAP / 18,90 APs', 'Hệ thống chốt — VAL @100 (TB 2 seed)', '+4,91 vs C0, gồm SAHI và +50 % bước train', bg=TEAL)
    add_kpi_card(s1, 4.8, 4.25, 3.65, 1.35, '21,31 mAP / 12,80 APs', 'Hệ thống chốt — Test-dev @100', '+3,82 vs C0; phần TV1 tự thiết kế: +0,07', bg=NAVY)
    add_kpi_card(s1, 8.8, 4.25, 3.7, 1.35, 'C0: 21,38 → 23,03', 'Chấm theo giao thức UAVGen', 'cùng mô hình; bài báo báo 24,5 (slide 10)', bg=NAVY)

    # Author & Date footer on cover
    ab = s1.shapes.add_textbox(Inches(0.8), Inches(6.05), Inches(11.8), Inches(1.0))
    atf = ab.text_frame
    atf.word_wrap = True
    ap1 = atf.paragraphs[0]
    ar1 = ap1.add_run()
    ar1.text = 'Thành viên 1 (phụ trách phần trình bày này): Nguyễn Võ An Vi — ① SC-FRS, ③ EADA, D0, Copy-Paste 3×5, Cắt lát lọc mép & DENS_SF'
    ar1.font.name = FONT
    ar1.font.size = Pt(13)
    ar1.font.bold = True
    ar1.font.color.rgb = WHITE
    ap2 = atf.add_paragraph()
    ap2.space_before = Pt(4)
    ar2 = ap2.add_run()
    ar2.text = 'Dataset: VisDrone2019-DET (10 lớp)  •  Detector nền: GFL–ResNet50–FPN  •  Tháng 12/2026  •  Trang 1 / 11'
    ar2.font.name = FONT
    ar2.font.size = Pt(11.5)
    ar2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    add_notes(s1, 'Chào thầy và các bạn. Hôm nay em trình bày phần Thành viên 1 của đồ án SAGE-UAV: cải thiện phát hiện vật thể nhỏ trong ảnh UAV trên tập VisDrone2019-DET bằng detector GFL–ResNet50–FPN, toàn bộ thí nghiệm tự chạy và kiểm chứng tách biến trên 2 seed.')

    # ================= SLIDE 2: MOTIVATION & PROBLEM FORMULATION =================
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, '1. Lý do thực hiện & Phát biểu bài toán', 'Tiêu chí 1 & 2.1', 2, TOTAL,
                      'VisDrone (Zhu et al., TPAMI 2021); GFL (Li et al., NeurIPS 2020); thống kê D0 của nhóm')

    add_card(s2, 0.35, 1.05, 6.1, 2.95, 'Vì sao phát hiện vật nhỏ trong ảnh UAV khó?', [
        ('Ứng dụng thực tế: ', 'cứu hộ, giám sát giao thông đô thị, kiểm tra hạ tầng.'),
        ('Áp đảo vật nhỏ (D0): ', '60,5 % (TRAIN) và 68,5 % (VAL) vật có √diện tích < 32 px; test-dev có tới 13,0 % vật < 8 px (gấp đôi VAL 6,0 %).'),
        ('Đông & lệch lớp mạnh: ', 'TB 70,7 vật/ảnh (VAL); car chiếm 42,2 % vs awning-tricycle chỉ 0,95 % (tỷ lệ 44,6 : 1).'),
        ('Khoảng cách baseline C0: ', 'GFL-R50 tự huấn luyện đạt 21,38 mAP nhưng APs chỉ 12,52 (test-dev APs chỉ 8,44).'),
    ], bg=WHITE, border=BORDER, fs=11.5)

    add_card(s2, 6.65, 1.05, 6.33, 2.95, 'Phát biểu bài toán hình thức & Ràng buộc', [
        ('Đầu vào huấn luyện: ', 'ảnh RGB I ∈ R^(H×W×3) + nhãn L = {(c_i, b_i, cr_i)} (10 lớp; ignore/others → iscrowd = 1).'),
        ('Đầu ra suy luận: ', 'tập hộp dự đoán {(ĉ_j, b̂_j, s_j)} — KHÔNG dùng nhãn thật hay bộ sinh khi suy luận.'),
        ('Công bằng chi phí: ', 'cùng số bước học (T = 9.708; fine-tune +4.854) và nhánh đối chứng không ảnh lát SF_C.'),
        ('Chống rò rỉ & Kỷ luật: ', 'đào lỗi chỉ trên TRAIN-MONITOR (chia theo chuỗi video); chọn cấu hình trên VAL, test-dev chạy 1 lần; tiêu chí thắng đăng ký trước.'),
    ], bg=BLUE_LIGHT, border=RGBColor(0x93, 0xC5, 0xFD), fs=11.5)

    add_card(s2, 0.35, 4.15, 12.63, 2.72, 'Bốn câu hỏi nghiên cứu dẫn dắt chuỗi 21 thực nghiệm (E001–E021)', [
        ('RQ1 (Cải tiến ① — SC-FRS): ', 'Chọn vùng sinh dữ liệu theo trọng số nhỏ–hiếm–ngữ cảnh và phạt cắt/trùng có vượt chọn theo mật độ (FRE-DP) ở cỡ 1×?'),
        ('RQ2 (Cải tiến ③ — EADA): ', 'Phân bổ ngân sách sinh theo lỗi ngoài mẫu trên TRAIN-MONITOR có cải thiện APs so với phân bổ tĩnh?'),
        ('RQ3 (Chẩn đoán nút thắt): ', 'Nếu mọi can thiệp dữ liệu & gán nhãn (kể cả NWD) ở cỡ 1× đều kẹt trần APs ≈ 13, nút thắt thực sự có phải là độ phân giải & thang đo?'),
        ('RQ4 (Biến đổi TV1 trên SAHI & SF): ', 'Khi phóng ~1,8×, các biến đổi TV1 tự thiết kế (lọc mép trong, chọn lát mật độ/①③ có 25% khám phá, luật nhãn biên) mang lại bao nhiêu lợi ích ròng?'),
    ], bg=TEAL_LIGHT, border=RGBColor(0x6E, 0xE7, 0xB7), title_col=TEAL, fs=11.5)
    add_notes(s2, 'Slide 2 trình bày lý do và phát biểu bài toán hình thức. Số liệu D0 tự đo cho thấy gần 70% vật trên VAL dưới 32 px và test-dev có 13% vật dưới 8 px. Baseline C0 tự train có APs thấp hơn mAP gần 9 điểm. Toàn bộ đồ án bám 4 câu hỏi nghiên cứu với kỷ luật: cùng số bước học, không rò rỉ VAL/test-dev, tiêu chí thắng ghi trước khi chạy.')

    # ================= SLIDE 3: VISUAL PROBLEM ILLUSTRATION =================
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, '2. Hình minh họa trực quan bài toán vật thể siêu nhỏ', 'Tiêu chí 2.2', 3, TOTAL,
                      'Ảnh thật VisDrone2019-DET VAL (0000269_00001_d_0000348.jpg) & trích xuất từ chương trình Demo của nhóm')
    add_picture_fit(s3, figs_dir / 'fig_problem_tiny_zoom.png', 0.3, 1.0, 12.73, 5.88)
    add_notes(s3, 'Đây là một khung hình thực tế trong tập VisDrone VAL chứa 128 vật, trong đó 41 vật nhỏ hơn 8 px. Khi phóng to 6 lần 4 vật siêu nhỏ (chỉ cỡ 3x7 đến 7x9 pixel), ta thấy rõ nguyên nhân vật lý: đi qua tầng đặc trưng mịn nhất P3 có bước nhảy stride 8, mỗi vật nhỏ còn chưa tới 1 ô đặc trưng nên rất dễ bị bỏ sót nếu không phóng to ảnh.')

    # ================= SLIDE 4: ARCHITECTURE & DIFFERENCES =================
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, '3. Kiến trúc bài báo gốc vs. Biến đổi của TV1 (SAGE-UAV)', 'Tiêu chí 3', 4, TOTAL,
                      'UAVGen (CVPR 2026); SAHI (ICIP 2022); GFL (NeurIPS 2020); quy trình cải tiến SAGE-UAV (TV1)')
    add_picture_fit(s4, figs_dir / 'fig_architecture_sage_uav.png', 0.25, 0.96, 12.83, 6.0)
    add_notes(s4, 'Slide này tóm tắt rõ cái có sẵn và phần TV1 tự đổi. Phần trên là hai bài báo gốc: UAVGen (CVPR 2026) dùng FLUX.1-dev + ControlNet train trên A800, chưa công bố mã, và chọn vùng theo mật độ (K-means tâm hộp); SAHI (ICIP 2022) fine-tune trên patch cỡ ngẫu nhiên, thư viện sahi gộp mặc định bằng GreedyNMM dễ phình khung. Phần dưới là quy trình 2 chặng của TV1 chạy gọn trên Kaggle 2xT4: Chặng 1 kiểm chứng ①③ và chẩn đoán trần độ phân giải; Chặng 2 chuyển chọn lát mật độ vào SF (DENS_SF) kết hợp lọc mép trong và NMS 0,6.')

    # ================= SLIDE 5: FORMULAS & MODULE ANALYSIS =================
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, '3. Chi tiết cải tiến ① SC-FRS, ③ EADA & Chuyển sang DENS_SF', 'Tiêu chí 3', 5, TOTAL,
                      'Cui et al. (CVPR 2019); Nemhauser (1978); Minoux (1978); OHEM (CVPR 2016); mã nguồn TV1')

    add_card(s5, 0.35, 1.05, 5.55, 2.75, '① SC-FRS — Chọn vùng nhỏ–hiếm–ngữ cảnh', [
        ('Hàm điểm: ', 'Score(r|S) = Σ w_i + λ_div·|lớp mới| − λ_ov·IoU − λ_cut·cut(r)'),
        ('Trọng số vật: ', 'w_i = 1 + λ_tiny·min(1, 16/√a) + λ_rare·R(c) + λ_ctx·ctx'),
        ('Độ hiếm lớp: ', 'Effective Number (Cui 2019, β = 0,999) mượt hơn 1/n.'),
        ('Lý thuyết tối ưu: ', 'phần phủ là monotone submodular → tham lam ≥ (1−1/e) khi chỉ giới hạn số vùng; thêm trần 4 vùng/ảnh (matroid) → ≥ 1/2; hai phạt trừ phá tính này có chủ ý để giảm 34% khung bị cắt.'),
    ], bg=BLUE_LIGHT, border=RGBColor(0x93, 0xC5, 0xFD), fs=11)

    add_card(s5, 0.35, 3.92, 5.55, 2.95, '③ EADA (lỗi ngoài mẫu) → Nối sang DENS_SF / SAGE_SF', [
        ('Tách chuỗi video: ', 'R0_fit học TRAIN-FIT, đo lỗi trên TRAIN-MONITOR (không rò VAL).'),
        ('Làm mượt Beta: ', 'e_g = (FN + 0,5·LOC + CLS + 10·ē) / (N + 10).'),
        ('Phân bổ giữ đa dạng: ', 'p_g = 0,75·min(cap, π_g·e_g/Z) + 0,25·π_g (ρ = 25%).'),
        ('Nối vào SAHI-SF (Chặng 2): ', 'thay bốc 1/4 lát ngẫu nhiên bằng 75% góc đông nhất (DENS_SF) / điểm ①③ cao nhất (SAGE_SF) + 25% ngẫu nhiên → tăng +65% box dương & +86–93% vật tiny miễn phí thời gian train!'),
    ], bg=TEAL_LIGHT, border=RGBColor(0x6E, 0xE7, 0xB7), title_col=TEAL, fs=11)

    add_picture_fit(s5, figs_dir / 'fig_eada_heatmap_and_regions.png', 6.02, 1.05, 7.0, 5.85)
    add_notes(s5, 'Slide 5 trình bày công thức của cải tiến ① và ③ cùng hình đo thực tế bên phải. Bản đồ nhiệt ③ cho thấy các ô <8 px và lớp hiếm như bicycle, people có tỷ lệ lỗi tới 0,97–0,98, còn car lớn chỉ 0,08. Về hình học, ① SC-FRS tăng phủ tiny lên 85,3% và giảm 34% khung cắt. Sau khi Chặng 1 đụng trần độ phân giải, nhóm đem chính tư duy chọn vùng + giữ 25% khám phá này sang bước chọn lát SF ở Chặng 2.')

    # ================= SLIDE 6: DATASET & METRICS =================
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, '4. Tập dữ liệu VisDrone2019-DET & Độ đo đánh giá', 'Tiêu chí 4.1 & 4.2', 6, TOTAL,
                      'Thống kê D0 trên VisDrone2019-DET (ds_khiem_v1); chuẩn đánh giá COCO & toolkit VisDrone')

    add_table(s6, 0.35, 1.05, 6.7, 2.35,
              ['Tập', 'Ảnh', 'Vật thể', 'Vật/ảnh', '<8px', '<32px'],
              [
                  ['TRAIN (208 chuỗi)', '6.471', '343.204', '53,0', '5,3%', '60,5%'],
                  ['  FIT / MONITOR', '5.474 / 997', '271k / 72k', '49,5 / 72,7', '5,1 / 6,3%', '58,5 / 67,9%'],
                  ['VAL (chọn mẫu)', '548', '38.759', '70,7', '6,0%', '68,5%'],
                  ['Test-dev (1 lần)', '1.610', '75.102', '46,7', '13,0%', '67,7%'],
              ], [0.30, 0.16, 0.17, 0.15, 0.11, 0.11], hi_rows=[2, 3], fs=10)

    add_picture_fit(s6, figs_dir / 'd0_size_bins.png', 0.35, 3.52, 6.7, 3.35)

    add_card(s6, 7.25, 1.05, 5.73, 2.85, 'Xử lý dữ liệu & Độ đo COCO chuẩn', [
        ('Vùng ignore / others: ', 'chuyển thành iscrowd = 1 cho cả 10 lớp để không phạt oan FP — sát bộ chấm VisDrone.'),
        ('IoU = |A ∩ B| / |A ∪ B|; ', 'P = TP/(TP+FP); R = TP/(TP+FN).'),
        ('mAP@[.5:.95]: ', 'TB nội suy AP 101 điểm trên 10 lớp × 10 ngưỡng IoU (0,50..0,95); báo kèm AP50, AP75, APs (<32²), APm, APl (≥96²).'),
        ('Tách bạch chỉ số: ', 'Cov_tiny chỉ là hình học (GEOMETRY), không thay thế AP.'),
    ], bg=WHITE, border=BORDER, fs=11.5)

    add_card(s6, 7.25, 4.05, 5.73, 2.82, 'Phát hiện quan trọng về giao thức @100 vs @500', [
        ('Trần recall @100: ', 'COCO mặc định chỉ chấm 100 box/ảnh, nhưng 107/548 ảnh VAL có > 100 vật (38,6 % tổng số vật)!'),
        ('Tác động giao thức: ', 'chỉ nâng trần 100 → 500 (chuẩn toolkit VisDrone) đã tăng +1,8 đến +3,4 mAP mà không đổi mô hình.'),
        ('Khác bài báo: ', 'nhóm cắt top-K chung 10 lớp; UAVGen/pycocotools tính 100 hộp MỖI LỚP. Chấm lại cùng file: C0 21,38 → 23,03 (bài báo 24,5). So với bài báo phải dùng giao thức này (slide 10).'),
    ], bg=RED_LIGHT, border=RGBColor(0xFC, 0xA5, 0xA5), title_col=RED_DARK, fs=11.5)
    add_notes(s6, 'Slide 6 mô tả dataset D0 và độ đo. Điểm đáng chú ý là hai phát hiện dữ liệu rất thực tế: thứ nhất test-dev có 13% vật dưới 8 px (gấp đôi VAL), thứ hai 107/548 ảnh VAL có trên 100 vật nên giao thức @100 của COCO bị nghẽn recall so với @500 của VisDrone. Nhóm giữ @100 làm bảng chính và báo @500 song song để hoàn toàn minh bạch.')

    # ================= SLIDE 7: STAGE 1 + ZOOM CURVE =================
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, '4. Chặng 1 (kẹt trần 1×) & Đường cong hệ số phóng (E005–E017)', 'Tiêu chí 4.3', 7, TOTAL,
                      'Nhật ký thực nghiệm E005–E017 (VAL @100, GFL-R50-FPN, nhiễu seed ±0,2)')

    add_table(s7, 0.35, 1.05, 5.55, 2.85,
              ['Run Chặng 1 (1×, T=9.708)', 'mAP', 'APs', 'Kết luận'],
              [
                  ['C0 (baseline ảnh thật)', '21,38', '12,52', 'Mốc tự chạy'],
                  ['R1 (vùng ngẫu nhiên)', '21,32', '12,69', 'Không giúp'],
                  ['A1-1 (mật độ theo ý tưởng FRE-DP)', '21,79', '13,10', '+0,4 / +0,6 vs C0'],
                  ['A1-3 (① SC-FRS)', '21,70', '12,99', 'Ngang A1-1'],
                  ['COMB-A (① + ③ v1)', '21,77', '13,20', 'Ngang A1-1'],
                  ['NWD (trong ATSS, C=28)', '21,90', '13,00', 'Không đạt (+0,5)'],
              ], [0.44, 0.14, 0.14, 0.28], hi_rows=[2], fs=10)

    add_card(s7, 0.35, 4.02, 5.55, 2.85, 'Chuỗi chẩn đoán dẫn tới Fine-tune trên lát', [
        ('Trần độ phân giải: ', '5 hướng 1× (①, ③, D1400, NWD) cùng kẹt APs ≈ 13.'),
        ('E014 (lưới 2×2 ~1,8×): ', 'không train lại đã tăng APs 13,1 → 15,4 (+2,3 VAL) và +3,0 (test-dev) ở 6/6 mô hình!'),
        ('E015 (gộp 32 px — loại): ', 'hồi APl trên VAL nhưng test-dev giảm −0,8 mAP do phân bố kích thước khác.'),
        ('E016 (lưới 3×3 ~2,6× — loại): ', 'APs rớt 15,4 → 12,3 (cả 2 seed) vì lệch thang đo lúc train ⇒ cần SF!'),
    ], bg=WHITE, border=BORDER, fs=11)

    add_picture_fit(s7, figs_dir / 'zoom_curve.png', 6.02, 1.08, 7.0, 5.75)
    add_notes(s7, 'Slide 7 cho thấy mạch logic thực nghiệm rất chặt. Ở Chặng 1, chọn mật độ A1-1 thắng ngẫu nhiên R1 và C0, nhưng cả 5 biến thể phức tạp hơn đều kẹt trần APs quanh 13. Chuyển sang cắt lát 2x2 tăng vọt +2,3 APs, nhưng phóng quá lên 3x3 lại rớt xuống 12,3 vì mô hình chỉ quen thang đo 1x. Từ đường cong chữ U ngược bên phải, nhóm đề xuất fine-tune khớp thang đo trên lát có nhánh đối chứng SF_C.')

    # ================= SLIDE 8: STAGE 2 BREAKTHROUGH & ABLATIONS =================
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, '4. Chặng 2: fine-tune trên lát, DENS_SF & tách biến 2 seed (E017–E021, E019)', 'Tiêu chí 4.3', 8, TOTAL,
                      'E017–E021 (K25–K32): trung bình 2 seed độc lập (2026 & 2027), test-dev chạy 1 lần')

    add_picture_fit(s8, figs_dir / 'sf_ablation_2seed.png', 0.25, 0.96, 12.83, 4.38)

    add_kpi_card(s8, 0.35, 5.45, 3.05, 1.45, '26,29 / 18,90', 'DENS_SF★ — VAL @100', '+0,47 / +0,63 vs SF_T (phần TV1)', bg=TEAL)
    add_kpi_card(s8, 3.55, 5.45, 3.05, 1.45, '21,31 / 12,80', 'DENS_SF★ — Test-dev @100', 'chỉ +0,07 / +0,11 vs SF_T (trong nhiễu)', bg=NAVY)
    add_kpi_card(s8, 6.75, 5.45, 3.05, 1.45, '+0,46 & +3,10', 'E019 Hậu xử lý (2 seed)', 'Lọc mép +0,46 · NMM cài lại (IoU 0,6) −3,10', bg=NAVY)
    add_kpi_card(s8, 9.95, 5.45, 3.03, 1.45, 'DENS ≈ SAGE', 'Quy luật thống nhất', 'Trùng 87,2% lát; E021 bão hòa (26,23)', bg=RGBColor(0x37, 0x41, 0x51))
    add_notes(s8, 'Slide 8 là bảng tổng kết đẹp nhất của TV1 với đầy đủ thanh sai số 2 seed. Bên trái: từ C0 21,38/12,52, đối chứng SF_C đạt 23,85, SF_T đạt 25,82 (+1,97 ròng), và biến đổi chọn lát mật độ DENS_SF của TV1 đạt 26,29/18,90 (+0,47 mAP / +0,63 APs miễn phí thời gian train). SAGE_SF đạt 26,26/18,87 ngang DENS_SF vì trùng 87,2% góc lát, nên chọn DENS_SF tinh giản hơn. Ghép thêm naive ở E021 bão hòa 26,23 nên khóa thí nghiệm. Bên phải: tắt lọc mép trong tụt -0,46 mAP, GreedyNMM tụt -3,10 mAP (AP75 -4,95).')

    # ================= SLIDE 9: QUALITATIVE & LIVE DEMO =================
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, '4. Minh họa trực quan (Thắng / Hạn chế) & Chương trình Demo', 'Tiêu chí 4.4', 9, TOTAL,
                      '11 ảnh demo VAL (score ≥ 0,30, IoU ≥ 0,50); ứng dụng CPU Gradio 6 (demo/app.py)')

    add_picture_fit(s9, figs_dir / 'fig_qualitative_compare.png', 0.25, 0.96, 9.55, 5.95)

    add_card(s9, 9.92, 1.05, 3.06, 2.85, 'Cơ chế đo trên 11 ảnh demo', [
        ('A1-1 full: ', 'TP 811 / FP 762 / FN 1.081'),
        ('A1-1 + SAHI: ', 'TP 1.127 / FP 1.711 (+125% FP!)'),
        ('SF_T + cắt lát: ', 'TP 1.106 / FP 1.378 (−19,5% FP)'),
        ('DENS_SF ★: ', 'TP 1.122 / FP 1.363 (−20,3% FP; <8px giảm 54% FP) & gỡ +16 TP vs SF_T!'),
    ], bg=TEAL_LIGHT, border=RGBColor(0x6E, 0xE7, 0xB7), title_col=TEAL, fs=10.5)

    add_card(s9, 9.92, 4.02, 3.06, 2.85, 'Demo 5 Tab (chạy CPU offline)', [
        ('Tab 1: ', 'Ảnh VAL & phóng ×4 vật <8px.'),
        ('Tab 2–3: ', 'Phủ hình học ① & Heatmap lỗi ③.'),
        ('Tab 4: ', 'Ảnh ghép Copy-Paste 3×5.'),
        ('Tab 5: ', 'So sánh song song C0 vs DENS_SF, đếm TP/FP/FN & xuất JSON (đã test HTTP 200).'),
    ], bg=BLUE_LIGHT, border=RGBColor(0x93, 0xC5, 0xFD), fs=10.5)
    add_notes(s9, 'Slide 9 đối chiếu trực quan 3 mô hình trên ảnh thật. Hàng trên là ca thắng: SAHI tìm thêm vật nhưng sinh rất nhiều khung đỏ FP (136), còn DENS_SF vừa tìm nhiều hơn (TP 102) vừa cắt giảm 32% FP xuống còn 92. Hàng dưới là ca hạn chế trung thực khi ảnh bay quá cao (49 vật dưới 8 px) vẫn còn 63 FN. Sau phần này em sẽ mở Demo Gradio 5 tab chạy trực tiếp trên laptop.')

    # ================= SLIDE 10: PAPER-PROTOCOL COMPARISON & WATERFALL =================
    s10b = prs.slides.add_slide(blank)
    add_header_footer(s10b, '4. Đối chiếu UAVGen cùng giao thức & Phân rã mức tăng', 'Tiêu chí 4.3 & 5', 10, TOTAL,
                      'UAVGen Bảng 1 (CVPR 2026, PAPER-REF); số nhóm chấm lại bằng COCOeval mặc định; bootstrap 1.000 lần theo ảnh')
    pp = json.loads((figs_dir.parent / 'paper_protocol.json').read_text(encoding='utf-8'))
    add_table(s10b, 0.35, 1.05, 6.55, 3.3, pp['slide_t1_headers'], pp['slide_t1_rows'],
              [0.40, 0.15, 0.15, 0.30], hi_rows=pp.get('slide_t1_hi', []), fs=9.5)
    add_table(s10b, 7.05, 1.05, 5.93, 3.3,
              ['Bước (VAL / test-dev, mAP)', 'VAL', 'Test-dev', 'Của ai'],
              [
                  ['C0 → A1-1 (mosaic mật độ)', '+0,31', '+0,09', 'FRE-DP'],
                  ['→ cắt lát 2×2 khi suy luận', '+0,80', '+1,90', 'SAHI'],
                  ['→ train thêm 4.854 vòng (SF_C)', '+1,36', '+0,59', 'thêm bước'],
                  ['→ fine-tune trên lát (SF_T)', '+1,97', '+1,17', 'SAHI-SF'],
                  ['→ chọn lát mật độ (DENS_SF)', '+0,47', '+0,07', 'TV1'],
                  ['Tổng so với C0', '+4,91', '+3,82', ''],
              ], [0.50, 0.14, 0.16, 0.20], hi_rows=[4], fs=9.5)
    add_card(s10b, 0.35, 4.5, 12.63, 2.38, 'Đọc kết quả đúng cách', [tuple(x) for x in pp['slide_bullets']],
             bg=RED_LIGHT, border=RGBColor(0xFC, 0xA5, 0xA5), title_col=RED_DARK, fs=11)
    add_notes(s10b, pp['slide_notes'])

    # ================= SLIDE 11: CONCLUSION & LESSONS =================
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, '5. Nhận xét, Kết luận & Bài học khoa học (TV1)', 'Tiêu chí 5', 11, TOTAL,
                      'RESULTS.md, BAO_CAO_SAGE_UAV_TV1.docx, HOI_DAP.md, 48/48 unit test đạt')

    add_card(s10, 0.35, 1.08, 6.15, 3.55, 'Đóng góp chốt & Kết quả thắng (2 seed VAL + test-dev)', [
        ('Hệ thống chốt: ', 'DENS_SF + cắt lát 2×2: VAL 26,29 / 18,90, test-dev 21,31 / 12,80 (TB 2 seed, @100). Cái giá: 1,5× bước train, ~2× thời gian suy luận.'),
        ('Phần của TV1 (đo được): ', 'chọn lát mật độ +0,47 mAP VAL (cả 2 seed) nhưng +0,07 test-dev; lọc mép +0,46 VAL. Phần lớn mức tăng còn lại là SAHI và train thêm.'),
        ('Đối chiếu bài báo: ', 'phát hiện giao thức chấm khiến C0 thấp hơn bài báo 1,6 mAP; chấm cùng giao thức thì mức tăng nhờ dữ liệu của nhóm nhỏ hơn UAVGen (slide 10).'),
        ('Quy trình thực nghiệm: ', 'chia theo chuỗi video, đối chứng cùng ngân sách (C0, R1, SF_C), tiêu chí ghi trước, 2 seed, test-dev 1 lần, bootstrap.'),
    ], bg=TEAL_LIGHT, border=RGBColor(0x6E, 0xE7, 0xB7), title_col=TEAL, fs=11.5)

    add_card(s10, 6.72, 1.08, 6.26, 3.55, 'Kết quả âm, Hạn chế & Tính trung thực khoa học', [
        ('① và ③ KHÔNG vượt cái có sẵn: ', 'ngang chọn theo mật độ (theo ý tưởng FRE-DP) ở 1× và trên lát (trùng 87,2 % lát) → chẩn đoán nút thắt là độ phân giải, không phải dữ liệu.'),
        ('Giới hạn đã đo: ', 'lưới 3×3 tụt −3,1 APs; gộp cứng 32 px hại test-dev −0,8 mAP; DENS_NAIVE bão hòa ở 26,23.'),
        ('Chênh lệch VAL vs test-dev: ', 'DENS_SF vượt SF_T +0,47 trên VAL (đông 70,7 vật/ảnh) nhưng chỉ +0,07 mAP trên test-dev (thưa hơn, nhiều vật < 8 px hơn).'),
        ('Hạn chế: ', 'Copy-Paste chưa tạo ngoại hình mới như diffusion; cắt lát chậm ~2×; mới kiểm trên GFL-R50.'),
    ], bg=RED_LIGHT, border=RGBColor(0xFC, 0xA5, 0xA5), title_col=RED_DARK, fs=11.5)

    add_card(s10, 0.35, 4.82, 12.63, 2.02, 'Bài học rút ra & Hướng phát triển', [
        ('Phương pháp luận: ', 'mọi cải tiến phải qua đối chứng cùng chi phí (C0, R1, SF_C, DENS_SF), đăng ký tiêu chí trước khi chạy, lặp 2 seed và kiểm 1 lần trên test-dev.'),
        ('Hướng mở rộng: ', 'thay Copy-Paste bằng bộ sinh khuếch tán khi UAVGen công bố mã, để kiểm lại ①③ với ảnh sinh thật; chọn hệ số cắt lát thích nghi theo độ cao bay của từng ảnh.'),
    ], bg=BLUE_LIGHT, border=RGBColor(0x93, 0xC5, 0xFD), title_col=NAVY, fs=11.5)
    add_notes(s10, 'Tổng kết: hai cải tiến chính ① và ③ không vượt cách chọn theo mật độ của bài báo, em báo cáo đúng như vậy và dùng kết quả âm đó để chẩn đoán nút thắt độ phân giải. Hệ thống chốt đạt 26,29 trên VAL và 21,31 trên test-dev, nhưng phần lớn mức tăng là của SAHI và của việc train thêm; phần em tự thiết kế đo được khoảng +0,5 đến +0,9 trên VAL. Đóng góp em tin chắc nhất là quy trình thực nghiệm công bằng và việc tìm ra khác biệt giao thức chấm so với bài báo. Em xin cảm ơn thầy ạ.')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f'Saved PowerPoint deck: {out_path} ({out_path.stat().st_size:,} bytes, {len(prs.slides)} slides)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='reports/tv1/SLIDES_SAGE_UAV_TV1.pptx')
    ap.add_argument('--figs', default='reports/tv1/figs')
    a = ap.parse_args()
    build_deck(Path(a.out), Path(a.figs))


if __name__ == '__main__':
    main()
