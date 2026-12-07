"""Build the complete rubric-aligned Academic Word Report (.docx) for CS331 SAGE-UAV (TV1).

Covers all criteria in phieu_danh_gia_do_an.png (100 points):
  1 (5 pts), 2.1 (15 pts), 2.2 (5 pts), 3 (30 pts), 4.1 (10 pts), 4.2 (10 pts),
  4.3 (5 pts), 4.4 (5 pts), 5 (5 pts), plus academic references and TV2 integration placeholder.

Usage:
  python scripts/build_report_docx.py --out reports/tv1/BAO_CAO_SAGE_UAV_TV1.docx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

NAVY = RGBColor(0x16, 0x3A, 0x5F)
TEAL = RGBColor(0x06, 0x5F, 0x46)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)
RED_DARK = RGBColor(0x99, 0x1B, 0x1B)

HEX_NAVY = '163A5F'
HEX_ZEBRA = 'F3F6FA'
HEX_HI = 'ECFDF5'
HEX_CALLOUT_BG = 'F0F7FF'
HEX_CALLOUT_BORDER = '2563EB'
HEX_BORDER = 'CBD5E1'


def set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color=HEX_BORDER):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run('CS331 — Báo cáo Đồ án SAGE-UAV (Thành viên 1)   |   Trang ')
    r1.font.name = 'Times New Roman'
    r1.font.size = Pt(9.5)
    r1.font.color.rgb = MUTED
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls('w'))
    p._p.append(fld)


def add_heading_1(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="{HEX_NAVY}"/></w:pBdr>'))
    r = p.add_run(text)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = NAVY
    return p


def add_heading_2(doc, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = TEAL
    return p


def add_para(doc, text: str, bold_prefix: str = '', italic: bool = False, space_after: float = 5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = 'Times New Roman'
        rb.font.size = Pt(11.5)
        rb.font.bold = True
        rb.font.color.rgb = INK
    r = p.add_run(text)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(11.5)
    r.font.italic = italic
    r.font.color.rgb = INK
    return p


def add_bullet(doc, bold_prefix: str, text: str):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = 'Times New Roman'
        rb.font.size = Pt(11)
        rb.font.bold = True
        rb.font.color.rgb = INK
    r = p.add_run(text)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(11)
    r.font.color.rgb = INK
    return p


def add_callout(doc, title: str, body: str, bg=HEX_CALLOUT_BG, border=HEX_CALLOUT_BORDER):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_bg(cell, bg)
    set_cell_margins(cell, top=100, bottom=100, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.15
    rt = p.add_run(title + '\n')
    rt.font.name = 'Times New Roman'
    rt.font.size = Pt(11)
    rt.font.bold = True
    rt.font.color.rgb = NAVY
    rb = p.add_run(body)
    rb.font.name = 'Times New Roman'
    rb.font.size = Pt(10.5)
    rb.font.color.rgb = INK
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_formula(doc, lines: list[str]):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_bg(cell, 'F8FAFC')
    set_cell_margins(cell, top=80, bottom=80, left=180, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="12" w:space="0" w:color="64748B"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        f'</w:tcBorders>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.25
    r = p.add_run('\n'.join(lines))
    r.font.name = 'Consolas'
    r.font.size = Pt(9.8)
    r.font.color.rgb = INK
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def add_styled_table(doc, headers: list[str], rows: list[list[str]], col_widths=None, highlight_rows=None, font_size=9.5):
    highlight_rows = set(highlight_rows or [])
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_bg(cell, HEX_NAVY)
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        is_hi = i in highlight_rows
        bg = HEX_HI if is_hi else (HEX_ZEBRA if i % 2 == 1 else 'FFFFFF')
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            set_cell_bg(cell, bg)
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = 'Times New Roman'
            r.font.size = Pt(font_size)
            r.font.bold = is_hi
            r.font.color.rgb = TEAL if is_hi else INK

    if col_widths:
        for row in tbl.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Cm(w)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_figure(doc, img_path: Path, caption: str, width_cm: float = 16.0):
    assert img_path.exists(), f'Missing figure: {img_path}'
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Cm(width_cm))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(10)
    r.font.italic = True
    r.font.color.rgb = MUTED


def build_report(out_path: Path, figs_dir: Path):
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.0)
    sec.different_first_page_header_footer = True
    add_page_number_footer(sec)

    # =================== COVER PAGE ===================
    for txt, sz, bold, col, sb, sa in [
        ('ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH', 12, True, NAVY, 12, 2),
        ('TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN', 13, True, NAVY, 0, 18),
        ('BÁO CÁO ĐỒ ÁN MÔN HỌC', 15, True, TEAL, 24, 6),
        ('CS331 — THỊ GIÁC MÁY TÍNH NÂNG CAO', 13, True, INK, 0, 26),
        ('SAGE-UAV', 24, True, NAVY, 10, 6),
        ('CHỌN VÙNG DỮ LIỆU THEO KÍCH THƯỚC – LỖI VÀ HUẤN LUYỆN KHỚP THANG ĐO\nTRÊN ẢNH LÁT CẢI THIỆN PHÁT HIỆN VẬT THỂ NHỎ TRONG ẢNH UAV', 13.5, True, INK, 4, 24),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(sb)
        p.paragraph_format.space_after = Pt(sa)
        r = p.add_run(txt)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(sz)
        r.font.bold = bold
        r.font.color.rgb = col

    # Metadata box on cover
    meta_rows = [
        ['Bộ dữ liệu chuẩn', 'VisDrone2019-DET (10 lớp · 6.471 TRAIN / 548 VAL / 1.610 test-dev)'],
        ['Kiến trúc nền tảng', 'GFL–ResNet50–FPN (MMDetection 3.3.0), huấn luyện & đánh giá trên Kaggle 2×T4'],
        ['Công trình tham khảo chính', 'UAVGen (CVPR 2026), SAHI (ICIP 2022), GFL (NeurIPS 2020), NWD (2021)'],
        ['Phạm vi báo cáo này', 'Trọn bộ phần Thành viên 1 (① SC-FRS, ③ EADA, D0, Copy-Paste 3×5, cắt lát lọc mép & DENS_SF)'],
        ['Thành viên 1 (chủ trì báo cáo)', 'Nguyễn Võ An Vi  (điền MSSV tại đây)'],
        ['Thành viên 2 (phần ghép nối ②④)', 'Nguyễn Minh Triết  (điền MSSV tại đây — ghép bổ sung mục 3.6 nếu hoàn thiện)'],
        ['Giảng viên hướng dẫn', '(Điền họ tên giảng viên hướng dẫn)'],
        ['Thời gian báo cáo', 'TP. Hồ Chí Minh, tháng 12 năm 2026'],
    ]
    add_styled_table(doc, ['Hạng mục', 'Thông tin đồ án'], meta_rows, col_widths=[5.5, 11.3], font_size=10.5)

    add_callout(
        doc,
        'Tóm tắt kết quả cốt lõi phần Thành viên 1 (toàn bộ số liệu nhóm tự đo, lặp 2 seed độc lập)',
        'Mô hình nền tự huấn luyện C0 (GFL–ResNet50–FPN) đạt 21,38 mAP / 12,52 APs trên VAL theo giao thức chấm chặt của nhóm (@100 chung mọi lớp); '
        'chấm theo đúng giao thức của bài báo UAVGen (COCOeval mặc định, 100 hộp mỗi lớp) thì đạt 23,03 / 14,00, so với 24,5 / 15,4 tác giả công bố (mục 4.5). '
        'Hai cải tiến chính của TV1 (① SC-FRS, ③ EADA) KHÔNG vượt cách chọn vùng theo mật độ (theo ý tưởng FRE-DP của UAVGen): đây là kết quả âm, '
        'được dùng để chẩn đoán nút thắt độ phân giải. Hệ thống chốt DENS_SF + cắt lát 2×2 đạt VAL 26,29 / 18,90 và test-dev 21,31 / 12,80 (TB 2 seed, @100), '
        'tức +4,91 / +3,82 mAP so với C0; nhưng phần lớn mức tăng này đến từ phương pháp có sẵn (suy luận và fine-tune cắt lát của SAHI) và từ việc train thêm 50 % số bước. '
        'Phần do TV1 tự thiết kế đo được: chọn lát theo mật độ +0,47 mAP (VAL, cả 2 seed) nhưng chỉ +0,07 trên test-dev; bộ lọc mép trong +0,46 mAP (VAL). '
        'Bảng phân rã đầy đủ ở mục 4.3-C, đối chiếu bài báo ở mục 4.5.',
        bg=HEX_HI, border='059669'
    )

    doc.add_page_break()

    # =================== SECTION 1 (5 pts) ===================
    add_heading_1(doc, '1. Lý do và cơ sở thực hiện đề tài (Tiêu chí 1 — 5 điểm)')
    add_para(
        doc,
        'Phát hiện vật thể trong ảnh chụp từ máy bay không người lái (UAV) đóng vai trò nền tảng trong nhiều bài toán thực tế như tìm kiếm cứu hộ, '
        'giám sát lưu lượng giao thông đô thị, kiểm tra hạ tầng và an ninh khu vực. Khác với ảnh chụp tầm mắt thông thường (như MS-COCO), ảnh UAV '
        'được chụp ở độ cao lớn với góc nhìn nghiêng hoặc thẳng đứng, tạo ra ba thách thức lớn: (i) phần lớn vật thể có kích thước cực nhỏ, '
        '(ii) mật độ đối tượng rất dày đặc và dễ che khuất lẫn nhau, và (iii) phân bố lớp mất cân bằng mạnh.'
    )
    add_para(
        doc,
        'Thống kê D0 do nhóm tự tính trên tập VisDrone2019-DET cho thấy 60,5 % vật thể ở tập huấn luyện và 68,5 % ở tập kiểm định (VAL) thuộc nhóm '
        'vật nhỏ theo chuẩn COCO (diện tích < 32×32 điểm ảnh); riêng tập thi test-dev có tới 13,0 % vật thể siêu nhỏ (< 8×8 điểm ảnh), gấp đôi tập VAL (6,0 %). '
        'Khi huấn luyện mô hình chuẩn GFL–ResNet50–FPN từ đầu trên ảnh thật (C0), điểm tổng mAP đạt 21,38 nhưng điểm riêng cho vật nhỏ (APs) chỉ đạt 12,52 '
        '(thấp hơn gần 9 điểm; trên test-dev APs tụt xuống chỉ còn 8,44). Do đó, cải thiện độ chính xác phát hiện vật nhỏ (APs) mà không làm suy giảm '
        'độ chính xác trên vật vừa/lớn (APm, APl) là mục tiêu trọng tâm của đề tài.'
    )
    add_para(
        doc,
        'Về cơ sở khoa học, đề tài kế thừa có phê phán từ bốn công trình nghiên cứu đã công bố: GFL (Li et al., NeurIPS 2020) làm mô hình nền; '
        'UAVGen (Li et al., CVPR 2026) về tư duy chọn vùng đông vật thể để tăng cường dữ liệu; NWD (Wang et al., 2021) về khoảng cách Gaussian cho vật siêu nhỏ; '
        'và SAHI (Akyon et al., ICIP 2022) về cắt lát phóng to kết hợp tinh chỉnh trên lát. Thay vì sao chép nguyên mẫu, Thành viên 1 tập trung nhận diện rõ '
        'điểm yếu của từng công trình dưới giới hạn GPU thực tế (Kaggle 2×T4), tự thiết kế các biến đổi cụ thể, và kiểm chứng từng thành phần bằng thực nghiệm '
        'tách biến công bằng.'
    )

    # =================== SECTION 2 (15 + 5 = 20 pts) ===================
    add_heading_1(doc, '2. Phát biểu bài toán và hình minh họa (Tiêu chí 2.1 — 15 điểm & 2.2 — 5 điểm)')

    add_heading_2(doc, '2.1. Phát biểu bài toán hình thức, ràng buộc và câu hỏi nghiên cứu')
    add_para(doc, 'Bài toán phát hiện vật thể trong ảnh UAV tĩnh được phát biểu như sau:')
    add_formula(doc, [
        'Đầu vào huấn luyện : Ảnh RGB  I ∈ R^(H×W×3)  và tập nhãn thật  L = { (c_i, b_i, cr_i) }_{i=1..M}',
        '                     c_i ∈ {1, ..., 10} (10 lớp VisDrone);  b_i = (x_1, y_1, x_2, y_2);  cr_i ∈ {0, 1} (ignore/crowd)',
        'Đầu ra khi suy luận: Tập dự đoán  Ŷ = { (ĉ_j, b̂_j, s_j) }_{j=1..K},  s_j ∈ [0, 1] (độ tin cậy)',
        '                     (khi suy luận hoàn toàn KHÔNG sử dụng nhãn thật và KHÔNG chạy bộ sinh ảnh)',
        'Mục tiêu tối ưu    : Tối đa hóa APs (vật < 32×32 px) và mAP@[.5:.95] trên VAL & test-dev,',
        '                     không làm suy giảm mạnh APm, APl và giữ chi phí GPU phù hợp Kaggle 2×T4.'
    ])
    add_para(doc, 'Các ràng buộc kỷ luật khoa học bắt buộc xuyên suốt đồ án:', bold_prefix='')
    add_bullet(doc, 'Công bằng ngân sách: ', 'Ở Chặng 1, mọi biến thể dữ liệu sinh cùng cố định N = 750 ảnh ghép và tổng số bước huấn luyện T = 9.708 vòng (ảnh tổng hợp thay một phần lượt ảnh thật, giữ nguyên chi phí tính toán). Ở Chặng 2, mọi nhánh fine-tune cùng xuất phát từ một checkpoint A1-1 và học thêm đúng 4.854 vòng, có nhánh đối chứng không ảnh lát (SF_C).')
    add_bullet(doc, 'Chống rò rỉ dữ liệu: ', 'Mọi bước thống kê lỗi (③ EADA) chỉ chạy trên tập TRAIN-MONITOR tách từ TRAIN theo chuỗi video; tuyệt đối không dùng VAL hay test-dev để chọn dữ liệu hay đào lỗi.')
    add_bullet(doc, 'Giao thức đánh giá nghiêm ngặt: ', 'Chỉ chọn cấu hình trên VAL; test-dev chỉ chạy một lần duy nhất ở cuối và báo cáo đủ mọi mô hình đã chấm. Tiêu chí thắng (ví dụ APs ≥ +0,5 hoặc ≥ +0,4; mAP giảm ≤ 0,2) được ghi vào nhật ký trước khi chạy GPU; mọi chênh lệch nhỏ đều lặp trên 2 seed (2026 & 2027) để kiểm nhiễu (~±0,2 mAP).')
    add_bullet(doc, 'Bốn câu hỏi nghiên cứu (RQ1–RQ4): ',
               '(RQ1) Chọn vùng theo trọng số nhỏ–hiếm–ngữ cảnh ① SC-FRS có vượt chọn mật độ FRE-DP ở cỡ ảnh 1×? '
               '(RQ2) Phân bổ dữ liệu theo lỗi ③ EADA có cải thiện APs ở cỡ 1×? '
               '(RQ3) Nếu các biến đổi dữ liệu và gán nhãn ở 1× đều chạm trần, nút thắt thật sự có phải là độ phân giải & thang đo? '
               '(RQ4) Khi mở thang đo ~1,8× bằng cắt lát, các biến đổi riêng của TV1 (lọc mép trong, chọn lát mật độ/①③ có khám phá 25%, luật nhãn biên) đóng góp ròng bao nhiêu?')

    add_heading_2(doc, '2.2. Hình minh họa trực quan bài toán')
    add_para(
        doc,
        'Hình 1 minh họa một khung hình thực tế trong tập VisDrone VAL (1360×765 px, chứa 128 vật thể trong đó có tới 41 vật < 8 px và 41 vật 8–16 px). '
        'Khi phóng to ×6 bốn vật thể < 8 px (như người đi bộ chỉ rộng 3×7 px đến 5×11 px), ta thấy rõ vì sao mạng tích chập sâu gặp khó: sau khi ảnh được '
        'đưa vào tầng đặc trưng mịn nhất P3 của FPN (bước nhảy stride = 8), mỗi vật siêu nhỏ chỉ còn chưa tới một ô đặc trưng duy nhất.'
    )
    add_figure(doc, figs_dir / 'fig_problem_tiny_zoom.png',
               'Hình 1. Minh họa trực quan bài toán trên ảnh thật VisDrone VAL (128 vật thể) kèm phóng to ×6 bốn vật siêu nhỏ (< 8 px).',
               width_cm=16.2)

    # =================== SECTION 3 (30 pts) ===================
    add_heading_1(doc, '3. Phương pháp giải quyết và điểm khác biệt (Tiêu chí 3 — 30 điểm)')

    add_heading_2(doc, '3.1. Kiến trúc nền tảng và số liệu tham chiếu từ các bài báo gốc')
    add_bullet(doc, 'Detector GFL–ResNet50–FPN (Li et al., NeurIPS 2020): ',
               'Sử dụng xương sống ResNet-50 trích đặc trưng, tháp đặc trưng FPN (P3–P7) kết hợp ngữ cảnh đa tỷ lệ, bộ gán mẫu thích nghi ATSS và hai hàm mất mát đặc trưng: '
               '(1) Quality Focal Loss (QFL) gộp điểm phân loại với độ khít IoU thành nhãn mềm liên tục giúp điểm xếp hạng lúc NMS khớp với chất lượng khung; '
               '(2) Distribution Focal Loss (DFL) biểu diễn mỗi cạnh khung bằng một phân bố xác suất rời rạc thay vì một giá trị đơn, phù hợp với biên mờ của vật nhỏ. '
               'Số tham chiếu bài báo (PAPER-REF): 40,2 AP trên MS-COCO (lịch 1x).')
    add_bullet(doc, 'UAVGen (Li et al., CVPR 2026 — nguồn cảm hứng): ',
               'Sinh ảnh tổng hợp qua 3 khối: chọn vùng tập trung vật (FRE-DP), mô hình khuếch tán có điều kiện mẫu hình (VPC-DM: FLUX.1-dev đóng băng + ControlNet, điều kiện là nguyên mẫu thị giác và text theo vị trí; train trên 1 GPU A800), và hiệu chỉnh nhãn bằng detector Faster R-CNN. '
               'Số tham chiếu bài báo (PAPER-REF): trên VisDrone với GFL-ResNet50 đạt 24,5 → 25,9 mAP (+1,4); cùng bảng, CopyPaste cho 23,6 (−0,9), '
               'GLIGEN 24,8, GeoDiffusion 24,7, AeroGen 24,9. Giao thức tác giả: 1333×800, 12 epoch, batch 16, LR 0,005, suy luận tối đa 3000 hộp/ảnh, NMS 0,5. '
               'Mã nguồn và dữ liệu sinh chưa công bố (repo GitHub mới có README), nên nhóm không thể tái lập VPC-DM; mục 4.5 đối chiếu phần tái lập được.')
    add_bullet(doc, 'SAHI (Akyon et al., ICIP 2022) & NWD (Wang et al., 2021): ',
               'SAHI đề xuất suy luận cắt lát chồng mép (bài báo gộp bằng NMS; thư viện sahi mặc định GreedyNMM) và fine-tune trên lát (SF), báo cáo tăng +5,1..+6,8 AP50 (chỉ cắt lát) và +12,7..+14,5 AP50 (SF+SAHI) cho FCOS/VFNet/TOOD trên VisDrone test-dev (maxDets 500). '
               'NWD mô hình hóa khung bao thành Gaussian 2D để đo khoảng cách Wasserstein-2 mượt hơn IoU, báo cáo +6,7 AP trên tập AI-TOD.')

    add_heading_2(doc, '3.2. Sơ đồ tổng thể và bảng đối chiếu "Cái có sẵn → TV1 đổi gì"')
    add_figure(doc, figs_dir / 'fig_architecture_sage_uav.png',
               'Hình 2. So sánh quy trình của các bài báo gốc (UAVGen + SAHI) với hệ thống SAGE-UAV do Thành viên 1 biến đổi và kiểm chứng.',
               width_cm=16.4)

    diff_rows = [
        ['Detector nền', 'GFL–ResNet50–FPN (NeurIPS 2020)', 'Giữ nguyên để so sánh công bằng; thử thay IoU trong ATSS bằng NWD (E013)', 'Không đổi kiến trúc mạng; tách biến riêng phần dữ liệu & thang đo', 'mAP, APs, AP50'],
        ['Chọn vùng 1×', 'FRE-DP (UAVGen, Eq. 10–11): K-means tâm hộp, mỗi tâm chọn cửa sổ chứa trọn nhiều hộp nhất; mọi vật giá trị 1, không phạt cắt/trùng. Mốc A1-1 của nhóm giữ ý "đếm hộp nằm trọn" nhưng ứng viên là lưới + tâm vật, chọn tham lam có phủ (không K-means)', 'Đánh đồng xe to với vật < 8 px; dễ cắt ngang khung tạo nhãn hỏng', '① SC-FRS: trọng số nhỏ T(a) + hiếm R(c) + ngữ cảnh − phạt trùng − phạt cắt (lazy greedy)', 'Cov_tiny, cut; APs VAL (A1-3 vs A1-1)'],
        ['Phân bổ sinh 1×', 'UAVGen sinh đồng loạt; OHEM chọn ca khó trong lúc train', 'Không có phản hồi lỗi theo ô; chỉ học ca khó dễ mất đa dạng lớp', '③ EADA: đo lỗi ngoài mẫu TRAIN-MONITOR, làm mượt Beta, giữ ρ = 25% tự nhiên + trần cap', 'Recall theo ô; APs VAL (A2-2, A3)'],
        ['Bộ sinh ảnh', 'VPC-DM (FLUX.1-dev + ControlNet, train trên A800)', 'Chưa công bố mã/trọng số; không khả thi trên Kaggle T4 16 GB', 'Copy-Paste có kiểm soát trên lưới mosaic 3×5 (768×1280, giữ tỷ lệ 1,04×)', 'Giữ cố định mọi nhánh để tách biến'],
        ['Suy luận cắt lát', 'SAHI: cắt lát chồng mép; bài báo gộp bằng NMS, thư viện sahi mặc định GreedyNMM (hộp hợp, IOS 0,5)', 'Khung cụt chạm đường cắt nội bộ gây FP; gộp hộp bao ngoài làm phình box trong cảnh đông', 'Tự cài src/sliced_infer.py + lọc box chạm đường cắt nội bộ (2 px, thủ thuật phổ biến khi suy luận theo ô; nhóm tự cài và đo) + NMS 0,6', 'Ablation E019 (noedge / NMM cài lại IoU 0,6 / WBF)'],
        ['Fine-tune trên lát (SF)', 'SAHI-SF: patch cỡ ngẫu nhiên 480–640 px, dùng hết cùng ảnh gốc, không ưu tiên lát (bản tiết kiệm của nhóm SF_T: 1 lát 2×2 ngẫu nhiên/ảnh)', 'Với 1 lát/ảnh, bốc ngẫu nhiên (SF_T) dính ~273 lát rỗng, lãng phí lượt học vào góc thưa vật', 'Đối chứng SF_C cùng số bước + DENS_SF (chuyển ý tưởng mật độ của FRE-DP sang chọn lát, 25 % khám phá) + ablation nhãn biên', 'E017, E018, E020, E021 (2 seed VAL + test-dev)'],
    ]
    add_styled_table(doc, ['Khối', 'Cái có sẵn (nguồn)', 'Hạn chế quan sát', 'Biến đổi của TV1', 'Đo bằng gì'],
                     diff_rows, col_widths=[2.3, 3.3, 3.5, 4.7, 3.0], highlight_rows=[4, 5], font_size=8.8)

    add_heading_2(doc, '3.3. Cải tiến ① SC-FRS (chọn vùng có trọng số nhỏ–hiếm–ngữ cảnh)')
    add_para(
        doc,
        'Với mỗi vùng ứng viên r (256×256 px), tập vùng đã chọn S và tập vật thể mới F(r) nằm trọn trong r chưa được S bao phủ, '
        'TV1 thiết kế hàm điểm mục tiêu và trọng số từng vật thể trong src/region_scfrs.py:'
    )
    add_formula(doc, [
        'Score(r | S) = Σ_{i ∈ F(r)} w_i  +  λ_div · |C(F(r)) \\ C(S)|  −  λ_ov · max_{s ∈ S} IoU(r, s)  −  λ_cut · cut(r)',
        'w_i          = 1  +  λ_tiny · T(a_i)  +  λ_rare · R(c_i)  +  λ_ctx · ctx(i, r)',
        'T(a)         = min(1, 16 / √a)                       [độ nhỏ liên tục, mượt hơn ngưỡng cứng]',
        'R(c)         = [(1 − β) / (1 − β^{n_c})] chuẩn hóa   [effective number, Cui et al. CVPR 2019, β = 0,999]',
        'ctx(i, r)    = min(1, lề nhỏ nhất / cạnh lớn vật)    [vật nằm có lề ngữ cảnh, không ép sát mép]'
    ])
    add_para(
        doc,
        'Cơ sở lý thuyết tối ưu tổ hợp: Phần bao phủ có trọng số Σ w_i cộng thưởng lớp mới là hàm đơn điệu dưới mô-đun (monotone submodular), '
        'nên với ràng buộc chỉ số lượng, tham lam đạt tối thiểu (1 − 1/e) ≈ 63,2 % tối ưu (Nemhauser et al., 1978); code còn trần 4 vùng/ảnh (matroid laminar) nên bảo đảm đúng là ≥ 1/2 (Fisher et al., 1978, phần II), '
        'và được tăng tốc bằng hàng đợi ưu tiên lazy greedy (Minoux, 1978). Hai số hạng phạt trùng lặp (−λ_ov) và phạt cắt ngang khung (−λ_cut) '
        'phá tính submodular một cách có chủ ý để tránh sinh nhãn vỡ; tác động của chúng được kiểm chứng tách biến trực tiếp (A1-1 → A1-2 → A1-3).'
    )

    add_heading_2(doc, '3.4. Cải tiến ③ EADA (phân bổ theo lỗi ngoài mẫu có giữ đa dạng)')
    add_para(
        doc,
        'Để bộ sinh nhận phản hồi từ điểm yếu thật của detector mà không làm rò rỉ tập VAL, TV1 tách VisDrone TRAIN theo mã chuỗi video '
        '(7 chữ số đầu tên ảnh, regex ^(\\d{7})_) thành TRAIN-FIT (5.474 ảnh) và TRAIN-MONITOR (997 ảnh). Huấn luyện R0_fit trên TRAIN-FIT, '
        'sau đó dự đoán trên TRAIN-MONITOR để tính tỷ lệ lỗi làm mượt hậu nghiệm Beta cho từng ô g = (lớp c, nhóm cỡ z):'
    )
    add_formula(doc, [
        'e_g = (FN_g + 0,5 · LOC_g + CLS_g + k · ē) / (N_g + k)        (k = 10 mẫu ảo, ē = 0,46 lỗi trung bình)',
        'p_g = (1 − ρ) · min(cap, π_g · e_g^γ / Z)  +  ρ · π_g         (ρ = 0,25 giữ đa dạng tự nhiên, γ = 1)'
    ])
    add_para(
        doc,
        'Hình 3 cho thấy bản đồ lỗi e_g đo được thực tế trên TRAIN-MONITOR: các ô < 8 px và lớp hiếm (bicycle 0,97–0,98; people 0,97; pedestrian 0,95) '
        'có lỗi cực cao, trái ngược hoàn toàn với car ≥ 32 px (chỉ 0,08). Bên phải là mẫu ảnh ghép Copy-Paste 3×5 và chỉ số hình học ① SC-FRS '
        '(tăng phủ tiny từ 42,3 % → 85,3 % và cắt giảm 34 % số khung bị cắt biên so với chọn theo mật độ).'
    )
    add_figure(doc, figs_dir / 'fig_eada_heatmap_and_regions.png',
               'Hình 3. (a) Bản đồ lỗi ngoài mẫu ③ EADA trên TRAIN-MONITOR; (b) Mẫu ảnh ghép 3×5 Copy-Paste; (c) Chỉ số hình học chọn vùng trên TRAIN-FIT.',
               width_cm=16.2)

    add_heading_2(doc, '3.5. Biến đổi Chặng 2 của TV1: Suy luận lọc mép trong & Fine-tune chọn lát hướng mật độ (DENS_SF / SAGE_SF)')
    add_bullet(doc, 'Tự cài suy luận cắt lát 2×2 + Bộ lọc mép trong (src/sliced_infer.py): ',
               'Mỗi ảnh chạy 1 lượt toàn ảnh + 4 lát lưới 2×2 chồng lấn 20 % (mỗi lát qua resize 1333×800 được phóng ~1,8×, nâng diện tích vật nhỏ lên > 3× số pixel). '
               'TV1 bổ sung bộ lọc keep_mask_internal_edge: loại mọi khung dự đoán từ lát chạm trong khoảng 2 px vào 4 đường cắt nằm bên trong ảnh (vật bị cắt cụt) '
               'trước khi dời tọa độ và gộp bằng NMS theo lớp IoU 0,6 — tránh lỗi phình khung của GreedyNMM.')
    add_bullet(doc, 'Chọn lát huấn luyện hướng mật độ & hướng lỗi (src/tiles.py — DENS_SF & SAGE_SF): ',
               'Trong SAHI-SF thông thường (SF_T), mỗi ảnh TRAIN bốc ngẫu nhiên 1/4 góc lát 2×2, dẫn tới 273 lát rỗng bị bỏ phí và chỉ thu 116.917 box dương. '
               'TV1 kết nối trực tiếp ý tưởng chọn vùng của UAVGen / ① / ③ vào khâu tạo lát: với xác suất 1 − ρ = 75 %, chọn góc lát có điểm cao nhất '
               '(DENS_SF: tối đa số vật dương; SAGE_SF: tối đa tổng trọng số ① SC-FRS × lỗi ③ EADA trừ phạt cắt), và với ρ = 25 % chọn ngẫu nhiên một góc có vật '
               'để bảo toàn đa dạng nền. Kết quả CPU trên 6.471 ảnh TRAIN: 0 lát rỗng, tăng +65 % nhãn dương (193.220 vs 116.917) và +86–93 % vật tiny (< 16 px) '
               'mà giữ nguyên 4.854 vòng và ~47 phút huấn luyện!')
    add_bullet(doc, 'Khung ghép nối Thành viên 2 (② Hiệu chỉnh nhãn & ④ Lịch trộn): ',
               'Pipeline dữ liệu TV1 khóa chuẩn manifest COCO + ảnh ghép để TV2 gắn trực tiếp mô-đun ② (lọc nhãn theo kích thước & độ ổn định lật ảnh, '
               'src/sage_uav/labels.py) và ④ (trộn theo chất lượng, src/sage_uav/mixing.py). Tại thời điểm khóa thực nghiệm TV1 (04/12/2026), '
               'nhánh TV2 đã hoàn thiện unit test (28 test) và khâu chuẩn bị dữ liệu VisDrone/R1; phần TV1 được báo cáo độc lập trọn vẹn.')

    # =================== SECTION 4 (10 + 10 + 5 + 5 = 30 pts) ===================
    add_heading_1(doc, '4. Thực nghiệm: Dataset, Độ đo, Kết quả và Demo (Tiêu chí 4.1–4.4 — 30 điểm)')

    add_heading_2(doc, '4.1. Mô tả tập dữ liệu VisDrone2019-DET (Tiêu chí 4.1 — 10 điểm)')
    add_para(
        doc,
        'Toàn bộ thực nghiệm sử dụng nguyên bản VisDrone2019-DET (Zhu et al., TPAMI 2021) gồm 10 lớp đối tượng giao thông. '
        'Hai xử lý quan trọng nhóm tự cải tiến trong bộ chuyển đổi COCO (src/visdrone.py): '
        '(1) Vùng ignore (lớp 0) và lớp others (lớp 11) được giữ lại dưới dạng iscrowd = 1 nhân bản cho cả 10 lớp thay vì xóa bỏ, '
        'để dự đoán rơi vào vùng không gán nhãn không bị tính oan là báo động giả (FP) — sát bộ chấm chính thức VisDrone; '
        '(2) Tách TRAIN thành TRAIN-FIT (5.474 ảnh) và TRAIN-MONITOR (997 ảnh) theo 208 chuỗi video tách biệt hoàn toàn.'
    )

    d0_rows = [
        ['TRAIN (tổng)', '6.471', '343.204', '10.342', '53,0 / 42 / 902', '5,3 %', '20,7 %', '34,5 %', '34,0 %', '5,5 %'],
        ['  ↳ TRAIN-FIT', '5.474', '270.739', '7.641', '49,5 / 39,5 / 351', '5,1 %', '19,9 %', '33,5 %', '35,5 %', '6,1 %'],
        ['  ↳ TRAIN-MONITOR', '997', '72.465', '2.701', '72,7 / 60 / 902', '6,3 %', '23,6 %', '38,0 %', '28,5 %', '3,6 %'],
        ['VAL (chọn cấu hình)', '548', '38.759', '1.410', '70,7 / 65 / 317', '6,0 %', '24,8 %', '37,7 %', '28,7 %', '2,8 %'],
        ['Test-dev (chấm 1 lần)', '1.610', '75.102', '2.445', '46,7 / 36 / 461', '13,0 %', '23,4 %', '31,3 %', '29,1 %', '3,2 %'],
    ]
    add_styled_table(doc, ['Tập dữ liệu', 'Số ảnh', 'Vật thể', 'Ignore', 'Vật/ảnh (TB/TV/Max)', '<8px', '8–16', '16–32', '32–96', '≥96px'],
                     d0_rows, col_widths=[3.1, 1.3, 1.6, 1.3, 2.7, 1.3, 1.3, 1.4, 1.4, 1.4], highlight_rows=[3, 4], font_size=8.6)

    cls_rows = [
        ['1. pedestrian', '79.337 (23,12 %)', '8.844 (22,82 %)', '21.006 (27,97 %)', '6. truck', '12.875 (3,75 %)', '750 (1,94 %)', '2.659 (3,54 %)'],
        ['2. people', '27.059 (7,88 %)', '5.125 (13,22 %)', '6.376 (8,49 %)', '7. tricycle', '4.812 (1,40 %)', '1.045 (2,70 %)', '530 (0,71 %)'],
        ['3. bicycle', '10.480 (3,05 %)', '1.287 (3,32 %)', '1.302 (1,73 %)', '8. awning-tri.', '3.246 (0,95 %)', '532 (1,37 %)', '599 (0,80 %)'],
        ['4. car', '144.866 (42,21 %)', '14.064 (36,29 %)', '28.074 (37,38 %)', '9. bus', '5.926 (1,73 %)', '251 (0,65 %)', '2.940 (3,91 %)'],
        ['5. van', '24.956 (7,27 %)', '1.975 (5,10 %)', '5.771 (7,68 %)', '10. motor', '29.647 (8,64 %)', '4.886 (12,61 %)', '5.845 (7,78 %)'],
    ]
    add_styled_table(doc, ['Lớp (1–5)', 'TRAIN', 'VAL', 'Test-dev', 'Lớp (6–10)', 'TRAIN', 'VAL', 'Test-dev'],
                     cls_rows, col_widths=[2.1, 2.3, 2.0, 2.0, 2.1, 2.3, 2.0, 2.0], font_size=8.3)
    add_para(
        doc,
        'Nhận xét dữ liệu: Mất cân bằng lớp rất lớn (car chiếm 42,21 % so với awning-tricycle chỉ 0,95 % — tỷ lệ 44,6 : 1). '
        'Đáng chú ý, phân bố độ cao giữa VAL và test-dev khác biệt rõ: VAL có mật độ rất cao (70,7 vật/ảnh; 107/548 ảnh có > 100 vật), '
        'trong khi test-dev thưa hơn (46,7 vật/ảnh) nhưng nhiều vật siêu nhỏ hơn hẳn (13,0 % vật < 8 px so với 6,0 % trên VAL).',
        italic=True
    )
    add_figure(doc, figs_dir / 'd0_size_bins.png',
               'Hình 4. Phân bố kích thước vật thể (√diện tích) trên các tập TRAIN, VAL và test-dev (thống kê D0).',
               width_cm=14.0)

    add_heading_2(doc, '4.2. Độ đo đánh giá kết quả và phát hiện giao thức (Tiêu chí 4.2 — 10 điểm)')
    add_formula(doc, [
        'IoU(b̂, b)        = Area(b̂ ∩ b) / Area(b̂ ∪ b)          [độ chồng lấn hai khung bao]',
        'Precision (P)    = TP / (TP + FP)                       [tỷ lệ phát hiện đúng trong các báo động]',
        'Recall (R)       = TP / (TP + FN)                       [tỷ lệ vật thật được tìm thấy]',
        'AP(c, τ)         = (1 / 101) · Σ_{r ∈ {0, 0.01, ..., 1}} max_{r\' ≥ r} P_c,τ(r\')   [nội suy 101 mức recall]',
        'mAP@[.5:.95]     = trung bình AP(c, τ) trên 10 lớp c và 10 ngưỡng IoU τ ∈ {0.50, 0.55, ..., 0.95}',
        'Nhóm kích thước  : APs (diện tích < 32² px), APm (32² ≤ diện tích < 96² px), APl (diện tích ≥ 96² px)'
    ])
    add_bullet(doc, 'Phát hiện về giao thức giới hạn số hộp/ảnh (@100 vs @500): ',
               'Chuẩn COCO mặc định chỉ chấm tối đa 100 hộp/ảnh (@100), trong khi 107/548 ảnh VAL có hơn 100 vật (chiếm 38,6 % tổng vật), '
               'làm nghẽn recall. Bộ chấm chính thức của VisDrone cho phép 500 hộp/ảnh (@500). Nhóm tự cài src/eval_maxdets.py cắt top-K theo từng ảnh '
               'và tính trực tiếp từ mảng precision của pycocotools; giữ @100 làm bảng chính và báo @500 song song.')
    add_bullet(doc, 'Giao thức của bài báo khác giao thức của nhóm (phát hiện ngày 07/12): ',
               'Nhóm cắt top-K hộp mỗi ảnh TÍNH CHUNG cho 10 lớp rồi mới chấm. pycocotools/MMDetection CocoMetric mặc định áp maxDets = 100 '
               'cho TỪNG lớp trong mỗi ảnh, và UAVGen cho mô hình xuất tới 3000 hộp/ảnh, nên thực tế gần như không bị cắt. '
               'Chấm lại đúng file dự đoán cũ theo cách của bài báo, C0 tăng từ 21,38 lên 23,03 mAP mà không đổi mô hình. '
               'Vì vậy mọi so sánh với bài báo trong báo cáo này đều dùng "giao thức bài báo"; các bảng nội bộ giữ @100 của nhóm. '
               'Hai giao thức xếp hạng các mô hình giống nhau; chỉ mức tuyệt đối khác.')
    add_bullet(doc, 'Phân biệt độ đo hình học và độ đo mô hình: ',
               'Các chỉ số Cov_tiny, Cov_all, cut_boxes của ① SC-FRS chỉ phản ánh chất lượng chọn vùng trên nhãn thật (GEOMETRY), '
               'tuyệt đối không thay thế cho mAP/APs trên VAL sau khi huấn luyện detector.')

    add_heading_2(doc, '4.3. Kết quả thực nghiệm đầy đủ (Chặng 1 & Chặng 2, E001–E021 — Tiêu chí 4.3 — 5 điểm)')
    add_para(doc, 'A. Kết quả Chặng 1 — Phía dữ liệu sinh & gán nhãn ở độ phóng 1× (VAL, @100, T = 9.708 vòng):', bold_prefix='')
    s1_rows = [
        ['C0 (baseline ảnh thật)', 'Chỉ ảnh thật TRAIN', '21,38', '35,77', '12,52', 'Mốc đối chứng tự chạy'],
        ['R1 (vùng ngẫu nhiên)', '+ 750 mosaic chọn ngẫu nhiên', '21,32', '35,90', '12,69', 'Chọn vùng bừa không giúp ích'],
        ['A1-1 (mật độ theo ý tưởng FRE-DP)', '+ 750 mosaic chọn theo mật độ', '21,79', '36,50', '13,10', '+0,41 mAP / +0,58 APs vs C0 (s2027: 21,59/13,09)'],
        ['A1-3 (① SC-FRS)', '+ 750 mosaic chọn bằng ①', '21,70', '36,30', '12,99', 'Ngang A1-1 trong nhiễu seed (±0,2)'],
        ['A2-2 (③ EADA v1)', '+ 750 mosaic phân bổ theo lỗi', '21,20', '35,80', '12,60', 'Không đạt (kém R1)'],
        ['COMB-A (① + ③ v1)', 'Ghép ① và ③ ở cỡ 1×', '21,77', '36,50', '13,20', 'Ngang A1-1 trong nhiễu seed'],
        ['A3 / D1400 / NWD (ATSS)', '③ v2 · 1.400 ảnh · NWD C=28', '21,9 (NWD)', '—', '13,0', 'Đều không đạt tiêu chí (APs ≥ +0,5), kẹt trần ≈ 13'],
    ]
    add_styled_table(doc, ['Biến thể (1×)', 'Mô tả', 'mAP', 'AP50', 'APs', 'Kết luận chẩn đoán'],
                     s1_rows, col_widths=[3.4, 4.1, 1.5, 1.4, 1.4, 5.0], highlight_rows=[2], font_size=8.6)

    add_para(doc, 'B. Kiểm chứng nút thắt độ phân giải (E014), gộp kích thước (E015) và đường cong phóng to (E016):', bold_prefix='')
    add_para(
        doc,
        'Không huấn luyện lại, chỉ chạy cắt lát 2×2 chồng 20 % (~1,8×) ở E014 đã tăng APs +2,30 trên VAL (13,10 → 15,40) và +2,95 trên test-dev '
        '(8,81 → 11,76) ở cả 6 mô hình (> 10× nhiễu seed), xác nhận nút thắt là độ phân giải. Tuy nhiên E014 làm tụt APl 2–5 điểm. '
        'Thử sửa bằng gộp theo ngưỡng cứng 32 px (E015) tuy hồi APl trên VAL nhưng làm tụt test-dev 0,7–1,0 mAP do test-dev có phân bố kích thước khác (nhiều vật < 8 px hơn) '
        'nên vật vừa cũng cần phóng to ⇒ bị loại. Phóng mạnh hơn lên lưới 3×3 (~2,6×, E016) làm APs rớt nặng 15,4 → 12,3 trên cả 2 seed vì '
        'lệch thang đo lúc huấn luyện (Hình 5).'
    )
    add_figure(doc, figs_dir / 'zoom_curve.png',
               'Hình 5. Đường cong APs và mAP theo hệ số phóng (1× → 1,8× → 2,6×): phóng quá làm hại; fine-tune trên lát (SF_T) vượt mạnh đối chứng SF_C.',
               width_cm=15.4)

    add_para(doc, 'C. Đột phá khớp thang đo & Ablation biến đổi riêng của TV1 (E017–E021, đủ 2 seed VAL + test-dev 1 lần):', bold_prefix='')
    s2_rows = [
        ['C0 (toàn ảnh, 1 seed)', '21,38 / 12,52 / 40,73', '23,06 / 14,02', '17,49 / 8,44 / 34,17', '18,32 / 9,18'],
        ['A1-1 + cắt lát 2×2 (E014)', '22,49 / 15,43 / 35,22', '25,63 / 18,58', '19,48 / 11,70 / 29,58', '21,08 / 13,21'],
        ['SF_C (đối chứng, không lát)', '23,85 / 16,65 / 36,44', '27,08 / 19,93', '20,07 / 12,29 / 31,36', '21,70 / 13,83'],
        ['SF_T (random, iscrowd 0,5)', '25,82 / 18,27 / 40,60', '29,21 / 21,83', '21,24 / 12,69 / 35,93', '22,87 / 14,29'],
        ['SF_NAIVE (random, naive 0,1)', '26,18 / 18,63 / 41,85', '29,50 / 22,07', '21,29 / 12,80 / 35,26', '22,92 / 14,41'],
        ['SAGE_SF (①+③, ρ=0,25)', '26,26 / 18,87 / 42,39', '29,67 / 22,50', '21,28 / 12,84 / 37,17', '22,92 / 14,47'],
        ['DENS_SF (mật độ, ρ=0,25) ★', '26,29 / 18,90 / 41,63', '29,66 / 22,41', '21,31 / 12,80 / 37,55', '22,94 / 14,40'],
        ['DENS_NAIVE (ghép E021)', '26,23 / 18,83 / 41,00', '29,67 / 22,41', '(không chạy — bão hòa VAL)', '—'],
    ]
    add_styled_table(doc, ['Mô hình (TB 2 seed, cắt lát 2×2)', 'VAL @100 (mAP/APs/APl)', 'VAL @500 (mAP/APs)', 'Test-dev @100 (mAP/APs/APl)', 'Test-dev @500'],
                     s2_rows, col_widths=[4.4, 3.3, 2.7, 3.8, 2.6], highlight_rows=[6], font_size=8.6)

    add_para(doc, 'Phân rã con số +4,91 mAP (VAL) / +3,82 mAP (test-dev): phần nào là của ai?', bold_prefix='')
    add_para(
        doc,
        'Mức tăng từ C0 tới DENS_SF + cắt lát là tổng của năm bước, mỗi bước đã có đối chứng riêng. Bảng dưới tách từng bước (TB 2 seed khi có, @100) '
        'và ghi rõ nguồn gốc phương pháp. Hai lưu ý về chi phí: cấu hình chốt dùng 1,5× số bước huấn luyện của C0 (9.708 + 4.854) '
        'và khoảng 2× thời gian suy luận (5 lượt qua mạng thay vì 1).'
    )
    wf_rows = [
        ['C0 → A1-1', 'Thêm 750 mosaic chọn vùng theo mật độ', '+0,31 / +0,58', '+0,09 / +0,28', 'Ý tưởng FRE-DP (UAVGen); bộ sinh Copy-Paste'],
        ['→ + cắt lát 2×2 khi suy luận', 'Không train lại', '+0,80 / +2,33', '+1,90 / +2,98', 'SAHI (có sẵn); trong đó lọc mép của nhóm +0,46 (VAL)'],
        ['→ SF_C', 'Train thêm 4.854 vòng trên ảnh toàn cảnh', '+1,36 / +1,22', '+0,59 / +0,59', 'Chỉ do train lâu hơn (đối chứng)'],
        ['→ SF_T', 'Thay bằng fine-tune trên lát ngẫu nhiên', '+1,97 / +1,62', '+1,17 / +0,40', 'SAHI-SF (có sẵn)'],
        ['→ DENS_SF', 'Chọn lát theo mật độ, 25 % khám phá', '+0,47 / +0,63', '+0,07 / +0,11', 'TV1 (chuyển FRE-DP sang chọn lát)'],
        ['Tổng', '', '+4,91 / +6,38', '+3,82 / +4,36', ''],
    ]
    add_styled_table(doc, ['Bước', 'Thay đổi', 'VAL mAP / APs', 'Test-dev mAP / APs', 'Nguồn gốc'],
                     wf_rows, col_widths=[3.2, 4.3, 2.4, 2.6, 4.3], highlight_rows=[4], font_size=8.6)
    add_para(
        doc,
        'Đọc bảng: phần tăng đáng kể nhất đến từ SAHI (cắt lát khi suy luận và khi fine-tune) và từ việc train thêm. Phần do TV1 tự thiết kế có ý nghĩa trên VAL '
        '(chọn lát mật độ +0,47 cả 2 seed, lọc mép +0,46) nhưng trên test-dev, chọn lát mật độ chỉ còn +0,07 mAP, nằm trong nhiễu. '
        'Nhóm vì vậy trình bày đóng góp của TV1 là "chuyển và kiểm chứng" (đưa SAHI vào GFL trên VisDrone với đối chứng đầy đủ, '
        'chuyển ý tưởng mật độ sang chọn lát, lọc mép), không phải một phương pháp mới vượt bài báo.',
        italic=True
    )

    e19_rows = [
        ['NMS 0,6 + lọc mép 2 px [mặc định TV1]', '25,82 / 27,19 / 18,21', '25,82 / 27,15 / 18,32', '25,82 / 18,27', 'Mốc mặc định'],
        ['Tắt lọc mép trong (sliced_noedge)', '25,37 / 26,76 / 17,89', '25,35 / 26,49 / 18,05', '25,36 / 17,97', '−0,46 mAP / −0,30 APs (chứng minh bộ lọc TV1)'],
        ['GreedyNMM cài lại (hộp bao ngoài, IoU ≥ 0,6)', '22,67 / 22,15 / 16,15', '22,76 / 22,28 / 16,59', '22,72 / 16,37', '−3,10 mAP / −4,95 AP75 (hộp bao phình box). SAHI mặc định dùng IOS 0,5, chưa thử'],
        ['Weighted Boxes Fusion (WBF)', '25,88 / 27,08 / 18,17', '25,93 / 27,10 / 18,50', '25,91 / 18,34', '+0,09 mAP (dưới ngưỡng +0,3 → giữ NMS)'],
    ]
    add_styled_table(doc, ['Ablation suy luận E019 (trên SF_T, VAL @100)', 's2026 (mAP/AP75/APs)', 's2027 (mAP/AP75/APs)', 'TB 2 seed', 'Kết luận'],
                     e19_rows, col_widths=[4.5, 3.1, 3.1, 2.2, 3.9], highlight_rows=[0], font_size=8.4)

    add_figure(doc, figs_dir / 'sf_ablation_2seed.png',
               'Hình 6. Tổng hợp tách biến đủ 2 seed trên VAL (@100): (a) Tiến trình C0 → DENS_SF★ & điểm bão hòa E021; (b) Ablation suy luận E019.',
               width_cm=16.2)

    add_para(doc, 'D. Phân tích định tính & cơ chế giảm báo động giả trên 11 ảnh demo (score ≥ 0,30, IoU ≥ 0,50):', bold_prefix='')
    add_para(
        doc,
        'Trên 11 ảnh VAL có nhiều vật siêu nhỏ: A1-1 toàn ảnh đạt TP 811 / FP 762 / FN 1.081; A1-1 + cắt lát kéo TP lên 1.127 nhưng khiến FP bùng nổ lên 1.711; '
        'SF_T cắt lát cắt giảm 19,5 % FP (1.711 → 1.378); và cấu hình chốt DENS_SF đạt TP 1.122 / FP 1.363 / FN 770 — vừa giảm 20,3 % FP so với SAHI thường '
        '(riêng nhóm < 8 px giảm 54 % FP: 78 → 36), vừa giữ trọn 99,6 % lượng phát hiện đúng và gỡ lại +16 TP so với SF_T. Hình 7 minh họa cả ca thắng rõ nét '
        'lẫn ca hạn chế trung thực (ảnh bay rất cao có 49 vật < 8 px vẫn còn nhiều FN).'
    )
    add_figure(doc, figs_dir / 'fig_qualitative_compare.png',
               'Hình 7. So sánh trực quan dự đoán trên ảnh VAL thật: ca thắng (trên, giảm 32 % FP) và ca hạn chế ở ảnh có vật rất nhỏ (dưới).',
               width_cm=16.2)

    add_heading_2(doc, '4.4. Chương trình Demo và thực nghiệm ngoài tài liệu tham khảo (Tiêu chí 4.4 — 5 điểm)')
    add_bullet(doc, 'Ứng dụng Demo tương tác chạy CPU trên laptop (demo/app.py, Gradio 6): ',
               'Gồm 5 tab đầy đủ, chạy hoàn toàn offline từ dữ liệu đã tính sẵn không cần GPU: '
               '(1) Ảnh & nhãn thật kèm phóng to ×4 vật < 8 px; (2) Bảng & biểu đồ độ phủ hình học 4 cách chọn vùng ①; '
               '(3) Bản đồ nhiệt tỷ lệ lỗi ③ EADA trên TRAIN-MONITOR; (4) Xem ảnh ghép Copy-Paste 3×5 theo seed; '
               '(5) So sánh song song hai mô hình bất kỳ (mặc định C0 vs DENS_SF chốt cuối) kèm đếm TP/FP/FN trực tiếp, bảng AP toàn VAL và nút xuất báo cáo JSON.')
    add_bullet(doc, 'Thực nghiệm mở rộng ngoài bài báo gốc do TV1 tự đề xuất: ',
               '(i) Đường cong hệ số phóng 1× / 1,8× / 2,6× chứng minh lợi ích không đơn điệu (E016); '
               '(ii) Gộp theo kích thước cứng 32 px và phân tích lệch phân bố độ cao VAL vs test-dev (E015); '
               '(iii) Tách biến lọc mép trong + NMS vs GreedyNMM vs WBF trên 2 seed (E019); '
               '(iv) Chuyển ý tưởng chọn vùng mật độ & ①+③ sang chọn lát huấn luyện SF (DENS_SF / SAGE_SF / SF_NAIVE / DENS_NAIVE, E018–E021).')

    # =================== SECTION 4.5: paper protocol / reproduction ===================
    pp_path = figs_dir.parent / 'paper_protocol.json'
    pp_conclusion = 'Chưa có số đối chiếu (thiếu reports/tv1/paper_protocol.json).'
    if pp_path.is_file():
        pp = json.loads(pp_path.read_text(encoding='utf-8'))
        pp_conclusion = pp['conclusion']
        add_heading_2(doc, '4.5. Tái lập giao thức UAVGen và đối chiếu cùng điều kiện với bài báo')
        add_para(
            doc,
            'Để trả lời câu hỏi "phương pháp của nhóm so với bài báo gốc ra sao", nhóm đưa toàn bộ phép đo về cùng giao thức của UAVGen: '
            'cùng GFL-ResNet50-FPN, 1333×800, 12 epoch; chấm bằng COCOeval mặc định (100 hộp mỗi lớp, mô hình không bị cắt số hộp); '
            'trên VAL 548 ảnh; một lượt suy luận toàn ảnh như bài báo. Các số của bài báo vẫn là PAPER-REF (khác máy, khác seed, tác giả không công bố cấu hình).'
        )
        add_para(doc, 'A. Tái lập baseline "Real only":', bold_prefix='')
        add_styled_table(doc, pp['repro_headers'], pp['repro_rows'], font_size=8.6,
                         col_widths=[4.6, 2.0, 1.6, 1.6, 1.6, 6.0], highlight_rows=pp.get('repro_hi', []))
        add_para(doc, pp['repro_note'], italic=True)
        add_para(doc, 'B. Đặt kết quả của nhóm cạnh Bảng 1 của UAVGen (VAL, giao thức bài báo, một lượt suy luận):', bold_prefix='')
        add_styled_table(doc, pp['table1_headers'], pp['table1_rows'], font_size=8.4,
                         col_widths=[4.4, 1.5, 1.5, 1.5, 1.5, 2.0, 5.0], highlight_rows=pp.get('table1_hi', []))
        add_para(doc, pp['table1_note'], italic=True)
        add_para(doc, 'C. Kiểm định thống kê các chênh lệch chính (bootstrap ghép cặp theo ảnh, 1.000 lần lấy mẫu lại, giao thức bài báo):', bold_prefix='')
        add_styled_table(doc, pp['boot_headers'], pp['boot_rows'], font_size=8.4,
                         col_widths=[5.0, 1.6, 3.4, 3.4, 3.4])
        add_para(doc, pp['boot_note'], italic=True)

    # =================== SECTION 5 (5 pts) ===================
    add_heading_1(doc, '5. Nhận xét, hạn chế và kết luận (Tiêu chí 5 — 5 điểm)')
    add_bullet(doc, 'Trả lời thẳng câu hỏi "① và ③ có tốt hơn cái có sẵn không": ',
               'Không. Ở cùng ngân sách, ① SC-FRS và ③ EADA ngang cách chọn theo mật độ (theo ý tưởng FRE-DP của UAVGen) trong phạm vi nhiễu seed, ở cả thang 1× lẫn trên lát '
               '(SAGE_SF ≈ DENS_SF vì trùng 87,2 % lát). Mật độ thì thắng ngẫu nhiên: ở 1× (A1-1 > R1) và trên lát VAL (DENS_SF > SF_T +0,47 mAP cả 2 seed), '
               'nhưng trên test-dev chênh lệch trên lát chỉ còn +0,07. Kết quả âm này có giá trị chẩn đoán: thêm dữ liệu vật nhỏ không bù được việc mỗi vật quá ít pixel ở tầng P3.')
    add_bullet(doc, 'Đối chiếu với bài báo UAVGen: ',
               pp_conclusion)
    add_bullet(doc, 'Giá trị của chuỗi kết quả âm (báo cáo trung thực): ',
               '①/③/NWD ở 1× chạm trần APs ≈ 13 giúp phát hiện nút thắt độ phân giải; E015 cho thấy ngưỡng pixel cứng không tổng quát sang tập có phân bố kích thước khác; '
               'E016 chỉ ra giới hạn lệch thang đo ở lưới 3×3; E019 chứng minh GreedyNMM phình box (−3,10 mAP); E018a & E021 cho thấy nhãn biên naive giúp lát ngẫu nhiên '
               'nhưng bão hòa khi lát mật độ đã đủ dày (~193 nghìn box/lượt).')
    add_bullet(doc, 'Nhận xét thẳng thắn về độ chênh VAL vs test-dev & Hạn chế: ',
               'Trên test-dev, mức tăng tổng của DENS_SF so với C0 vẫn rất lớn (+3,82 mAP / +4,36 APs), nhưng chênh ròng của DENS_SF so với SF_T thu hẹp còn +0,07 mAP / +0,11 APs '
               '(riêng APl tăng mạnh +1,62: 35,93 → 37,55), khớp D0 vì test-dev thưa hơn và nhiều vật < 8 px hơn VAL. Hạn chế còn lại: bộ sinh Copy-Paste chưa tạo ngoại hình mới như diffusion; '
               'suy luận cắt lát chậm hơn ~2×; kết luận mới kiểm chứng trên họ GFL–ResNet50–FPN.')
    add_bullet(doc, 'Kết luận chốt TV1: ',
               'Hệ thống DENS_SF + cắt lát 2×2 (lọc mép 2 px + NMS 0,6) đạt 26,29 mAP / 18,90 APs trên VAL và 21,31 / 12,80 trên test-dev (@100, TB 2 seed), '
               'so với 21,38 / 12,52 và 17,49 / 8,44 của C0. Cái giá: 1,5× số bước huấn luyện và khoảng 2× thời gian suy luận. '
               'Phần lớn mức tăng là của SAHI và của việc train thêm (bảng phân rã mục 4.3-C); phần do TV1 tự thiết kế là +0,5…+0,9 mAP trên VAL và gần như bằng 0 trên test-dev. '
               'Đóng góp đáng tin nhất của TV1 là quy trình thực nghiệm: giao thức chống rò rỉ, đối chứng cùng ngân sách, tiêu chí đăng ký trước, '
               'chuỗi kết quả âm có cơ chế, và phát hiện khác biệt giao thức chấm khiến baseline thấp hơn bài báo 1,6 mAP.')

    # =================== SECTION 6: REFERENCES ===================
    add_heading_1(doc, '6. Tài liệu tham khảo')
    refs = [
        '[1] Li et al., "Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection (UAVGen)", CVPR 2026.',
        '[2] Akyon, Altinuc, Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)", IEEE ICIP 2022 (arXiv:2202.06934).',
        '[3] Li et al., "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection (GFL)", NeurIPS 2020.',
        '[4] Zhu et al., "Detection and Tracking Meet Drones Challenge (VisDrone)", IEEE TPAMI, 2021.',
        '[5] Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection (NWD)", arXiv:2110.13389, 2021.',
        '[6] Cui et al., "Class-Balanced Loss Based on Effective Number of Samples", CVPR 2019.',
        '[7] Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation", CVPR 2021.',
        '[8] Shrivastava et al., "Training Region-based Object Detectors with Online Hard Example Mining (OHEM)", CVPR 2016.',
        '[9] Nemhauser, Wolsey, Fisher, "An analysis of approximations for maximizing submodular set functions—I", Mathematical Programming, 1978; Minoux, "Accelerated greedy algorithms", 1978.',
        '[10] Fisher, Nemhauser, Wolsey, "An analysis of approximations for maximizing submodular set functions—II", Mathematical Programming Study 8, 1978 (tham lam trên matroid: bảo đảm 1/2).',
        '[11] Solovyev, Wang, Gabruseva, "Weighted boxes fusion: Ensembling boxes from different object detection models", Image and Vision Computing, 2021.',
        '[12] VisDrone Team, "VisDrone2018-DET-toolkit" (evalDET.m, utils/calcAccuracy.m: AP với maxDets = 500), github.com/VisDrone/VisDrone2018-DET-toolkit.',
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
    print(f'Saved Word report: {out_path} ({out_path.stat().st_size:,} bytes)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='reports/tv1/BAO_CAO_SAGE_UAV_TV1.docx')
    ap.add_argument('--figs', default='reports/tv1/figs')
    a = ap.parse_args()
    build_report(Path(a.out), Path(a.figs))


if __name__ == '__main__':
    main()
