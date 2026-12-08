"""Assemble reports/tv1/paper_protocol.json (section 4.5 of the TV1 report + slide 10) from measured files.

Inputs (all produced on CPU from saved COCO-format detections, see LICH_SU E027-E029):
  --rescore   lines "<dir> <split> <mode> {json}" from eval_paper_protocol.py
              (json keys 'ours@100' and 'paper(100/class)', each [mAP, AP50, AP75, APs, APm, APl])
  --boot      lines "<pair_id> {json}" from paired_bootstrap.py
Numbers of UAVGen are PAPER-REF (Table 1 of arXiv 2604.02966); everything else is measured by the group.
"""
import argparse
import json
from pathlib import Path

PAPER = [  # name, mAP, AP50, AP75, APs  (UAVGen Table 1, VisDrone, GFL-R50)
    ('Real only', 24.5, 42.1, 24.5, 15.4), ('CopyPaste', 23.6, 41.0, 23.5, 14.7), ('GLIGEN', 24.8, 43.0, 24.6, 15.6),
    ('GeoDiffusion', 24.7, 42.9, 24.7, 15.4), ('AeroGen', 24.9, 43.3, 24.5, 15.6), ('UAVGen', 25.9, 44.8, 26.0, 16.7)]

BOOT_LABEL = {
    'V_R1_vs_C0': ('R1 − C0 (Copy-Paste vùng ngẫu nhiên)', 'VAL full'),
    'V_A11_vs_C0': ('A1-1 − C0 (mosaic mật độ, s2026)', 'VAL full'),
    'V_A11s27_vs_C0': ('A1-1 s2027 − C0', 'VAL full'),
    'V_A13_vs_A11': ('A1-3 (① SC-FRS) − A1-1', 'VAL full'),
    'V_C0sliced_vs_full': ('C0 cắt lát − C0 toàn ảnh (SAHI)', 'VAL'),
    'V_SFT_vs_SFC': ('SF_T − SF_C (fine-tune trên lát), s2026', 'VAL sliced'),
    'V_SFT_vs_SFC_s27': ('SF_T − SF_C, s2027', 'VAL sliced'),
    'V_DENS_vs_SFT': ('DENS_SF − SF_T (chọn lát mật độ), s2026', 'VAL sliced'),
    'V_DENS_vs_SFT_s27': ('DENS_SF − SF_T, s2027', 'VAL sliced'),
    'T_A11_vs_C0': ('A1-1 − C0', 'test-dev full'),
    'T_SFT_vs_SFC': ('SF_T − SF_C, s2026', 'test-dev sliced'),
    'T_DENS_vs_SFT': ('DENS_SF − SF_T, s2026', 'test-dev sliced'),
    'T_DENS_vs_SFT_s27': ('DENS_SF − SF_T, s2027', 'test-dev sliced'),
    'V_LITE_vs_C0': ('LITE_DENS − C0 (cùng ngân sách, 1 lượt)', 'VAL full'),
    'V_LITE_vs_A11': ('LITE_DENS − A1-1', 'VAL full'),
    'T_LITE_vs_C0': ('LITE_DENS − C0', 'test-dev full'),
    'V_C0s27_vs_C0': ('C0 s2027 − C0 s2026 (nhiễu seed baseline)', 'VAL full'),
    'V_PLR_vs_C0': ('C0_PLR (LR bài báo) − C0', 'VAL full'),
    'V_LITE_vs_C0s27': ('LITE_DENS − C0 s2027', 'VAL full'),
    'V_LITEsl_vs_C0sl': ('LITE_DENS − C0, cả hai cắt lát (hậu kiểm)', 'VAL sliced'),
}


def f(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',')


def sg(x, d=2):
    return ('+' if x >= 0 else '−') + f(abs(x), d)


def load_rescore(paths):
    out = {}
    for p in paths:
        for line in Path(p).read_text(encoding='utf-8').splitlines():
            parts = line.split(' ', 3)
            if len(parts) < 4 or 'MISSING' in parts[3]:
                continue
            d, split, mode, js = parts
            name = d.rstrip('/').split('/')[-1]
            out[(name, split, mode)] = json.loads(js)['paper(100/class)']
    return out


def load_boot(paths):
    out = {}
    for p in paths:
        for line in Path(p).read_text(encoding='utf-8').splitlines():
            if not line.strip() or '{' not in line:
                continue
            k, js = line.split(' ', 1)
            try:
                out[k] = json.loads(js)
            except json.JSONDecodeError:
                pass
    return out


def mean(rows):
    return [sum(c) / len(c) for c in zip(*rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rescore', nargs='+', required=True)
    ap.add_argument('--boot', nargs='+', required=True)
    ap.add_argument('--out', default='reports/tv1/paper_protocol.json')
    a = ap.parse_args()
    R, B = load_rescore(a.rescore), load_boot(a.boot)
    g = lambda n, s='val', m='full': R.get((n, s, m))

    # ---- A. baseline reproduction ----
    c0_seeds = [x for x in (g('C0'), g('C0_s2027')) if x]
    c0 = mean(c0_seeds)
    repro_rows = [
        ['UAVGen "Real only" (PAPER-REF)', 'bài báo', '24,5', '42,1', '15,4', '8×RTX 3080Ti, batch 16, LR 0,005, 12 epoch, 1333×800'],
        ['C0, giao thức nhóm (@100 chung 10 lớp)', 'E004', '21,38', '35,77', '12,52', 'Cùng mô hình, chỉ khác cách chấm'],
        ['C0 s2026, giao thức bài báo', 'E027', f(g('C0')[0]), f(g('C0')[1]), f(g('C0')[3]), 'Chấm lại đúng file dự đoán cũ'],
    ]
    if g('C0_s2027'):
        x = g('C0_s2027')
        repro_rows.append(['C0 s2027, giao thức bài báo', 'E028 (K44)', f(x[0]), f(x[1]), f(x[3]), 'Seed thứ hai của baseline'])
    if g('C0_PLR'):
        x = g('C0_PLR')
        repro_rows.append(['C0_PLR: LR của bài báo (0,005 @ batch 16)', 'E028 (K43)', f(x[0]), f(x[1]), f(x[3]),
                           f'Khoảng cách tới 24,5: {sg(x[0] - 24.5)}'])
    best = max([r for r in (g('C0'), g('C0_s2027'), g('C0_PLR')) if r], key=lambda r: r[0])
    gap = 24.5 - best[0]
    repro_note = (f'Chỉ riêng việc chấm theo đúng giao thức của bài báo đã thu hẹp khoảng cách từ 3,12 xuống {f(24.5 - g("C0")[0])} mAP. '
                  f'Baseline tốt nhất nhóm đo được đạt {f(best[0])} mAP, cách số công bố {f(gap)} mAP. '
                  + ('Nằm trong ±0,5 nên coi là đã tái lập baseline của bài báo. ' if gap <= 0.5 else
                     'Chưa tái lập được: đổi LR về đúng LR mỗi ảnh của bài báo (C0_PLR) còn làm giảm, nên LR không phải nguyên nhân. '
                     'Phần chênh còn lại chưa giải thích được; ứng viên chưa kiểm: batch 16 trên 8 GPU so với batch 8 trên 2×T4, cách xử lý vùng ignore/crowd, '
                     'và tập chấm của bài báo (bài ghi 1.580 ảnh test, trùng số ảnh test-challenge). ')
                  + 'Thêm NMS 0,5 như bài báo chỉ đổi −0,1; ở chế độ toàn ảnh không ảnh nào chạm trần hộp, nên trần 3000 hộp/ảnh không tạo khác biệt (E030 chạy lại đúng NMS 0,5 + trần 3000 trên GPU: C0 23,04). Riêng cắt lát thì 453–523/548 ảnh vượt 500 hộp: số cắt lát đúng giao thức xem reports/group/E030_UAVGEN_COST_COMPARE.md.')

    # ---- B. table 1 analogue ----
    t1 = [[f'{n} (PAPER-REF)', f(m, 1), f(a5, 1), f(a7, 1), f(s, 1), '—' if n == 'Real only' else sg(m - 24.5, 1), 'UAVGen, Bảng 1']
          for n, m, a5, a7, s in PAPER]
    hi = [len(t1) - 1]

    def ours(label, rows, note):
        rows = [r for r in rows if r]
        if not rows:
            return
        x = mean(rows)
        t1.append([label, f(x[0]), f(x[1]), f(x[2]), f(x[3]), sg(x[0] - c0[0]), note])

    ours(f'C0 nhóm (ảnh thật{", TB 2 seed" if len(c0_seeds) == 2 else ""})', c0_seeds, 'mốc so sánh của nhóm')
    ours('R1: Copy-Paste, vùng ngẫu nhiên', [g('R1')], '750 mosaic, cùng 9.708 vòng')
    ours('A1-1: Copy-Paste, vùng mật độ theo ý tưởng FRE-DP (TB 2 seed)', [g('A1_1'), g('A1_1_s2027')], 'tái lập ý tưởng FRE-DP')
    ours('A1-3: ① SC-FRS', [g('A1_3')], 'cải tiến ① của TV1')
    ours('COMB-A: ① + ③', [g('COMB_A')], 'cải tiến ①+③ của TV1')
    if g('LITE_DENS'):
        hi.append(len(t1))
        ours('LITE_DENS: mosaic mật độ + lát mật độ, train từ đầu', [g('LITE_DENS')], 'cùng ngân sách 9.708 vòng, 1 lượt suy luận')
    t1_note = ('Các hàng của nhóm cùng giao thức chấm và cùng 1 lượt suy luận như bài báo; Δ của nhóm tính so với C0 của nhóm, Δ của bài báo tính so với "Real only" của bài báo. '
               'Chỉ nên so Δ (mức tăng tương đối), không so số tuyệt đối, vì baseline hai bên chưa trùng nhau và bài báo chỉ có 1 lần chạy. '
               'Hệ thống cắt lát (DENS_SF) không đưa vào bảng này vì tốn 1,5× bước train và ~2× thời gian suy luận, khác điều kiện của Bảng 1.')

    # ---- C. bootstrap ----
    boot_rows = []
    for k, (lab, where) in BOOT_LABEL.items():
        if k not in B:
            continue
        b = B[k]
        verdict = 'khác 0 (95 %)' if (b['mAP']['ci95'][0] > 0 or b['mAP']['ci95'][1] < 0) else 'chưa phân biệt được với 0'
        boot_rows.append([lab, where, f"{sg(b['mAP']['delta'])} [{f(b['mAP']['ci95'][0])}; {f(b['mAP']['ci95'][1])}]",
                          f"{sg(b['APs']['delta'])} [{f(b['APs']['ci95'][0])}; {f(b['APs']['ci95'][1])}]", verdict])
    boot_note = ('Khoảng tin cậy 95 % theo phân vị bootstrap, lấy mẫu lại ảnh của tập đánh giá (cùng tập ảnh cho hai mô hình). '
                 'Khoảng này chỉ phản ánh sai số do chọn ảnh, không phản ánh dao động do seed huấn luyện (đo riêng bằng 2 seed, khoảng ±0,2). '
                 'Một chênh lệch được coi là có thật khi khoảng tin cậy không chứa 0 VÀ cùng chiều ở cả hai seed.')

    # ---- conclusion + slide ----
    lite = g('LITE_DENS')
    a11 = mean([r for r in (g('A1_1'), g('A1_1_s2027')) if r])
    d_a11 = a11[0] - c0[0]
    concl = (f'Cùng giao thức chấm, cùng detector và cùng ngân sách, chọn vùng theo mật độ với bộ sinh Copy-Paste cho {sg(d_a11)} mAP so với C0, '
             f'tốt hơn CopyPaste trong bài báo (−0,9) và ngang AeroGen (+0,4), nhưng thấp hơn UAVGen (+1,4) vốn dùng bộ sinh khuếch tán FLUX. ')
    if lite:
        d = lite[0] - c0[0]
        concl += (f'Biến thể "UAVGen-lite" của nhóm (LITE_DENS: thay ảnh sinh bằng vùng trọng tâm phóng to lấy từ ảnh thật, train từ đầu cùng ngân sách) đạt {sg(d)} mAP '
                  + (', tức vượt mức tăng của UAVGen mà không cần GPU A800. ' if d >= 1.4 else
                     ', tương đương mức tăng của UAVGen mà không cần GPU A800. ' if d >= 1.0 else
                     ', chưa đạt mức tăng của UAVGen (kết quả âm theo tiêu chí đăng ký trước E028). '))
        ls = g('LITE_DENS', 'val', 'sliced')
        c0s = mean([r for r in (g('C0', 'val', 'sliced'), g('C0_s2027', 'val', 'sliced')) if r])
        if ls:
            concl += (f'Quan sát hậu kiểm (không phải tiêu chí đăng ký): khi suy luận cắt lát 2×2, LITE_DENS đạt {f(ls[0])} so với {f(c0s[0])} của C0 '
                      f'({sg(ls[0] - c0s[0])}), tức dữ liệu lát chỉ phát huy khi thang đo lúc suy luận khớp lúc train; đổi lại tốn 5 lượt suy luận. ')
    concl += f'Baseline của nhóm theo giao thức bài báo đạt {f(best[0])} so với 24,5 công bố.'
    st_rows = [['UAVGen Real only → UAVGen (PAPER-REF)', '24,5 → 25,9', '+1,4', 'bài báo'],
               ['CopyPaste (PAPER-REF)', '23,6', '−0,9', 'bài báo'],
               ['AeroGen (PAPER-REF)', '24,9', '+0,4', 'bài báo'],
               [f'C0 nhóm', f(c0[0]), '—', 'nhóm'],
               ['R1 Copy-Paste ngẫu nhiên', f(g('R1')[0]), sg(g('R1')[0] - c0[0]), 'nhóm'],
               ['A1-1 Copy-Paste mật độ (2 seed)', f(a11[0]), sg(d_a11), 'nhóm']]
    st_hi = [0]
    if lite:
        st_rows.append(['LITE_DENS (lát mật độ, cùng ngân sách)', f(lite[0]), sg(lite[0] - c0[0]), 'nhóm'])
        st_hi.append(len(st_rows) - 1)
    bullets = [
        ('Cùng giao thức với bài báo: ', f'C0 của nhóm 21,38 (cách chấm cũ) → {f(g("C0")[0])} (cách chấm của bài báo); baseline tốt nhất {f(best[0])} so với 24,5 công bố.'),
        ('Mức tăng nhờ dữ liệu (1 lượt suy luận, cùng ngân sách): ', f'nhóm {sg(d_a11)} (A1-1)' + (f', {sg(lite[0] - c0[0])} (LITE_DENS)' if lite else '') + ' so với UAVGen +1,4 dùng bộ sinh khuếch tán FLUX.1-dev.'),
        ('Con số 26,29 / 21,31 là của cả hệ thống: ', 'phần lớn đến từ SAHI và train thêm 50 % bước; phần TV1 tự thiết kế +0,47 VAL / +0,07 test-dev.'),
    ]
    notes = ('Slide này trả lời câu hỏi công bằng. Bên trái là Bảng 1 của UAVGen đặt cạnh kết quả của nhóm, cùng giao thức chấm và cùng một lượt suy luận; chỉ nên so mức tăng. '
             'Bên phải là phân rã con số 4,91: phần lớn là SAHI và train thêm, phần em tự thiết kế là 0,47 trên VAL và gần như 0 trên test-dev.')
    out = dict(repro_headers=['Cấu hình', 'Nguồn', 'mAP', 'AP50', 'APs', 'Ghi chú'], repro_rows=repro_rows, repro_hi=[0],
               repro_note=repro_note,
               table1_headers=['Phương pháp (VAL, 1 lượt suy luận)', 'mAP', 'AP50', 'AP75', 'APs', 'Δ mAP', 'Ghi chú'],
               table1_rows=t1, table1_hi=hi, table1_note=t1_note,
               boot_headers=['Chênh lệch', 'Tập', 'Δ mAP [KTC 95 %]', 'Δ APs [KTC 95 %]', 'Kết luận'], boot_rows=boot_rows,
               boot_note=boot_note, conclusion=concl,
               slide_t1_headers=['Phương pháp (VAL, giao thức bài báo)', 'mAP', 'Δ', 'Nguồn'], slide_t1_rows=st_rows,
               slide_t1_hi=st_hi, slide_bullets=bullets, slide_notes=notes)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'c0': c0, 'best': best[0], 'n_boot': len(boot_rows), 'lite': lite}, ensure_ascii=False))


if __name__ == '__main__':
    main()
