"""Bước 9: sinh DOCX, PPTX, XLSX từ báo cáo Markdown và số liệu đã lưu.

Chạy: python scripts/09_build_docs.py
Đầu ra (thư mục files/ của project):
  HR15_TV4_BaoCao.docx
  HR15_TV4_Slide.pptx
  HR15_TV4_BangKetQua.xlsx
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # /workspace/chats/<id>
TV4 = ROOT / "tv4"
OUT = ROOT / "files"
MD = OUT / "HR15_TV4_BaoCao.md"
RESULTS = TV4 / "results"


# ----------------------------------------------------------------- markdown -> docx

def parse_inline(par, text):
    """Thêm text vào paragraph, xử lý **bold** và `code`."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"
        else:
            par.add_run(part)


def md_to_docx(md: Path, out: Path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
        s.top_margin = s.bottom_margin = Inches(0.8)

    lines = md.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.strip() == "---":
            doc.add_paragraph("_" * 60).alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue
        if ln.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            p = doc.add_paragraph()
            r = p.add_run("\n".join(buf)); r.font.name = "Consolas"; r.font.size = Pt(8.5)
            p.paragraph_format.left_indent = Inches(0.25)
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            lvl = len(m.group(1))
            h = doc.add_heading(level=min(lvl, 4))
            parse_inline(h, m.group(2))
            for r in h.runs:
                r.font.name = "Calibri"
                r.font.size = Pt({1: 16, 2: 13, 3: 11.5, 4: 11}[min(lvl, 4)])
            i += 1
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", ln)
        if m:
            cap, src = m.group(1), m.group(2)
            img = (ROOT / src)
            if img.exists():
                doc.add_picture(str(img), width=Inches(6.2))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp = doc.add_paragraph()
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = cp.add_run(cap); r.italic = True; r.font.size = Pt(8.5)
            else:
                doc.add_paragraph(f"[thiếu hình: {src}]")
            i += 1
            continue
        if ln.lstrip().startswith("|") and i + 1 < len(lines) and \
                re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not re.match(r"^[\s:|-]+$", lines[i].strip().strip("|")):
                    rows.append(cells)
                i += 1
            if rows:
                ncol = max(len(r) for r in rows)
                t = doc.add_table(rows=0, cols=ncol)
                t.style = "Light Grid Accent 1"
                for ri, cells in enumerate(rows):
                    cells = cells + [""] * (ncol - len(cells))
                    cs = t.add_row().cells
                    for ci, val in enumerate(cells):
                        cs[ci].text = ""
                        p = cs[ci].paragraphs[0]
                        parse_inline(p, val)
                        for r in p.runs:
                            r.font.size = Pt(8.5)
                            if ri == 0:
                                r.bold = True
            continue
        if re.match(r"^\s*[-*]\s+", ln):
            p = doc.add_paragraph(style="List Bullet")
            parse_inline(p, re.sub(r"^\s*[-*]\s+", "", ln))
            i += 1
            continue
        if re.match(r"^\s*\d+\.\s+", ln):
            p = doc.add_paragraph(style="List Number")
            parse_inline(p, re.sub(r"^\s*\d+\.\s+", "", ln))
            i += 1
            continue
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        parse_inline(p, ln.strip())
        i += 1

    doc.save(str(out))
    return out


# ----------------------------------------------------------------------------- PPTX

def build_pptx(out: Path):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Emu, Inches, Pt

    ev = json.loads((RESULTS / "eval_linear.json").read_text(encoding="utf-8"))
    sw = json.loads((RESULTS / "physics_sweep.json").read_text(encoding="utf-8"))
    mlp = json.loads((RESULTS / "residual_metrics.json").read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    NAVY = RGBColor(0x1F, 0x3A, 0x5F)
    ACC = RGBColor(0x2E, 0x86, 0xAB)
    RED = RGBColor(0xD1, 0x49, 0x5B)
    GREY = RGBColor(0x55, 0x55, 0x55)

    def slide(title, subtitle=None):
        s = prs.slides.add_slide(blank)
        bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.95))
        bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
        tb = s.shapes.add_textbox(Inches(0.5), Inches(0.16), Inches(12.3), Inches(0.7))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = title
        r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)
        if subtitle:
            tb2 = s.shapes.add_textbox(Inches(0.55), Inches(1.02), Inches(12.2), Inches(0.4))
            p2 = tb2.text_frame.paragraphs[0]
            r2 = p2.add_run(); r2.text = subtitle
            r2.font.size = Pt(12); r2.font.italic = True; r2.font.color.rgb = GREY
        return s

    def bullets(s, items, top=1.55, size=15, width=12.3, left=0.55):
        tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width),
                                  Inches(7.5 - top - 0.4))
        tf = tb.text_frame; tf.word_wrap = True
        for k, it in enumerate(items):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            lvl = 0
            if isinstance(it, tuple):
                it, lvl = it
            r = p.add_run(); r.text = ("• " if lvl == 0 else "– ") + it
            r.font.size = Pt(size if lvl == 0 else size - 2)
            r.font.bold = lvl == 0 and k == 0 and False
            p.level = lvl
            p.space_after = Pt(6)
        return tb

    def table(s, headers, rows, top=1.7, left=0.55, width=12.2, size=11, height=0.4):
        shp = s.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top),
                                 Inches(width), Inches(height * (len(rows) + 1)))
        tbl = shp.table
        for j, h in enumerate(headers):
            c = tbl.cell(0, j); c.text = h
            for pp in c.text_frame.paragraphs:
                for rr in pp.runs:
                    rr.font.size = Pt(size); rr.font.bold = True
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                c = tbl.cell(i, j); c.text = str(v)
                for pp in c.text_frame.paragraphs:
                    for rr in pp.runs:
                        rr.font.size = Pt(size)
        return tbl

    def pic(s, name, left=0.55, top=1.65, width=12.2):
        p = TV4 / "figures" / name
        if p.exists():
            s.shapes.add_picture(str(p), Inches(left), Inches(top), width=Inches(width))

    def footer(s, txt):
        tb = s.shapes.add_textbox(Inches(0.55), Inches(7.0), Inches(12.2), Inches(0.35))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run(); r.text = txt
        r.font.size = Pt(9); r.font.color.rgb = GREY

    # 1
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.8), Inches(3.4))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run()
    r.text = "Đánh giá mô hình hành động phần dư (Residual Action Model)"
    r.font.size = Pt(34); r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)
    p2 = tf.add_paragraph(); r2 = p2.add_run()
    r2.text = "Đề tài HR-15 – ASAP: Aligning Simulation and Real-World Physics"
    r2.font.size = Pt(17); r2.font.color.rgb = RGBColor(0xCF, 0xE3, 0xF1)
    p3 = tf.add_paragraph(); r3 = p3.add_run()
    r3.text = "Thành viên 4 – Đánh giá, phân tích & tích hợp  ·  Nhóm 05 – 15DHTH09"
    r3.font.size = Pt(14); r3.font.color.rgb = RGBColor(0x9E, 0xC4, 0xDD)

    # 2
    s = slide("Câu hỏi kiểm chứng", "Đề bài: mô hình phần dư giảm được bao nhiêu sai số?")
    bullets(s, [
        "Policy học trong mô phỏng bị giảm chất lượng khi đổi môi trường: ma sát, tiếp xúc, khối lượng, động cơ không khớp",
        "ASAP bù lệch bằng một mô hình phần dư:  action_apply = action_policy + δa(state)",
        "Đo sai số của cùng một policy trong hai môi trường, TRƯỚC và SAU khi có δa",
        "Điều kiện bắt buộc: cùng policy, cùng task, cùng điều kiện đầu, cùng cách tính sai số",
    ])

    # 3
    s = slide("Cặp môi trường đã chọn", "Sim2sim: hai hiện thực khác nhau của cùng mô hình")
    table(s, ["", "Môi trường S – \"thực tế giả lập\"", "Môi trường T – \"mô phỏng cần hiệu chỉnh\""], [
        ["Engine", "MuJoCo C (mj_step)", "MJX (mujoco.mjx, JAX)"],
        ["Tham số vật lý", "Gốc (đúng)", "Lệch: mass ×1.12, friction ×0.55, damping ×1.8, armature ×2.0"],
        ["Vai trò", "Mốc tham chiếu", "Nơi policy bị suy giảm"],
        ["Vì sao hợp lệ", "MJX ↔ MuJoCo C là hai cài đặt khác nhau của cùng bộ giải (tài liệu đề tài HR-02 nêu đúng cặp này)", ""],
    ], size=10, height=0.62)
    footer(s, "Không dùng Isaac Gym/IsaacLab/Genesis: máy không có GPU NVIDIA → không cài được.")

    # 4
    s = slide("Robot, task và phần thu nhỏ", "Nói rõ giới hạn ngay từ đầu")
    table(s, ["Hạng mục", "ASAP", "Đồ án này"], [
        ["Robot", "Unitree G1 29 DoF", "biped6: 7 khớp truyền động + gốc tự do"],
        ["Task", "Bám mocap người phức tạp", "Squat–stand bám quỹ đạo khớp nominal (5 s)"],
        ["Policy", "Mạng RL (PPO), 4096 env", "Bộ điều khiển PD, gain cố định"],
        ["Residual", "MLP học đồng thời với policy", "MLP và mô hình tuyến tính, học tách rời"],
        ["Simulator", "IsaacGym/IsaacSim/Genesis/thật", "MuJoCo C ↔ MJX (CPU)"],
    ], size=10.5, height=0.5)
    footer(s, "Đây là mô hình thu nhỏ để kiểm chứng cơ chế — KHÔNG phải tái lập ASAP.")

    # 5
    s = slide("Cách đo sai số", "Cùng một hàm metrics.py cho cả baseline và residual")
    table(s, ["Chỉ số", "Công thức", "Đơn vị"], [
        ["E_g-mpjpe", "mean ‖P_T − P_S‖ trên 9 body, hệ toạ độ toàn cục", "mm"],
        ["E_mpjpe", "như trên nhưng trừ gốc pelvis (chỉ còn sai số tư thế)", "mm"],
        ["E_vel", "sai số vận tốc gốc (sai phân trung tâm)", "m/s"],
        ["E_acc", "sai số gia tốc body (sai phân bậc 2)", "m/s²"],
        ["Success", "tỉ lệ episode không ngã (pelvis z ≥ 0.55 m)", "%"],
    ], size=11, height=0.55)
    bullets(s, [("Giảm (%) = (E_baseline − E_residual) / E_baseline × 100", 1)], top=5.5, size=13)

    # 6
    s = slide("Residual đã triển khai", "Ba hệ số dùng chung 7 khớp, chọn trên tập train seed 0–2")
    bullets(s, [
        "δa_j = w_q·q̇_j + w_p·(q_ref − q)_j + w_de·(q̇_ref − q̇)_j",
        "Chọn được: w_q = 0, w_p = 6, w_de = 3  →  tăng cứng + tăng tản cho vòng bám",
        "Ý nghĩa: bù phần \"nặng và chậm pha\" do khối lượng/giảm chấn/armature lớn hơn",
        "Vẫn giữ nguyên policy — residual chỉ là lớp bù động lực học, đúng vai trò trong ASAP",
    ], size=15)

    # 7
    s = slide("Kết quả: Baseline vs Residual", "Trung bình 5 seed, cùng policy, cùng điều kiện")
    sb, sr, rd = ev["summary_baseline"], ev["summary_residual"], ev["reduction_pct"]
    rows = [
        ["E_g-mpjpe (mm)", f"{sb['E_g_mpjpe_m']['mean']*1000:.2f}", f"{sr['E_g_mpjpe_m']['mean']*1000:.2f}",
         f"{rd['E_g_mpjpe_m']:.1f} %"],
        ["E_mpjpe (mm)", f"{sb['E_mpjpe_m']['mean']*1000:.2f}", f"{sr['E_mpjpe_m']['mean']*1000:.2f}",
         f"{rd['E_mpjpe_m']:.1f} %"],
        ["E_vel (m/s)", f"{sb['E_vel_mps']['mean']:.4f}", f"{sr['E_vel_mps']['mean']:.4f}",
         f"{rd['E_vel_mps']:.1f} %"],
        ["E_acc (m/s²)", f"{sb['E_acc_mps2']['mean']:.4f}", f"{sr['E_acc_mps2']['mean']:.4f}",
         f"{rd['E_acc_mps2']:.1f} %"],
        ["Success (không ngã)", "20 %", "100 %", "+80 điểm %"],
    ]
    table(s, ["Chỉ số", "Baseline", "Residual", "Giảm"], rows, size=12, height=0.55)

    # 8
    s = slide("Biểu đồ so sánh 4 chỉ số", "Sai số nhỏ hơn là tốt hơn")
    pic(s, "fig3_metric_bars_linear.png", top=1.5, width=9.4, left=1.95)
    footer(s, "Nguồn: results/eval_linear.json — số liệu tự chạy, không lấy từ bài báo.")

    # 9
    s = slide("Quỹ đạo và sai số theo thời gian", "seed 0")
    pic(s, "fig1_trajectory.png", top=1.45, width=11.6, left=0.85)
    footer(s, "Baseline ngã ở ~4.7 s (pelvis 0.09 m); residual giữ pelvis ≈ 0.665 m suốt episode.")

    # 10
    s = slide("Sai số tích luỹ theo thời gian", "root-relative body error, seed 0")
    pic(s, "fig2_error_over_time.png", top=1.5, width=10.2, left=1.5)
    footer(s, "Sai số baseline phân kỳ sau giây thứ 3 (dấu hiệu mất thăng bằng), residual < 40 mm.")

    # 11
    s = slide("Kiểm tra độ bền: quét tham số vật lý", "Cùng một bộ hệ số residual cho cả ba mức")
    rows = []
    for lv in sw["levels"]:
        rows.append([lv["level"],
                     f"×{lv['perturbation']['mass_scale']} / ×{lv['perturbation']['friction_scale']}",
                     f"{lv['baseline']['E_mpjpe_m']['mean']*1000:.2f}",
                     f"{lv['residual']['E_mpjpe_m']['mean']*1000:.2f}",
                     f"{lv['reduction_pct']['E_mpjpe_m']:.1f} %"])
    table(s, ["Mức lệch", "mass / friction", "E_mpjpe baseline", "E_mpjpe residual", "Giảm"],
          rows, size=11.5, height=0.45)
    pic(s, "fig5_physics_sweep.png", top=3.6, width=6.2, left=3.5)

    # 12
    s = slide("Kết quả âm — báo cáo trung thực", "Residual MLP với nhãn khớp gia tốc một bước")
    mb, mr = mlp["summary_baseline"], mlp["summary_residual"]
    table(s, ["Chỉ số", "Baseline", "Residual MLP", "Thay đổi"], [
        ["E_mpjpe (mm)", f"{mb['E_mpjpe_m']['mean']*1000:.2f}", f"{mr['E_mpjpe_m']['mean']*1000:.2f}",
         f"{mlp['reduction_pct']['E_mpjpe_m']:+.0f} %"],
        ["E_acc (m/s²)", f"{mb['E_acc_mps2']['mean']:.3f}", f"{mr['E_acc_mps2']['mean']:.3f}", "xấu đi"],
        ["Success (không ngã)", "20 %", "0 %", "mất"],
    ], size=12, height=0.5)
    bullets(s, [
        "Bộ giải MJX dùng lax.while_loop → reverse-mode autodiff cho NaN (đã kiểm chứng)",
        "Phải dùng nhãn sai phân hữu hạn: nhiễu ở thời điểm chân chạm đất, bão hoà ±45 N·m",
        "MLP học cả phần nhiễu (RMSE hồi quy 8.2 → 3.7 N·m) → mô-men sai pha, robot ngã",
    ], top=4.2, size=13)

    # 13
    s = slide("Phân tích: sai số đến từ đâu?", "Phân rã trên 5 seed")
    table(s, ["Cấu hình", "E_g-mpjpe (mm)", "E_mpjpe (mm)", "E_acc"], [
        ["Chỉ khác engine (cùng tham số)", "10.85", "8.10", "0.051"],
        ["Chỉ khác tham số (cùng engine)", "19.80", "14.95", "0.130"],
        ["Lệch tổng hợp = baseline", "78.24", "52.66", "0.756"],
        ["Sau residual", "19.47", "15.05", "0.046"],
    ], size=11.5, height=0.5)
    bullets(s, [
        "8.1 + 14.9 = 23.0 mm nhưng tổng hợp tới 52.7 mm → sai lệch KHÔNG cộng tuyến",
        "Cùng tham số, một body vẫn lệch tới 118 mm tại vài thời điểm (lệch pha chạm đất)",
        "Residual đưa mức lệch tổng hợp về xấp xỉ mức lệch của một nguồn đơn lẻ",
    ], top=4.4, size=13)

    # 14
    s = slide("Hạn chế và phạm vi kiểm chứng", "Những gì KHÔNG làm được phải nói rõ")
    bullets(s, [
        "Không tái lập ASAP: không có GPU NVIDIA → không chạy được Isaac Gym/IsaacLab/Genesis",
        "Policy là PD cố định, không phải RL; chưa thể hiện vòng \"policy + residual cùng học\"",
        "Hành động là mô-men, ASAP dùng target khớp 29 DoF",
        "Mô hình chính chỉ 3 hệ số: chứng minh cơ chế, chưa chứng minh mạng phi tuyến",
        "Held-out chỉ 2 seed: mức giảm 34.3 % (so với 81 % trên train) → có dấu hiệu overfit nhẹ",
        "MJX chạy lại không bit-identical: lệch tối đa 0.28 mm (0.4 % sai số baseline)",
        "Không so sánh trực tiếp được với bất kỳ con số nào trong bài báo",
    ], size=14)

    # 15
    s = slide("Kết luận")
    bullets(s, [
        "Mô hình hành động phần dư GIẢM SAI SỐ của môi trường đích so với môi trường nguồn trên cả 4 chỉ số của ASAP",
        "E_mpjpe 52.66 → 15.05 mm (−71.4 %) · E_g-mpjpe 78.24 → 19.47 mm (−75.1 %)",
        "E_vel −86.6 % · E_acc −94.0 % · Success 20 % → 100 %",
        "Xu hướng giữ vững khi thay đổi tham số vật lý: −50.3 % / −81.2 % / −83.0 %",
        "Nhưng: đây là kiểm chứng CƠ CHẾ trên mô hình thu nhỏ, không phải tái lập ASAP",
    ], size=15)

    # 16
    s = slide("Hướng phát triển")
    bullets(s, [
        "Dùng policy RL (PPO nhỏ) thay PD để baseline giống ASAP hơn",
        "Huấn luyện residual bằng autodiff qua simulator khả vi (Genesis / MJX ổn định)",
        "Fit residual riêng cho từng mức lệch, so sánh với một residual duy nhất",
        "Thêm engine thứ ba (PyBullet) và chạy trên cloud GPU để tiến tới Isaac Gym",
        "Mở rộng lên robot G1 29 DoF với cùng đường đo, thêm render/video để kiểm tra bằng mắt",
    ], size=15)

    prs.save(str(out))
    return out


# ------------------------------------------------------------------------------ XLSX

def build_xlsx(out: Path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    ev = json.loads((RESULTS / "eval_linear.json").read_text(encoding="utf-8"))
    bm = json.loads((RESULTS / "baseline_metrics.json").read_text(encoding="utf-8"))
    sw = json.loads((RESULTS / "physics_sweep.json").read_text(encoding="utf-8"))
    dc = json.loads((RESULTS / "error_decomposition.json").read_text(encoding="utf-8"))
    mlp = json.loads((RESULTS / "residual_metrics.json").read_text(encoding="utf-8"))

    wb = Workbook()
    hdr_fill = PatternFill("solid", fgColor="1F3A5F")
    hdr_font = Font(color="FFFFFF", bold=True)

    def sheet(ws, title, headers, rows, widths=None):
        ws.title = title
        ws.append(headers)
        for c in ws[1]:
            c.fill = hdr_fill; c.font = hdr_font
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for r in rows:
            ws.append(r)
        for i, w in enumerate(widths or [24] * len(headers), start=1):
            ws.column_dimensions[chr(64 + i)].width = w
        ws.freeze_panes = "A2"

    ws = wb.active
    keys = ["E_g_mpjpe_m", "E_mpjpe_m", "E_vel_mps", "E_vel_rmse_mps", "E_acc_mps2",
            "E_joint_vs_expert_rad", "E_joint_vs_ref_target_rad"]
    names = {"E_g_mpjpe_m": "E_g-mpjpe (mm)", "E_mpjpe_m": "E_mpjpe (mm)",
             "E_vel_mps": "E_vel (m/s)", "E_vel_rmse_mps": "E_vel RMSE (m/s)",
             "E_acc_mps2": "E_acc (m/s²)", "E_joint_vs_expert_rad": "E_joint vs chuyên gia (rad)",
             "E_joint_vs_ref_target_rad": "E_joint vs reference (rad)"}
    rows = []
    for k in keys:
        b, r = ev["summary_baseline"][k], ev["summary_residual"][k]
        scale = 1000 if "mpjpe" in k else 1
        rows.append([names[k], round(b["mean"] * scale, 4), round(b["std"] * scale, 4),
                     round(r["mean"] * scale, 4), round(r["std"] * scale, 4),
                     round(ev["reduction_pct"][k], 2)])
    rows.append(["Success không ngã (%)", ev["success_rate"]["no_fall"]["baseline"] * 100,
                 "", ev["success_rate"]["no_fall"]["residual"] * 100, "",
                 (ev["success_rate"]["no_fall"]["residual"]
                  - ev["success_rate"]["no_fall"]["baseline"]) * 100])
    sheet(ws, "Tong hop", ["Chỉ số", "Baseline mean", "Baseline std", "Residual mean",
                           "Residual std", "Giảm (%)"], rows, [30, 15, 15, 15, 15, 12])

    ws = wb.create_sheet()
    rows = []
    for b, r in zip(ev["per_seed_baseline"], ev["per_seed_residual"]):
        rows.append([b["seed"],
                     round(b["E_mpjpe_m"] * 1000, 3), round(r["E_mpjpe_m"] * 1000, 3),
                     round((b["E_mpjpe_m"] - r["E_mpjpe_m"]) / b["E_mpjpe_m"] * 100, 2),
                     round(b["min_pelvis_z_m"], 3), round(r["min_pelvis_z_m"], 3),
                     "ngã" if b["min_pelvis_z_m"] < 0.55 else "không",
                     "ngã" if r["min_pelvis_z_m"] < 0.55 else "không"])
    sheet(ws, "Tung seed", ["Seed", "E_mpjpe baseline (mm)", "E_mpjpe residual (mm)",
                            "Giảm (%)", "min pelvis z baseline", "min pelvis z residual",
                            "Baseline ngã?", "Residual ngã?"], rows,
          [8, 18, 18, 12, 18, 18, 14, 14])

    ws = wb.create_sheet()
    rows = []
    for lv in sw["levels"]:
        rows.append([lv["level"], lv["perturbation"]["mass_scale"],
                     lv["perturbation"]["friction_scale"], lv["perturbation"]["damping_scale"],
                     lv["perturbation"]["armature_scale"],
                     round(lv["baseline"]["E_mpjpe_m"]["mean"] * 1000, 2),
                     round(lv["residual"]["E_mpjpe_m"]["mean"] * 1000, 2),
                     round(lv["reduction_pct"]["E_mpjpe_m"], 2),
                     round(lv["baseline"]["E_acc_mps2"]["mean"], 4),
                     round(lv["residual"]["E_acc_mps2"]["mean"], 4)])
    sheet(ws, "Quet tham so", ["Mức lệch", "mass ×", "friction ×", "damping ×", "armature ×",
                               "E_mpjpe baseline", "E_mpjpe residual", "Giảm (%)",
                               "E_acc baseline", "E_acc residual"], rows,
          [14, 10, 12, 12, 12, 16, 16, 10, 14, 14])

    ws = wb.create_sheet()
    rows = []
    for name, label in [("engine_only", "Chỉ khác engine (cùng tham số)"),
                        ("params_only", "Chỉ khác tham số (cùng engine)"),
                        ("target_baseline", "Lệch tổng hợp = baseline"),
                        ("target_residual", "Sau residual")]:
        d = dc["results"][name]
        rows.append([label, round(d["E_g_mpjpe_m"]["mean"] * 1000, 3),
                     round(d["E_mpjpe_m"]["mean"] * 1000, 3),
                     round(d["E_acc_mps2"]["mean"], 4)])
    sheet(ws, "Phan ra sai so", ["Cấu hình", "E_g-mpjpe (mm)", "E_mpjpe (mm)", "E_acc (m/s²)"],
          rows, [34, 16, 16, 14])

    ws = wb.create_sheet()
    mb, mr = mlp["summary_baseline"], mlp["summary_residual"]
    rows = [[names[k], round(mb[k]["mean"] * (1000 if "mpjpe" in k else 1), 4),
             round(mr[k]["mean"] * (1000 if "mpjpe" in k else 1), 4),
             round(mlp["reduction_pct"][k], 1)] for k in keys]
    sheet(ws, "Ket qua am (MLP)", ["Chỉ số", "Baseline", "Residual MLP", "Giảm (%)"],
          rows, [30, 16, 16, 12])

    wb.save(str(out))
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("DOCX:", md_to_docx(MD, OUT / "HR15_TV4_BaoCao.docx"))
    print("PPTX:", build_pptx(OUT / "HR15_TV4_Slide.pptx"))
    print("XLSX:", build_xlsx(OUT / "HR15_TV4_BangKetQua.xlsx"))
