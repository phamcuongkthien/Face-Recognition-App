from __future__ import annotations
from datetime import datetime
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sqlalchemy.orm import Session

from app.db.models import AttendanceLog, ClassRoom, ClassSession, Enrollment, Student


STATUS_LABELS = {
    "present": "Có mặt",
    "late": "Đi muộn",
    "left_early": "Về sớm",
    "absent": "Vắng mặt",
    "excused": "Có phép",
}


def export_session_excel(db: Session, session_id: int, out_dir: Path) -> Path:
    sess = db.query(ClassSession).filter(ClassSession.id == session_id).first()
    if not sess:
        raise ValueError("Không tìm thấy buổi học")
    cls = db.query(ClassRoom).filter(ClassRoom.id == sess.class_id).first()

    enrollments = (
        db.query(Enrollment, Student)
        .join(Student, Enrollment.student_id == Student.id)
        .filter(Enrollment.class_id == sess.class_id)
        .order_by(Student.student_code.asc())
        .all()
    )
    logs_map = {
        lg.student_id: lg
        for lg in db.query(AttendanceLog).filter(AttendanceLog.session_id == session_id).all()
    }

    start_dt = sess.actual_start or sess.planned_start
    end_dt = sess.actual_end or sess.planned_end
    session_duration_sec = max(60, int((end_dt - start_dt).total_seconds()))

    wb = Workbook()
    ws = wb.active
    ws.title = "Điểm danh"

    header_fill = PatternFill("solid", fgColor="1E3A5F")
    sub_fill = PatternFill("solid", fgColor="EBF1F6")
    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="1E3A5F")
    bold_font = Font(name="Calibri", size=11, bold=True)
    regular_font = Font(name="Calibri", size=11)
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws["A1"] = f"BÁO CÁO ĐIỂM DANH LỚP: {cls.code if cls else ''} - {cls.name if cls else ''}"
    ws["A1"].font = title_font
    ws["A2"] = f"Buổi học: {sess.title} | Trạng thái: {sess.status}"
    ws["A3"] = "Thời lượng buổi (giây):"
    ws["B3"] = session_duration_sec
    ws["B3"].font = bold_font

    headers = [
        "STT",
        "Mã SV",
        "Họ và tên",
        "Trạng thái",
        "Lần đầu thấy",
        "Lần cuối thấy",
        "Thời gian hiện diện (giây)",
        "Tỷ lệ hiện diện (%)",
        "Sửa thủ công",
        "Ghi chú",
    ]
    start_row = 5
    for col_idx, text in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=col_idx, value=text)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    for idx, (_, st) in enumerate(enrollments, start=1):
        r = start_row + idx
        lg = logs_map.get(st.id)
        status_code = lg.status if lg else "absent"
        first_s = lg.first_seen_at.astimezone().strftime("%H:%M:%S") if (lg and lg.first_seen_at) else ""
        last_s = lg.last_seen_at.astimezone().strftime("%H:%M:%S") if (lg and lg.last_seen_at) else ""
        sec_val = round(lg.total_present_sec, 1) if lg else 0.0

        row_vals = [
            idx,
            st.student_code,
            st.full_name,
            STATUS_LABELS.get(status_code, status_code),
            first_s,
            last_s,
            sec_val,
            f"=MIN(1, G{r}/$B$3)",
            "Có" if (lg and lg.is_manual_override) else "Không",
            lg.manual_note if (lg and lg.manual_note) else "",
        ]
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r, column=c_idx, value=val)
            cell.font = regular_font
            cell.border = border
            if idx % 2 == 0:
                cell.fill = zebra_fill
            if c_idx in (1, 2, 4, 5, 6, 9):
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif c_idx == 7:
                cell.number_format = "#,##0.0"
            elif c_idx == 8:
                cell.number_format = "0.0%"

    last_data_row = start_row + len(enrollments)
    sum_row = last_data_row + 2
    ws.cell(row=sum_row, column=2, value="TỔNG HỢP").font = bold_font
    ws.cell(row=sum_row, column=3, value=f"Sĩ số: {len(enrollments)}").font = bold_font
    ws.cell(row=sum_row, column=4, value=f'=COUNTIF(D{start_row+1}:D{last_data_row},"Có mặt") & " có mặt"').fill = sub_fill
    ws.cell(row=sum_row, column=8, value=f"=AVERAGE(H{start_row+1}:H{last_data_row})").number_format = "0.0%"
    ws.cell(row=sum_row, column=8).font = bold_font

    widths = [7, 15, 26, 14, 15, 15, 22, 18, 14, 28]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = f"A{start_row+1}"

    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"attendance_session_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    out_path = out_dir / fname
    wb.save(out_path)
    return out_path