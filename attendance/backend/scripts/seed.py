"""Tạo tài khoản mẫu, lớp học, sinh viên và buổi học demo."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import datetime, timedelta, timezone
from app.core.security import hash_password
from app.db.models import AttendanceLog, Camera, ClassRoom, ClassSession, Consent, Enrollment, Student, User
from app.db.session import Base, SessionLocal, engine


def run_seed() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        if not db.query(User).filter(User.username == "admin").first():
            db.add(User(username="admin", full_name="Quản trị hệ thống", password_hash=hash_password("admin123"), role="admin"))
        if not db.query(User).filter(User.username == "giangvien").first():
            db.add(User(username="giangvien", full_name="TS. Nguyễn Văn A", password_hash=hash_password("123456"), role="lecturer"))
        db.flush()

        cam = db.query(Camera).first()
        if not cam:
            cam = Camera(name="Webcam laptop lớp học", source="0", backend="DSHOW", room="P.302-A2")
            db.add(cam)
            db.flush()

        cls = db.query(ClassRoom).filter(ClassRoom.code == "K49-CNTT").first()
        if not cls:
            gv = db.query(User).filter(User.username == "giangvien").first()
            cls = ClassRoom(
                code="K49-CNTT",
                name="Thị giác máy tính và Xử lý ảnh",
                semester="2026-1",
                lecturer_id=gv.id if gv else None,
                camera_id=cam.id,
            )
            db.add(cls)
            db.flush()

        sample_students = [
            ("227480201", "Trương Văn Tiến"),
            ("227480202", "Nguyễn Minh Anh"),
            ("227480203", "Lê Hoàng Nam"),
            ("227480204", "Phạm Thu Hà"),
            ("227480205", "Trần Đức Huy"),
        ]
        for code, name in sample_students:
            st = db.query(Student).filter(Student.student_code == code).first()
            if not st:
                st = Student(student_code=code, full_name=name, email=f"{code}@hpu2.edu.vn")
                db.add(st)
                db.flush()
                db.add(Consent(student_id=st.id, granted=True, note="Đồng ý tham gia thử nghiệm đồ án"))
            if not db.query(Enrollment).filter(Enrollment.class_id == cls.id, Enrollment.student_id == st.id).first():
                db.add(Enrollment(class_id=cls.id, student_id=st.id))

        db.flush()
        if not db.query(ClassSession).filter(ClassSession.class_id == cls.id).first():
            now = datetime.now(timezone.utc)
            sess = ClassSession(
                class_id=cls.id,
                title="Buổi 01 - Giới thiệu môn học",
                status="scheduled",
                planned_start=now,
                planned_end=now + timedelta(minutes=90),
            )
            db.add(sess)
            db.flush()
            for en in db.query(Enrollment).filter(Enrollment.class_id == cls.id).all():
                db.add(AttendanceLog(session_id=sess.id, student_id=en.student_id, status="absent"))

        db.commit()
        print("Tạo dữ liệu mẫu thành công! Tài khoản: giangvien / 123456 (hoặc admin / admin123)")
    finally:
        db.close()


if __name__ == "__main__":
    run_seed()