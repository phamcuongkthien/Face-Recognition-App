from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.ai.matcher import ClassMatcher
from app.ai.presence_engine import PresenceEngine
from app.api.deps import get_current_user, get_current_user_media
from app.config import BACKEND_DIR, app_config, save_yaml_config
from app.core.imgio import imread_unicode, imwrite_unicode
from app.core.security import (
    create_access_token,
    decrypt_embedding,
    encrypt_embedding,
    verify_password,
)
from app.db.models import (
    AttendanceLog,
    AuditLog,
    ClassRoom,
    ClassSession,
    Consent,
    Enrollment,
    FaceEmbedding,
    PresenceInterval,
    SpoofAlert,
    Student,
    User,
)
from app.db.session import get_db
from app.realtime.mjpeg import create_mjpeg_response
from app.services.excel_export import export_session_excel

router = APIRouter(prefix="/api")

VALID_STATUS = {"present", "late", "left_early", "absent", "excused"}


# ----------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------
class LoginReq(BaseModel):
    username: str
    password: str


class ClassCreateReq(BaseModel):
    code: str
    name: str
    semester: str = "2026-1"
    student_ids: List[int] = []


class ClassUpdateReq(BaseModel):
    code: Optional[str] = None
    name: Optional[str] = None
    semester: Optional[str] = None


class ClassStudentsReq(BaseModel):
    student_ids: List[int]


class StudentCreateReq(BaseModel):
    student_code: str
    full_name: str
    email: Optional[str] = None
    class_id: Optional[int] = None
    consent_granted: bool = True


class StudentUpdateReq(BaseModel):
    student_code: Optional[str] = None
    full_name: Optional[str] = None
    email: Optional[str] = None


class SessionCreateReq(BaseModel):
    class_id: int
    title: str
    duration_minutes: int = 90
    late_grace_minutes: int = 10
    absent_gap_seconds: int = 120


class SessionUpdateReq(BaseModel):
    title: Optional[str] = None
    duration_minutes: Optional[int] = None
    late_grace_minutes: Optional[int] = None
    absent_gap_seconds: Optional[int] = None


class SnapshotCaptureReq(BaseModel):
    class_id: Optional[int] = None
    session_id: Optional[int] = None


class NewStudentReq(BaseModel):
    student_code: str
    full_name: str
    email: Optional[str] = None


class FaceAssignItem(BaseModel):
    face_id: str
    student_id: Optional[int] = None
    new_student: Optional[NewStudentReq] = None
    source_type: str = "snapshot_assign"  # snapshot_assign | supplement


class SnapshotAssignReq(BaseModel):
    snapshot_id: str
    assignments: List[FaceAssignItem]


class ManualOverrideReq(BaseModel):
    student_id: int
    status: str  # present | late | left_early | absent | excused
    note: Optional[str] = None


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _audit(db: Session, actor: str, action: str, target_type: str, target_id: str, detail: dict) -> None:
    db.add(
        AuditLog(
            actor_username=actor,
            action=action,
            target_type=target_type,
            target_id=target_id,
            detail_json=json.dumps(detail, ensure_ascii=False),
        )
    )


def _load_embeddings(db: Session, student_ids: List[int]):
    gallery = []
    if student_ids:
        embs = (
            db.query(FaceEmbedding)
            .filter(FaceEmbedding.student_id.in_(student_ids), FaceEmbedding.is_active == True)  # noqa: E712
            .all()
        )
        for e in embs:
            try:
                gallery.append((e.student_id, decrypt_embedding(e.embedding_enc)))
            except Exception:
                continue
    return gallery


def load_class_gallery(db: Session, class_id: int):
    rows = (
        db.query(Enrollment, Student)
        .join(Student, Enrollment.student_id == Student.id)
        .filter(Enrollment.class_id == class_id)
        .all()
    )
    student_info = {st.id: (st.student_code, st.full_name) for _, st in rows}
    return _load_embeddings(db, list(student_info.keys())), student_info


def load_all_gallery(db: Session):
    students = db.query(Student).all()
    student_info = {st.id: (st.student_code, st.full_name) for st in students}
    return _load_embeddings(db, list(student_info.keys())), student_info


def _reload_worker_gallery(request: Request, db: Session) -> None:
    """Nếu đang điểm danh một buổi, nạp lại gallery của lớp đó sau khi dữ liệu thay đổi."""
    worker = request.app.state.worker
    pe = worker.presence
    if pe is None:
        return
    sess = db.query(ClassSession).filter(ClassSession.id == pe.session_id).first()
    if not sess:
        worker.bind_session(None, [], {})
        return
    gallery, info = load_class_gallery(db, sess.class_id)
    worker.update_gallery(gallery, info)
    pe.register_students(list(info.keys()))


def _unbind_if_session_in(request: Request, session_ids: List[int]) -> None:
    worker = request.app.state.worker
    if worker.presence is not None and worker.presence.session_id in session_ids:
        worker.bind_session(None, [], {})


def _remove_file(rel_path: Optional[str]) -> None:
    if not rel_path:
        return
    try:
        (BACKEND_DIR / rel_path).unlink(missing_ok=True)
    except Exception:
        pass


def _clean(text: Optional[str]) -> str:
    return (text or "").strip()


# ----------------------------------------------------------------------------
# 1. Đăng nhập & hệ thống
# ----------------------------------------------------------------------------
@router.post("/auth/login")
def login(body: LoginReq, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == body.username, User.is_active == True).first()  # noqa: E712
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Sai tài khoản hoặc mật khẩu")
    token = create_access_token(user.username, user.role, {"full_name": user.full_name})
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user.id, "username": user.username, "full_name": user.full_name, "role": user.role},
    }


@router.get("/system/status")
def system_status(request: Request, user: User = Depends(get_current_user)):
    worker = request.app.state.worker
    return {
        "metrics": worker.get_metrics(),
        "config": app_config.model_dump(),
        "detector_ready": worker.detector.session is not None,
        "recognizer_ready": worker.recognizer.session is not None,
    }


@router.put("/system/thresholds")
def update_thresholds(payload: dict, user: User = Depends(get_current_user)):
    for k, v in payload.items():
        if hasattr(app_config.thresholds, k):
            setattr(app_config.thresholds, k, v)
    save_yaml_config(app_config)
    return {"ok": True, "thresholds": app_config.thresholds.model_dump()}


@router.get("/video/stream")
def video_stream(request: Request, user: User = Depends(get_current_user_media)):
    return create_mjpeg_response(request.app.state.worker)


# ----------------------------------------------------------------------------
# 2. Lớp học
# ----------------------------------------------------------------------------
@router.get("/classes")
def list_classes(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    classes = db.query(ClassRoom).order_by(ClassRoom.id.desc()).all()
    out = []
    for c in classes:
        cnt = db.query(Enrollment).filter(Enrollment.class_id == c.id).count()
        out.append({"id": c.id, "code": c.code, "name": c.name, "semester": c.semester, "student_count": cnt})
    return out


@router.post("/classes")
def create_class(body: ClassCreateReq, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    code, name = _clean(body.code), _clean(body.name)
    if not code or not name:
        raise HTTPException(status_code=400, detail="Vui lòng nhập mã lớp và tên lớp/môn học")
    if db.query(ClassRoom).filter(ClassRoom.code == code).first():
        raise HTTPException(status_code=400, detail="Mã lớp đã tồn tại")
    cls = ClassRoom(code=code, name=name, semester=_clean(body.semester) or "2026-1")
    db.add(cls)
    db.flush()
    for sid in set(body.student_ids):
        if db.query(Student).filter(Student.id == sid).first():
            db.add(Enrollment(class_id=cls.id, student_id=sid))
    _audit(db, user.username, "create_class", "class", str(cls.id), {"code": code})
    db.commit()
    return {"id": cls.id, "code": cls.code, "name": cls.name, "semester": cls.semester}


@router.put("/classes/{class_id}")
def update_class(class_id: int, body: ClassUpdateReq, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    cls = db.query(ClassRoom).filter(ClassRoom.id == class_id).first()
    if not cls:
        raise HTTPException(status_code=404, detail="Không tìm thấy lớp")
    if body.code is not None:
        code = _clean(body.code)
        if not code:
            raise HTTPException(status_code=400, detail="Mã lớp không được để trống")
        if db.query(ClassRoom).filter(ClassRoom.code == code, ClassRoom.id != class_id).first():
            raise HTTPException(status_code=400, detail="Mã lớp đã tồn tại")
        cls.code = code
    if body.name is not None:
        if not _clean(body.name):
            raise HTTPException(status_code=400, detail="Tên lớp/môn học không được để trống")
        cls.name = _clean(body.name)
    if body.semester is not None:
        cls.semester = _clean(body.semester) or cls.semester
    _audit(db, user.username, "update_class", "class", str(class_id), body.model_dump(exclude_none=True))
    db.commit()
    return {"id": cls.id, "code": cls.code, "name": cls.name, "semester": cls.semester}


@router.delete("/classes/{class_id}")
def delete_class(class_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    cls = db.query(ClassRoom).filter(ClassRoom.id == class_id).first()
    if not cls:
        raise HTTPException(status_code=404, detail="Không tìm thấy lớp")
    sess_ids = [s.id for s in db.query(ClassSession).filter(ClassSession.class_id == class_id).all()]
    _unbind_if_session_in(request, sess_ids)
    _audit(db, user.username, "delete_class", "class", str(class_id), {"code": cls.code})
    db.delete(cls)
    db.commit()
    return {"ok": True}


@router.get("/classes/{class_id}/students")
def list_class_students(class_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    rows = (
        db.query(Enrollment, Student)
        .join(Student, Enrollment.student_id == Student.id)
        .filter(Enrollment.class_id == class_id)
        .order_by(Student.student_code.asc())
        .all()
    )
    out = []
    for _, st in rows:
        emb_cnt = (
            db.query(FaceEmbedding)
            .filter(FaceEmbedding.student_id == st.id, FaceEmbedding.is_active == True)  # noqa: E712
            .count()
        )
        out.append(
            {
                "id": st.id,
                "student_code": st.student_code,
                "full_name": st.full_name,
                "email": st.email,
                "embedding_count": emb_cnt,
            }
        )
    return out


@router.put("/classes/{class_id}/students")
def set_class_students(
    class_id: int,
    body: ClassStudentsReq,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Đặt danh sách sinh viên của lớp đúng bằng student_ids (thêm người mới, bỏ người không còn trong danh sách)."""
    if not db.query(ClassRoom).filter(ClassRoom.id == class_id).first():
        raise HTTPException(status_code=404, detail="Không tìm thấy lớp")
    wanted = set(body.student_ids)
    valid = {s.id for s in db.query(Student).filter(Student.id.in_(wanted)).all()} if wanted else set()
    current = {e.student_id: e for e in db.query(Enrollment).filter(Enrollment.class_id == class_id).all()}

    for sid in valid - set(current.keys()):
        db.add(Enrollment(class_id=class_id, student_id=sid))
    for sid, en in current.items():
        if sid not in valid:
            db.delete(en)
    _audit(db, user.username, "set_class_students", "class", str(class_id), {"count": len(valid)})
    db.commit()
    _reload_worker_gallery(request, db)
    return {"ok": True, "student_count": len(valid)}


# ----------------------------------------------------------------------------
# 3. Sinh viên & mẫu khuôn mặt
# ----------------------------------------------------------------------------
@router.get("/students")
def list_students(q: Optional[str] = None, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    query = db.query(Student).order_by(Student.student_code.asc())
    if q and q.strip():
        like = f"%{q.strip()}%"
        query = query.filter(or_(Student.student_code.ilike(like), Student.full_name.ilike(like)))
    out = []
    for st in query.all():
        emb_cnt = (
            db.query(FaceEmbedding)
            .filter(FaceEmbedding.student_id == st.id, FaceEmbedding.is_active == True)  # noqa: E712
            .count()
        )
        class_rows = (
            db.query(ClassRoom.code)
            .join(Enrollment, Enrollment.class_id == ClassRoom.id)
            .filter(Enrollment.student_id == st.id)
            .all()
        )
        out.append(
            {
                "id": st.id,
                "student_code": st.student_code,
                "full_name": st.full_name,
                "email": st.email,
                "embedding_count": emb_cnt,
                "classes": [r[0] for r in class_rows],
            }
        )
    return out


@router.post("/students")
def create_student(body: StudentCreateReq, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    code, name = _clean(body.student_code), _clean(body.full_name)
    if not code or not name:
        raise HTTPException(status_code=400, detail="Vui lòng nhập mã sinh viên và họ tên")
    if db.query(Student).filter(Student.student_code == code).first():
        raise HTTPException(status_code=400, detail="Mã sinh viên đã tồn tại")
    st = Student(student_code=code, full_name=name, email=_clean(body.email) or None)
    db.add(st)
    db.flush()
    if body.consent_granted:
        db.add(Consent(student_id=st.id, granted=True))
    if body.class_id:
        db.add(Enrollment(class_id=body.class_id, student_id=st.id))
    _audit(db, user.username, "create_student", "student", str(st.id), {"code": code})
    db.commit()
    return {"id": st.id, "student_code": st.student_code, "full_name": st.full_name}


@router.put("/students/{student_id}")
def update_student(
    student_id: int,
    body: StudentUpdateReq,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    st = db.query(Student).filter(Student.id == student_id).first()
    if not st:
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên")
    if body.student_code is not None:
        code = _clean(body.student_code)
        if not code:
            raise HTTPException(status_code=400, detail="Mã sinh viên không được để trống")
        if db.query(Student).filter(Student.student_code == code, Student.id != student_id).first():
            raise HTTPException(status_code=400, detail="Mã sinh viên đã tồn tại")
        st.student_code = code
    if body.full_name is not None:
        if not _clean(body.full_name):
            raise HTTPException(status_code=400, detail="Họ tên không được để trống")
        st.full_name = _clean(body.full_name)
    if body.email is not None:
        st.email = _clean(body.email) or None
    _audit(db, user.username, "update_student", "student", str(student_id), body.model_dump(exclude_none=True))
    db.commit()
    _reload_worker_gallery(request, db)
    return {"id": st.id, "student_code": st.student_code, "full_name": st.full_name, "email": st.email}


@router.delete("/students/{student_id}")
def delete_student(student_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    st = db.query(Student).filter(Student.id == student_id).first()
    if not st:
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên")
    for e in db.query(FaceEmbedding).filter(FaceEmbedding.student_id == student_id).all():
        _remove_file(e.crop_path)
    _audit(db, user.username, "delete_student", "student", str(student_id), {"code": st.student_code})
    db.delete(st)
    db.commit()
    _reload_worker_gallery(request, db)
    return {"ok": True}


@router.get("/students/{student_id}/faces")
def list_student_faces(student_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    rows = (
        db.query(FaceEmbedding)
        .filter(FaceEmbedding.student_id == student_id, FaceEmbedding.is_active == True)  # noqa: E712
        .order_by(FaceEmbedding.id.desc())
        .all()
    )
    return [
        {
            "id": e.id,
            "quality_score": e.quality_score,
            "source_type": e.source_type,
            "created_at": e.created_at.isoformat() if e.created_at else None,
            "has_image": bool(e.crop_path),
            "image_url": f"/api/faces/{e.id}/image" if e.crop_path else None,
        }
        for e in rows
    ]


@router.get("/faces/{face_id}/image")
def get_face_image(face_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user_media)):
    e = db.query(FaceEmbedding).filter(FaceEmbedding.id == face_id).first()
    if not e or not e.crop_path or not (BACKEND_DIR / e.crop_path).exists():
        raise HTTPException(status_code=404, detail="Không có ảnh khuôn mặt")
    return FileResponse(str(BACKEND_DIR / e.crop_path), media_type="image/jpeg")


@router.delete("/faces/{face_id}")
def delete_face(face_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    e = db.query(FaceEmbedding).filter(FaceEmbedding.id == face_id).first()
    if not e:
        raise HTTPException(status_code=404, detail="Không tìm thấy mẫu khuôn mặt")
    _remove_file(e.crop_path)
    _audit(db, user.username, "delete_face", "face_embedding", str(face_id), {"student_id": e.student_id})
    db.delete(e)
    db.commit()
    _reload_worker_gallery(request, db)
    return {"ok": True}


# ----------------------------------------------------------------------------
# 4. Buổi học & điểm danh thời gian thực
# ----------------------------------------------------------------------------
@router.get("/sessions")
def list_sessions(class_id: Optional[int] = None, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    q = db.query(ClassSession).order_by(ClassSession.id.desc())
    if class_id:
        q = q.filter(ClassSession.class_id == class_id)
    sessions = q.limit(100).all()
    return [
        {
            "id": s.id,
            "class_id": s.class_id,
            "title": s.title,
            "status": s.status,
            "planned_start": s.planned_start.isoformat(),
            "planned_end": s.planned_end.isoformat(),
            "actual_start": s.actual_start.isoformat() if s.actual_start else None,
            "actual_end": s.actual_end.isoformat() if s.actual_end else None,
            "duration_minutes": int((s.planned_end - s.planned_start).total_seconds() // 60),
            "late_grace_minutes": s.late_grace_minutes,
            "absent_gap_seconds": s.absent_gap_seconds,
        }
        for s in sessions
    ]


@router.post("/sessions")
def create_session(body: SessionCreateReq, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    if not db.query(ClassRoom).filter(ClassRoom.id == body.class_id).first():
        raise HTTPException(status_code=404, detail="Không tìm thấy lớp")
    if not _clean(body.title):
        raise HTTPException(status_code=400, detail="Vui lòng nhập tên buổi học")
    now = datetime.now(timezone.utc)
    sess = ClassSession(
        class_id=body.class_id,
        title=_clean(body.title),
        status="scheduled",
        planned_start=now,
        planned_end=now + timedelta(minutes=max(1, body.duration_minutes)),
        late_grace_minutes=max(0, body.late_grace_minutes),
        absent_gap_seconds=max(10, body.absent_gap_seconds),
    )
    db.add(sess)
    db.flush()
    for en in db.query(Enrollment).filter(Enrollment.class_id == body.class_id).all():
        db.add(AttendanceLog(session_id=sess.id, student_id=en.student_id, status="absent"))
    _audit(db, user.username, "create_session", "session", str(sess.id), {"title": sess.title})
    db.commit()
    return {"id": sess.id, "status": sess.status}


@router.put("/sessions/{session_id}")
def update_session(session_id: int, body: SessionUpdateReq, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    sess = db.query(ClassSession).filter(ClassSession.id == session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Không tìm thấy buổi học")
    if body.title is not None:
        if not _clean(body.title):
            raise HTTPException(status_code=400, detail="Tên buổi học không được để trống")
        sess.title = _clean(body.title)
    if body.duration_minutes is not None:
        sess.planned_end = sess.planned_start + timedelta(minutes=max(1, body.duration_minutes))
    if body.late_grace_minutes is not None:
        sess.late_grace_minutes = max(0, body.late_grace_minutes)
    if body.absent_gap_seconds is not None:
        sess.absent_gap_seconds = max(10, body.absent_gap_seconds)
    _audit(db, user.username, "update_session", "session", str(session_id), body.model_dump(exclude_none=True))
    db.commit()
    return {"ok": True}


@router.delete("/sessions/{session_id}")
def delete_session(session_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    sess = db.query(ClassSession).filter(ClassSession.id == session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Không tìm thấy buổi học")
    _unbind_if_session_in(request, [session_id])
    _audit(db, user.username, "delete_session", "session", str(session_id), {"title": sess.title})
    db.delete(sess)
    db.commit()
    return {"ok": True}


@router.post("/sessions/{session_id}/start")
def start_session(session_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    sess = db.query(ClassSession).filter(ClassSession.id == session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Không tìm thấy buổi học")

    gallery, student_info = load_class_gallery(db, sess.class_id)
    if not student_info:
        raise HTTPException(
            status_code=400,
            detail="Lớp chưa có sinh viên. Hãy vào tab «Lớp học» và thêm sinh viên đã lưu vào lớp trước khi điểm danh.",
        )
    if not gallery:
        raise HTTPException(
            status_code=400,
            detail="Chưa có sinh viên nào trong lớp có khuôn mặt đã lưu. Hãy sang tab «Quét khuôn mặt» để lưu khuôn mặt trước.",
        )
    with_face = {sid for sid, _ in gallery}
    missing_face = [f"{student_info[sid][0]} - {student_info[sid][1]}" for sid in student_info if sid not in with_face]

    db.query(ClassSession).filter(ClassSession.status == "active", ClassSession.id != session_id).update({"status": "paused"})

    now = datetime.now(timezone.utc)
    if sess.actual_start is None:
        sess.actual_start = now
    sess.status = "active"
    db.commit()

    engine = PresenceEngine(
        session_id=sess.id,
        session_start=sess.actual_start,
        planned_end=sess.planned_end,
        late_grace_minutes=sess.late_grace_minutes,
        absent_gap_seconds=sess.absent_gap_seconds,
    )
    engine.register_students(list(student_info.keys()))
    request.app.state.worker.bind_session(engine, gallery, student_info)
    return {
        "ok": True,
        "session_id": sess.id,
        "status": "active",
        "gallery_vectors": len(gallery),
        "students_without_face": missing_face,
    }


@router.post("/sessions/{session_id}/close")
def close_session(session_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    sess = db.query(ClassSession).filter(ClassSession.id == session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Không tìm thấy buổi học")

    now = datetime.now(timezone.utc)
    worker = request.app.state.worker
    if worker.presence and worker.presence.session_id == session_id:
        summary = worker.presence.finalize_session(now)
        for item in summary:
            lg = (
                db.query(AttendanceLog)
                .filter(AttendanceLog.session_id == session_id, AttendanceLog.student_id == item["student_id"])
                .first()
            )
            if not lg:
                lg = AttendanceLog(session_id=session_id, student_id=item["student_id"])
                db.add(lg)
            lg.status = item["status"]
            lg.first_seen_at = item["first_seen_at"]
            lg.last_seen_at = item["last_seen_at"]
            lg.total_present_sec = item["total_present_sec"]
            lg.presence_ratio = item["presence_ratio"]
        worker.bind_session(None, [], {})

    sess.status = "closed"
    sess.actual_end = now
    db.commit()
    return {"ok": True, "session_id": session_id, "status": "closed"}


@router.get("/sessions/{session_id}/roster")
def get_session_roster(session_id: int, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    sess = db.query(ClassSession).filter(ClassSession.id == session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Không tìm thấy buổi học")

    rows = (
        db.query(Enrollment, Student)
        .join(Student, Enrollment.student_id == Student.id)
        .filter(Enrollment.class_id == sess.class_id)
        .order_by(Student.student_code.asc())
        .all()
    )
    logs_map = {lg.student_id: lg for lg in db.query(AttendanceLog).filter(AttendanceLog.session_id == session_id).all()}
    worker = request.app.state.worker
    live_engine = worker.presence if (worker.presence and worker.presence.session_id == session_id) else None
    now = datetime.now(timezone.utc)
    start_ref = sess.actual_start or sess.planned_start
    end_ref = sess.actual_end if (sess.actual_end and not live_engine) else now
    total_sec = max(60.0, (end_ref - start_ref).total_seconds())

    out = []
    for _, st in rows:
        lg = logs_map.get(st.id)
        if live_engine and st.id in live_engine.students:
            pst = live_engine.students[st.id]
            p_sec = round(pst.total_seconds(now), 1)
            out.append(
                {
                    "student_id": st.id,
                    "student_code": st.student_code,
                    "full_name": st.full_name,
                    "status": pst.status,
                    "first_seen_at": pst.first_seen_at.isoformat() if pst.first_seen_at else None,
                    "last_seen_at": pst.last_seen_at.isoformat() if pst.last_seen_at else None,
                    "total_present_sec": p_sec,
                    "presence_ratio": round(min(1.0, p_sec / total_sec), 4),
                    "is_manual_override": pst.is_manual_override,
                    "manual_note": pst.manual_note,
                }
            )
        else:
            out.append(
                {
                    "student_id": st.id,
                    "student_code": st.student_code,
                    "full_name": st.full_name,
                    "status": lg.status if lg else "absent",
                    "first_seen_at": lg.first_seen_at.isoformat() if (lg and lg.first_seen_at) else None,
                    "last_seen_at": lg.last_seen_at.isoformat() if (lg and lg.last_seen_at) else None,
                    "total_present_sec": lg.total_present_sec if lg else 0.0,
                    "presence_ratio": lg.presence_ratio if lg else 0.0,
                    "is_manual_override": lg.is_manual_override if lg else False,
                    "manual_note": lg.manual_note if lg else None,
                }
            )
    return out


@router.post("/sessions/{session_id}/override")
def manual_override(
    session_id: int,
    body: ManualOverrideReq,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if body.status not in VALID_STATUS:
        raise HTTPException(status_code=400, detail="Trạng thái không hợp lệ")
    lg = (
        db.query(AttendanceLog)
        .filter(AttendanceLog.session_id == session_id, AttendanceLog.student_id == body.student_id)
        .first()
    )
    if not lg:
        lg = AttendanceLog(session_id=session_id, student_id=body.student_id)
        db.add(lg)
    lg.status = body.status
    lg.is_manual_override = True
    lg.manual_note = body.note
    _audit(db, user.username, "manual_override", "attendance_log", f"{session_id}:{body.student_id}", body.model_dump())
    db.commit()

    worker = request.app.state.worker
    if worker.presence and worker.presence.session_id == session_id and body.student_id in worker.presence.students:
        st = worker.presence.students[body.student_id]
        st.status = body.status
        st.is_manual_override = True
        st.manual_note = body.note

    return {"ok": True}


# ----------------------------------------------------------------------------
# 5. Quét khuôn mặt & lưu mẫu
# ----------------------------------------------------------------------------
@router.post("/snapshots/capture")
def capture_snapshot(body: SnapshotCaptureReq, request: Request, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    worker = request.app.state.worker
    frame = worker.capture_raw_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="Camera chưa sẵn sàng để chụp ảnh")

    # Gợi ý nhận diện theo lớp (nếu có) hoặc theo toàn bộ sinh viên đã lưu; không đụng vào trạng thái điểm danh đang chạy.
    if body.class_id:
        gallery, student_info = load_class_gallery(db, body.class_id)
    else:
        gallery, student_info = load_all_gallery(db)
    matcher = ClassMatcher()
    matcher.load_gallery(gallery)

    detected = worker.detect_and_embed_snapshot(frame, matcher=matcher, names=student_info)
    entry = request.app.state.snapshots.put(body.class_id or 0, body.session_id, frame, detected)
    return {
        "snapshot_id": entry.snapshot_id,
        "image_url": f"/api/snapshots/{entry.snapshot_id}/image",
        "expires_in_sec": app_config.snapshot.ttl_seconds,
        "detector_ready": worker.detector.session is not None,
        "recognizer_ready": worker.recognizer.session is not None,
        "faces": [
            {
                "face_id": f.face_id,
                "bbox_norm": f.bbox_norm,
                "face_px": f.face_px,
                "tier": f.tier,
                "quality_ok": f.quality_ok,
                "quality_reason": f.quality_reason,
                "quality_score": f.quality_score,
                "suggested_student_id": f.suggested_student_id,
                "suggested_student_code": f.suggested_student_code,
                "suggested_student_name": f.suggested_student_name,
                "cosine": f.cosine,
            }
            for f in entry.faces.values()
        ],
    }


@router.get("/snapshots/{snapshot_id}/image")
def get_snapshot_image(snapshot_id: str, request: Request, user: User = Depends(get_current_user_media)):
    entry = request.app.state.snapshots.get(snapshot_id)
    if not entry or not Path(entry.image_path).exists():
        raise HTTPException(status_code=404, detail="Ảnh chụp không tồn tại hoặc đã hết hạn")
    return FileResponse(entry.image_path, media_type="image/jpeg")


@router.post("/snapshots/assign")
def assign_snapshot_faces(
    body: SnapshotAssignReq,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    entry = request.app.state.snapshots.get(body.snapshot_id)
    if not entry:
        raise HTTPException(status_code=404, detail="Ảnh chụp đã hết hạn, vui lòng chụp lại")

    # Kiểm tra trước khi ghi để không lưu dở dang
    for item in body.assignments:
        if item.new_student:
            code = _clean(item.new_student.student_code)
            if not code or not _clean(item.new_student.full_name):
                raise HTTPException(status_code=400, detail="Sinh viên mới cần có mã sinh viên và họ tên")
            if db.query(Student).filter(Student.student_code == code).first():
                raise HTTPException(status_code=400, detail=f"Mã sinh viên {code} đã tồn tại, hãy chọn sinh viên có sẵn")
        elif item.student_id is not None:
            if not db.query(Student).filter(Student.id == item.student_id).first():
                raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên được chọn")
        else:
            raise HTTPException(status_code=400, detail="Mỗi khuôn mặt cần chọn sinh viên có sẵn hoặc nhập sinh viên mới")

    img = imread_unicode(entry.image_path)
    crops_dir = BACKEND_DIR / "data" / "snapshots" / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    touched: Dict[int, int] = {}
    for item in body.assignments:
        face = entry.faces.get(item.face_id)
        if not face or face.embedding is None:
            continue

        if item.new_student:
            ns = item.new_student
            st = Student(student_code=_clean(ns.student_code), full_name=_clean(ns.full_name), email=_clean(ns.email) or None)
            db.add(st)
            db.flush()
            db.add(Consent(student_id=st.id, granted=True))
            if entry.class_id:
                db.add(Enrollment(class_id=entry.class_id, student_id=st.id))
            student_id = st.id
        else:
            student_id = int(item.student_id)  # type: ignore[arg-type]

        crop_rel = None
        if img is not None:
            x1, y1, x2, y2 = face.bbox_px
            crop = img[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
            if crop.size > 0:
                fname = f"stu_{student_id}_{entry.snapshot_id}_{face.face_id}.jpg"
                if imwrite_unicode(crops_dir / fname, crop):
                    crop_rel = f"data/snapshots/crops/{fname}"

        db.add(
            FaceEmbedding(
                student_id=student_id,
                embedding_enc=encrypt_embedding(face.embedding),
                model_name="w600k_mbf",
                quality_score=face.quality_score,
                source_type=item.source_type if item.source_type in ("snapshot_assign", "supplement", "upload") else "snapshot_assign",
                crop_path=crop_rel,
                is_active=True,
            )
        )
        touched[student_id] = touched.get(student_id, 0) + 1
        saved_count += 1

    _audit(db, user.username, "assign_faces", "snapshot", entry.snapshot_id, {"saved": saved_count})
    db.commit()
    _reload_worker_gallery(request, db)

    return {"ok": True, "saved_embeddings": saved_count, "student_ids": list(touched.keys())}


# ----------------------------------------------------------------------------
# 6. Cảnh báo giả mạo & xuất Excel
# ----------------------------------------------------------------------------
@router.get("/sessions/{session_id}/spoof-alerts")
def list_spoof_alerts(session_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    alerts = (
        db.query(SpoofAlert)
        .filter(SpoofAlert.session_id == session_id)
        .order_by(SpoofAlert.id.desc())
        .limit(50)
        .all()
    )
    return [
        {
            "id": a.id,
            "student_id": a.student_id,
            "track_id": a.track_id,
            "liveness_score": a.liveness_score,
            "face_px": a.face_px,
            "created_at": a.created_at.isoformat(),
        }
        for a in alerts
    ]


@router.get("/sessions/{session_id}/export-excel")
def download_session_excel(session_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user_media)):
    try:
        out_path = export_session_excel(db, session_id, BACKEND_DIR / "data" / "exports")
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return FileResponse(
        path=str(out_path),
        filename=out_path.name,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
