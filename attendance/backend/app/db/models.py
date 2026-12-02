from __future__ import annotations
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship
from sqlalchemy.types import TypeDecorator
from app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """SQLite khong luu tzinfo -> doc ra datetime naive. Type nay luon tra ve datetime co tz UTC."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    full_name = Column(String(128), nullable=False)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(20), nullable=False, default="lecturer")  # admin | lecturer
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    source = Column(String(255), nullable=False, default="0")
    backend = Column(String(32), nullable=False, default="DSHOW")
    room = Column(String(64), nullable=True)
    width = Column(Integer, default=1280)
    height = Column(Integer, default=720)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)


class ClassRoom(Base):
    __tablename__ = "classes"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(150), nullable=False)
    semester = Column(String(32), nullable=False, default="2026-1")
    lecturer_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    camera_id = Column(Integer, ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)

    lecturer = relationship("User")
    camera = relationship("Camera")
    enrollments = relationship("Enrollment", back_populates="classroom", cascade="all, delete-orphan")
    schedules = relationship("ClassSchedule", back_populates="classroom", cascade="all, delete-orphan")
    sessions = relationship("ClassSession", back_populates="classroom", cascade="all, delete-orphan")


class Student(Base):
    __tablename__ = "students"

    id = Column(Integer, primary_key=True, index=True)
    student_code = Column(String(32), unique=True, nullable=False, index=True)
    full_name = Column(String(128), nullable=False)
    email = Column(String(128), nullable=True)
    avatar_path = Column(String(255), nullable=True)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)

    enrollments = relationship("Enrollment", back_populates="student", cascade="all, delete-orphan")
    embeddings = relationship("FaceEmbedding", back_populates="student", cascade="all, delete-orphan")
    consents = relationship("Consent", back_populates="student", cascade="all, delete-orphan")


class Enrollment(Base):
    __tablename__ = "enrollments"
    __table_args__ = (
        UniqueConstraint("class_id", "student_id", name="uq_enrollment_class_student"),
        Index("ix_enrollment_class", "class_id"),
    )

    id = Column(Integer, primary_key=True)
    class_id = Column(Integer, ForeignKey("classes.id", ondelete="CASCADE"), nullable=False)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    enrolled_at = Column(UTCDateTime, default=utcnow, nullable=False)

    classroom = relationship("ClassRoom", back_populates="enrollments")
    student = relationship("Student", back_populates="enrollments")


class Consent(Base):
    __tablename__ = "consents"

    id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    consent_version = Column(String(32), nullable=False, default="ND13-2023-v1")
    granted = Column(Boolean, nullable=False, default=True)
    granted_at = Column(UTCDateTime, default=utcnow, nullable=False)
    revoked_at = Column(UTCDateTime, nullable=True)
    note = Column(Text, nullable=True)

    student = relationship("Student", back_populates="consents")


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"
    __table_args__ = (Index("ix_face_emb_student_active", "student_id", "is_active"),)

    id = Column(Integer, primary_key=True)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    embedding_enc = Column(LargeBinary, nullable=False)
    model_name = Column(String(64), nullable=False, default="w600k_mbf")
    quality_score = Column(Float, nullable=False, default=0.0)
    source_type = Column(String(32), nullable=False, default="snapshot_assign")  # snapshot_assign | supplement | upload
    crop_path = Column(String(255), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)

    student = relationship("Student", back_populates="embeddings")


class ClassSchedule(Base):
    __tablename__ = "class_schedules"

    id = Column(Integer, primary_key=True)
    class_id = Column(Integer, ForeignKey("classes.id", ondelete="CASCADE"), nullable=False, index=True)
    day_of_week = Column(Integer, nullable=False)  # 0=Mon .. 6=Sun
    start_time = Column(String(8), nullable=False)  # "07:30"
    end_time = Column(String(8), nullable=False)    # "09:10"
    room = Column(String(64), nullable=True)

    classroom = relationship("ClassRoom", back_populates="schedules")


class ClassSession(Base):
    __tablename__ = "class_sessions"
    __table_args__ = (Index("ix_session_class_status", "class_id", "status"),)

    id = Column(Integer, primary_key=True, index=True)
    class_id = Column(Integer, ForeignKey("classes.id", ondelete="CASCADE"), nullable=False)
    schedule_id = Column(Integer, ForeignKey("class_schedules.id", ondelete="SET NULL"), nullable=True)
    title = Column(String(150), nullable=False)
    status = Column(String(24), nullable=False, default="scheduled")  # scheduled | active | paused | closed
    planned_start = Column(UTCDateTime, nullable=False)
    planned_end = Column(UTCDateTime, nullable=False)
    actual_start = Column(UTCDateTime, nullable=True)
    actual_end = Column(UTCDateTime, nullable=True)
    late_grace_minutes = Column(Integer, nullable=False, default=10)
    absent_gap_seconds = Column(Integer, nullable=False, default=120)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)

    classroom = relationship("ClassRoom", back_populates="sessions")
    intervals = relationship("PresenceInterval", back_populates="session", cascade="all, delete-orphan")
    logs = relationship("AttendanceLog", back_populates="session", cascade="all, delete-orphan")


class PresenceInterval(Base):
    __tablename__ = "presence_intervals"
    __table_args__ = (Index("ix_interval_session_student", "session_id", "student_id"),)

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("class_sessions.id", ondelete="CASCADE"), nullable=False)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    start_ts = Column(UTCDateTime, nullable=False)
    end_ts = Column(UTCDateTime, nullable=True)
    duration_sec = Column(Float, nullable=False, default=0.0)
    avg_confidence = Column(Float, nullable=False, default=0.0)
    source = Column(String(24), nullable=False, default="auto")  # auto | manual

    session = relationship("ClassSession", back_populates="intervals")
    student = relationship("Student")


class AttendanceLog(Base):
    __tablename__ = "attendance_logs"
    __table_args__ = (
        UniqueConstraint("session_id", "student_id", name="uq_att_log_session_student"),
        Index("ix_att_log_session", "session_id"),
    )

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("class_sessions.id", ondelete="CASCADE"), nullable=False)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="CASCADE"), nullable=False)
    # State machine: absent | present | late | left_early | excused
    status = Column(String(24), nullable=False, default="absent")
    first_seen_at = Column(UTCDateTime, nullable=True)
    last_seen_at = Column(UTCDateTime, nullable=True)
    total_present_sec = Column(Float, nullable=False, default=0.0)
    presence_ratio = Column(Float, nullable=False, default=0.0)  # 0.0 -> 1.0
    is_manual_override = Column(Boolean, nullable=False, default=False)
    manual_note = Column(Text, nullable=True)
    updated_at = Column(UTCDateTime, default=utcnow, onupdate=utcnow, nullable=False)

    session = relationship("ClassSession", back_populates="logs")
    student = relationship("Student")


class SpoofAlert(Base):
    __tablename__ = "spoof_alerts"
    __table_args__ = (Index("ix_spoof_session_ts", "session_id", "created_at"),)

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("class_sessions.id", ondelete="CASCADE"), nullable=False)
    student_id = Column(Integer, ForeignKey("students.id", ondelete="SET NULL"), nullable=True)
    track_id = Column(Integer, nullable=True)
    liveness_score = Column(Float, nullable=False)
    face_px = Column(Float, nullable=False)
    evidence_path = Column(String(255), nullable=True)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("ix_audit_created", "created_at"),)

    id = Column(Integer, primary_key=True)
    actor_username = Column(String(64), nullable=False)
    action = Column(String(64), nullable=False)
    target_type = Column(String(64), nullable=False)
    target_id = Column(String(64), nullable=True)
    detail_json = Column(Text, nullable=True)
    created_at = Column(UTCDateTime, default=utcnow, nullable=False)