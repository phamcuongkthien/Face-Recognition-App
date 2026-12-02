from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional


@dataclass
class OpenInterval:
    start_ts: datetime
    last_seen_ts: datetime
    conf_sum: float = 0.0
    conf_count: int = 0

    @property
    def avg_conf(self) -> float:
        return round(self.conf_sum / max(1, self.conf_count), 4)


@dataclass
class StudentPresenceState:
    student_id: int
    status: str = "absent"  # absent | present | late | left_early | excused
    first_seen_at: Optional[datetime] = None
    last_seen_at: Optional[datetime] = None
    closed_duration_sec: float = 0.0
    open_interval: Optional[OpenInterval] = None
    is_manual_override: bool = False
    manual_note: Optional[str] = None

    def total_seconds(self, now: datetime) -> float:
        extra = 0.0
        if self.open_interval is not None:
            extra = max(0.0, (self.open_interval.last_seen_ts - self.open_interval.start_ts).total_seconds())
        return self.closed_duration_sec + extra


class PresenceEngine:
    """
    May trang thai giam sat hien dien theo buoi hoc:
    - Khi thay mat hop le: mo/gia han presence_interval.
    - Khi mat dau qua `absent_gap_seconds`: dong interval hien tai.
    - Khi chot buoi: tinh % hien dien va xep loai present / late / left_early / absent.
    """

    def __init__(
        self,
        session_id: int,
        session_start: datetime,
        planned_end: datetime,
        late_grace_minutes: int = 10,
        absent_gap_seconds: int = 120,
        min_present_ratio: float = 0.75,
    ) -> None:
        self.session_id = session_id
        self.session_start = self._ensure_tz(session_start)
        self.planned_end = self._ensure_tz(planned_end)
        self.late_grace_sec = late_grace_minutes * 60
        self.absent_gap_sec = absent_gap_seconds
        self.min_present_ratio = min_present_ratio
        self.students: Dict[int, StudentPresenceState] = {}

    @staticmethod
    def _ensure_tz(dt: datetime) -> datetime:
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)

    def register_students(self, student_ids: List[int]) -> None:
        for sid in student_ids:
            if sid not in self.students:
                self.students[sid] = StudentPresenceState(student_id=sid)

    def restore_student(
        self,
        student_id: int,
        status: str,
        first_seen_at: Optional[datetime],
        last_seen_at: Optional[datetime],
        closed_duration_sec: float,
        open_start_ts: Optional[datetime] = None,
        is_manual_override: bool = False,
        manual_note: Optional[str] = None,
    ) -> None:
        """Khoi phuc trang thai tu DB khi backend bi restart giua buoi."""
        st = StudentPresenceState(
            student_id=student_id,
            status=status,
            first_seen_at=self._ensure_tz(first_seen_at) if first_seen_at else None,
            last_seen_at=self._ensure_tz(last_seen_at) if last_seen_at else None,
            closed_duration_sec=closed_duration_sec,
            is_manual_override=is_manual_override,
            manual_note=manual_note,
        )
        if open_start_ts is not None:
            ost = self._ensure_tz(open_start_ts)
            lst = st.last_seen_at or ost
            st.open_interval = OpenInterval(start_ts=ost, last_seen_ts=lst)
        self.students[student_id] = st

    def on_face_seen(self, student_id: int, ts: datetime, confidence: float = 0.8) -> Optional[dict]:
        ts = self._ensure_tz(ts)
        if student_id not in self.students:
            self.students[student_id] = StudentPresenceState(student_id=student_id)
        st = self.students[student_id]

        if st.first_seen_at is None:
            st.first_seen_at = ts
        st.last_seen_at = ts

        if not st.is_manual_override and st.status == "absent":
            delay = (ts - self.session_start).total_seconds()
            st.status = "late" if delay > self.late_grace_sec else "present"

        if st.open_interval is None:
            st.open_interval = OpenInterval(
                start_ts=ts, last_seen_ts=ts, conf_sum=confidence, conf_count=1
            )
            return {"event": "interval_opened", "student_id": student_id, "start_ts": ts}

        gap = (ts - st.open_interval.last_seen_ts).total_seconds()
        if gap > self.absent_gap_sec:
            closed = self._close_interval(st)
            st.open_interval = OpenInterval(
                start_ts=ts, last_seen_ts=ts, conf_sum=confidence, conf_count=1
            )
            return {"event": "interval_rolled", "student_id": student_id, "closed": closed}

        st.open_interval.last_seen_ts = ts
        st.open_interval.conf_sum += confidence
        st.open_interval.conf_count += 1
        return None

    def tick(self, now: datetime) -> List[dict]:
        """Chay moi 1 giay de dong cac khoang vang mat qua absent_gap_seconds."""
        now = self._ensure_tz(now)
        closed_events: List[dict] = []
        for sid, st in self.students.items():
            if st.open_interval is not None:
                gap = (now - st.open_interval.last_seen_ts).total_seconds()
                if gap >= self.absent_gap_sec:
                    info = self._close_interval(st)
                    if info:
                        closed_events.append(info)
        return closed_events

    def finalize_session(self, end_ts: datetime) -> List[dict]:
        """Chot toan bo khoang mo va tinh ket qua cuoi buoi."""
        end_ts = self._ensure_tz(end_ts)
        total_session_sec = max(60.0, (end_ts - self.session_start).total_seconds())
        results: List[dict] = []

        for sid, st in self.students.items():
            if st.open_interval is not None:
                self._close_interval(st)

            present_sec = round(st.closed_duration_sec, 1)
            ratio = round(min(1.0, present_sec / total_session_sec), 4)

            if not st.is_manual_override:
                if st.first_seen_at is None or present_sec < 30.0:
                    st.status = "absent"
                else:
                    arrived_late = (st.first_seen_at - self.session_start).total_seconds() > self.late_grace_sec
                    left_early = (
                        st.last_seen_at is not None
                        and (end_ts - st.last_seen_at).total_seconds() > self.absent_gap_sec * 2
                        and ratio < self.min_present_ratio
                    )
                    if arrived_late:
                        st.status = "late"
                    elif left_early:
                        st.status = "left_early"
                    else:
                        st.status = "present"

            results.append(
                {
                    "student_id": sid,
                    "status": st.status,
                    "first_seen_at": st.first_seen_at,
                    "last_seen_at": st.last_seen_at,
                    "total_present_sec": present_sec,
                    "presence_ratio": ratio,
                }
            )
        return results

    def _close_interval(self, st: StudentPresenceState) -> Optional[dict]:
        iv = st.open_interval
        if iv is None:
            return None
        dur = max(1.0, (iv.last_seen_ts - iv.start_ts).total_seconds())
        st.closed_duration_sec += dur
        st.open_interval = None
        return {
            "student_id": st.student_id,
            "start_ts": iv.start_ts,
            "end_ts": iv.last_seen_ts,
            "duration_sec": round(dur, 2),
            "avg_confidence": iv.avg_conf,
        }