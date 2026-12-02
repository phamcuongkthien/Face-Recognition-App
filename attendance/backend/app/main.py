from __future__ import annotations
import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.ai.presence_engine import PresenceEngine
from app.ai.worker import AIWorker
from app.api.routes import load_class_gallery, router
from app.core.imgio import imwrite_unicode
from app.config import BACKEND_DIR, app_config, env_settings
from app.core.logging_setup import setup_logging
from app.db.models import ClassSession, PresenceInterval, SpoofAlert
from app.db.session import Base, SessionLocal, engine
from app.realtime.ws_hub import WebSocketHub
from app.services.snapshot_store import SnapshotStore

setup_logging(env_settings.LOG_LEVEL, BACKEND_DIR / "data" / "logs")
logger = logging.getLogger(__name__)


def _handle_interval_closed(session_id: int, item: dict) -> None:
    db = SessionLocal()
    try:
        db.add(
            PresenceInterval(
                session_id=session_id,
                student_id=item["student_id"],
                start_ts=item["start_ts"],
                end_ts=item["end_ts"],
                duration_sec=item["duration_sec"],
                avg_confidence=item["avg_confidence"],
                source="auto",
            )
        )
        db.commit()
    except Exception as exc:
        logger.exception("Loi luu presence_interval: %s", exc)
    finally:
        db.close()


def _handle_spoof_alert(ws_hub: WebSocketHub, session_id: int, info: dict, frame) -> None:
    ev_dir = BACKEND_DIR / "data" / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    fname = f"spoof_s{session_id}_t{info['track_id']}_{int(datetime.now().timestamp())}.jpg"
    fpath = ev_dir / fname
    imwrite_unicode(fpath, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    db = SessionLocal()
    try:
        alert = SpoofAlert(
            session_id=session_id,
            student_id=info.get("student_id"),
            track_id=info.get("track_id"),
            liveness_score=info["liveness_score"],
            face_px=info["face_px"],
            evidence_path=f"data/evidence/{fname}",
        )
        db.add(alert)
        db.commit()
        ws_hub.broadcast_threadsafe(
            {
                "type": "spoof_alert",
                "ts": datetime.now(timezone.utc).isoformat(),
                "session_id": session_id,
                "data": info,
            }
        )
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    ws_hub = WebSocketHub()
    ws_hub.set_loop(asyncio.get_running_loop())

    worker = AIWorker(
        cfg=app_config,
        on_metadata=ws_hub.broadcast_threadsafe,
        on_interval_closed=_handle_interval_closed,
        on_spoof_alert=lambda sid, info, fr: _handle_spoof_alert(ws_hub, sid, info, fr),
    )
    app.state.ws_hub = ws_hub
    app.state.worker = worker
    app.state.snapshots = SnapshotStore(
        BACKEND_DIR / "data" / "snapshots", ttl_seconds=app_config.snapshot.ttl_seconds
    )

    # Khoi phuc buoi hoc dang active neu server bi restart
    db = SessionLocal()
    try:
        active_sess = db.query(ClassSession).filter(ClassSession.status == "active").first()
        if active_sess:
            gallery, student_info = load_class_gallery(db, active_sess.class_id)
            pe = PresenceEngine(
                session_id=active_sess.id,
                session_start=active_sess.actual_start or active_sess.planned_start,
                planned_end=active_sess.planned_end,
                late_grace_minutes=active_sess.late_grace_minutes,
                absent_gap_seconds=active_sess.absent_gap_seconds,
            )
            pe.register_students(list(student_info.keys()))
            ivs = db.query(PresenceInterval).filter(PresenceInterval.session_id == active_sess.id).all()
            acc: dict[int, float] = {}
            for iv in ivs:
                acc[iv.student_id] = acc.get(iv.student_id, 0.0) + iv.duration_sec
            for sid, dur in acc.items():
                pe.restore_student(sid, "present", active_sess.actual_start, None, dur)
            worker.bind_session(pe, gallery, student_info)
            logger.info("Da khoi phuc buoi hoc active id=%d", active_sess.id)
    finally:
        db.close()

    worker.start()
    yield
    worker.stop()


app = FastAPI(title="Smart Classroom Attendance API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    hub: WebSocketHub = app.state.ws_hub
    await hub.connect(ws)
    try:
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text('{"type":"pong"}')
    except WebSocketDisconnect:
        hub.disconnect(ws)
    except Exception:
        hub.disconnect(ws)