from __future__ import annotations
from pathlib import Path
from typing import Any, List, Union
import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class CameraCfg(BaseModel):
    source: Union[int, str] = 0
    backend: str = "DSHOW"
    width: int = 1280
    height: int = 720
    fps: int = 30
    reconnect_delay_sec: float = 2.0


class DetectCfg(BaseModel):
    model_pack: str = "buffalo_s"
    det_model_path: str = "models/det_500m.onnx"
    rec_model_path: str = "models/w600k_mbf.onnx"
    antispoof_model_path: str = "models/minifasnet_v2.onnx"
    det_size: List[int] = [640, 640]
    det_thresh: float = 0.5
    nms_thresh: float = 0.4
    detect_interval_ms: int = 400
    track_interval_ms: int = 100


class ThresholdsCfg(BaseModel):
    cosine_match: float = 0.45
    margin: float = 0.05
    min_face_px_full: int = 80
    min_face_px_recog: int = 45
    liveness_thresh: float = 0.55
    vote_window: int = 5
    vote_min_hits: int = 3
    min_sharpness: float = 35.0
    max_yaw_deg: float = 35.0
    max_pitch_deg: float = 30.0


class PresenceCfg(BaseModel):
    late_grace_minutes: int = 10
    absent_gap_seconds: int = 120
    tick_interval_sec: float = 1.0


class SnapshotCfg(BaseModel):
    ttl_seconds: int = 300


class RetentionCfg(BaseModel):
    snapshot_days: int = 7
    evidence_days: int = 30
    audit_log_days: int = 180


class YamlAppConfig(BaseModel):
    camera: CameraCfg = CameraCfg()
    detect: DetectCfg = DetectCfg()
    thresholds: ThresholdsCfg = ThresholdsCfg()
    presence: PresenceCfg = PresenceCfg()
    snapshot: SnapshotCfg = SnapshotCfg()
    retention: RetentionCfg = RetentionCfg()


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )
    DATABASE_URL: str = "sqlite:///./data/attendance.db"
    JWT_SECRET: str = "smart-classroom-attendance-jwt-secret-key-2026"
    EMBEDDING_KEY: str = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"


def load_yaml_config(path: Path | None = None) -> YamlAppConfig:
    cfg_path = path or (BACKEND_DIR / "config.yaml")
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return YamlAppConfig(**raw)
    return YamlAppConfig()


def save_yaml_config(cfg: YamlAppConfig, path: Path | None = None) -> None:
    cfg_path = path or (BACKEND_DIR / "config.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.model_dump(), f, allow_unicode=True, sort_keys=False)


env_settings = EnvSettings()
app_config = load_yaml_config()