from __future__ import annotations
import base64
import hashlib
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
import numpy as np
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.config import env_settings

_ph = PasswordHasher()
JWT_ALGO = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 12


def hash_password(plain: str) -> str:
    return _ph.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return _ph.verify(hashed, plain)
    except VerifyMismatchError:
        return False


def create_access_token(subject: str, role: str, extra: Optional[Dict[str, Any]] = None) -> str:
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "sub": subject,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)).timestamp()),
    }
    if extra:
        payload.update(extra)
    return jwt.encode(payload, env_settings.JWT_SECRET, algorithm=JWT_ALGO)


def decode_access_token(token: str) -> Dict[str, Any]:
    return jwt.decode(token, env_settings.JWT_SECRET, algorithms=[JWT_ALGO])


def _get_aes_key() -> bytes:
    raw = env_settings.EMBEDDING_KEY.encode("utf-8")
    try:
        decoded = base64.b64decode(raw)
        if len(decoded) in (16, 24, 32):
            return decoded if len(decoded) == 32 else hashlib.sha256(decoded).digest()
    except Exception:
        pass
    return hashlib.sha256(raw).digest()


def encrypt_embedding(vec: np.ndarray) -> bytes:
    # Ma hoa vector float32 (512D) bang AES-256-GCM: nonce (12B) + ciphertext
    arr = np.asarray(vec, dtype=np.float32).flatten()
    norm = np.linalg.norm(arr)
    if norm > 1e-8:
        arr = arr / norm
    nonce = os.urandom(12)
    aes = AESGCM(_get_aes_key())
    ct = aes.encrypt(nonce, arr.tobytes(), None)
    return nonce + ct


def decrypt_embedding(blob: bytes) -> np.ndarray:
    # Giai ma AES-256-GCM ve vector numpy float32
    if not blob or len(blob) < 28:
        raise ValueError("Invalid encrypted embedding blob")
    nonce, ct = blob[:12], blob[12:]
    aes = AESGCM(_get_aes_key())
    raw = aes.decrypt(nonce, ct, None)
    return np.frombuffer(raw, dtype=np.float32).copy()