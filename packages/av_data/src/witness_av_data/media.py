from __future__ import annotations
from typing import Any
import os
import time
import wave
from pathlib import Path


def ensure_silent_wav(path: Path, duration_s: float = 1.0, sr: int = 16000) -> Path:
    if path.is_file() and path.stat().st_size > 44:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.wav")
    n_samples = max(1, round(duration_s * sr))
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_samples)
    os.replace(tmp, path)
    return path


def _check_one_media_file(modality: str, path_str: str) -> dict[str, Any]:
    """Validate file existence, non-zero byte size, and header readability."""
    p = Path(path_str)
    if not p.is_file():
        return {
            "ok": False,
            "reason": "missing_file",
            "size": -1,
            "path": path_str,
            "modality": modality,
        }
    sz = p.stat().st_size
    if sz <= 0:
        return {
            "ok": False,
            "reason": "empty_0_bytes",
            "size": 0,
            "path": path_str,
            "modality": modality,
        }
    with p.open("rb") as stream:
        head = stream.read(16)
    if modality == "image":
        valid_img = (
            head.startswith(b"\x89PNG\r\n\x1a\n")
            or head.startswith(b"\xff\xd8\xff")
            or head.startswith((b"GIF87a", b"GIF89a", b"BM"))
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")
        )
        if not valid_img:
            return {
                "ok": False,
                "reason": "unrecognized_image_header",
                "size": sz,
                "path": path_str,
                "modality": modality,
            }
        return {"ok": True, "reason": "ok", "size": sz, "path": path_str, "modality": modality}
    # Audio header check (WAV/RIFF, MP3/ID3, Ogg, FLAC, AIFF, M4A/MP4)
    if sz < 16:
        return {
            "ok": False,
            "reason": "truncated_audio_lt_16_bytes",
            "size": sz,
            "path": path_str,
            "modality": modality,
        }
    valid_aud = (
        head.startswith((b"RIFF", b"ID3", b"OggS", b"fLaC", b"FORM"))
        or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
        or (len(head) >= 8 and head[4:8] == b"ftyp")
    )
    if not valid_aud:
        return {
            "ok": False,
            "reason": "unrecognized_audio_header",
            "size": sz,
            "path": path_str,
            "modality": modality,
        }
    return {"ok": True, "reason": "ok", "size": sz, "path": path_str, "modality": modality}


def _is_valid_mp4_file(path: Path) -> bool:
    """Fast structural MP4 check: size >= 1024, ftyp header, and intact moov atom."""
    if not path.is_file():
        return False
    sz = path.stat().st_size
    if sz < 1024:
        return False
    with path.open("rb") as f:
        head = f.read(min(sz, 65536))
        if len(head) < 12 or head[4:8] != b"ftyp":
            return False
        if b"moov" in head:
            return True
        tail_len = min(sz, 524288)
        f.seek(sz - tail_len)
        tail = f.read(tail_len)
        return b"moov" in tail


def _is_valid_wav_file(path: Path) -> bool:
    """Fast structural WAV check: size >= 1024 and RIFF..WAVE header."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    with path.open("rb") as f:
        head = f.read(16)
    return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"


def _sequential_copy_atomic(src: Path, dst: Path) -> None:
    """Chunked sequential copy + size verification + atomic replace."""
    expected_size = src.stat().st_size
    if expected_size <= 0:
        raise ValueError(f"Refusing to copy empty encoded media: {src}")
    tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp")
    written = 0
    try:
        with src.open("rb") as fin, tmp_dst.open("wb") as fout:
            while chunk := fin.read(4 << 20):
                fout.write(chunk)
                written += len(chunk)
            fout.flush()
            try:
                os.fsync(fout.fileno())
            except OSError:
                pass
        actual_size = tmp_dst.stat().st_size
        if written != expected_size or actual_size != expected_size:
            raise OSError(
                f"Sequential copy size mismatch for {dst}: "
                f"expected={expected_size}, written={written}, actual={actual_size}"
            )
        os.replace(tmp_dst, dst)
    finally:
        tmp_dst.unlink(missing_ok=True)
