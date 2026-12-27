from __future__ import annotations
import hashlib
import math
import os
import struct
import wave
from pathlib import Path
from datetime import UTC, datetime


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _chunked_copy_verify(src: Path, dst: Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> int:
    """Sequential chunked copy + fsync + byte-count verification."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected_size = src.stat().st_size
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    written = 0
    with src.open("rb") as fin, tmp.open("wb") as fout:
        while buf := fin.read(chunk_bytes):
            fout.write(buf)
            written += len(buf)
        fout.flush()
        os.fsync(fout.fileno())
    if written != expected_size or tmp.stat().st_size != expected_size:
        tmp.unlink(missing_ok=True)
        raise OSError(
            f"Chunked copy size mismatch for {dst}: expected={expected_size}, written={written}"
        )
    os.replace(tmp, dst)
    return expected_size


def is_valid_mp4_boxes(path: Path) -> bool:
    """Verify MP4 has valid top-level ftyp AND moov boxes (never truncated)."""
    if not path.is_file() or path.stat().st_size < 32:
        return False
    size = path.stat().st_size
    found_ftyp = False
    found_moov = False
    offset = 0
    with path.open("rb") as f:
        while offset + 8 <= size:
            f.seek(offset)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            box_size, box_type = struct.unpack(">I4s", hdr)
            if box_size == 1:
                ext = f.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
            elif box_size == 0:
                box_size = size - offset
            if box_size < 8 or offset + box_size > size:
                return False
            if box_type == b"ftyp":
                found_ftyp = True
            elif box_type == b"moov":
                found_moov = True
            offset += box_size
    return found_ftyp and found_moov


def wav_rms_dbfs(path: Path) -> tuple[float, float]:
    """Return (rms_linear_0_to_1, rms_dbfs) of a 16-bit PCM WAV file using pure stdlib."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {wf.getsampwidth() * 8}-bit: {path}")
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    n_samples = len(raw) // 2
    if n_samples == 0:
        return 0.0, -120.0
    samples = struct.unpack(f"<{n_samples}h", raw)
    sq = sum((s / 32768.0) ** 2 for s in samples)
    rms = math.sqrt(sq / n_samples)
    db = 20.0 * math.log10(max(rms, 1e-6))
    return round(rms, 6), round(db, 2)


def _normalize_pcm16_wav(
    src_wav: Path,
    dst_wav: Path,
    *,
    target_dbfs: float = -20.0,
    min_raw_dbfs: float = -65.0,
) -> tuple[float, float, float]:
    """RMS-normalize active 16kHz PCM16 WAV to uniform target_dbfs without clipping.

    Eliminates both quiet 24-bit studio headroom (-45..-55 dBFS in raw URMP) and
    inter-stem loudness shortcuts between a1 and a2. Returns (raw_dbfs, out_rms, out_dbfs).
    """
    raw_rms, raw_db = wav_rms_dbfs(src_wav)
    if raw_db < min_raw_dbfs or raw_rms <= 0.0:
        raise RuntimeError(
            f"Stem {src_wav.name} is silent/near-silent: raw_dbfs={raw_db} < {min_raw_dbfs}"
        )
    with wave.open(str(src_wav), "rb") as wf:
        params = wf.getparams()
        n_frames = wf.getnframes()
        samples = struct.unpack(f"<{n_frames}h", wf.readframes(n_frames))
    peak = max((abs(s) for s in samples), default=1) / 32768.0
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = min(target_rms / raw_rms, 0.89 / max(peak, 1e-6))
    norm_samples = [max(-32767, min(32767, round(s * gain))) for s in samples]
    with wave.open(str(dst_wav), "wb") as wo:
        wo.setparams(params)
        wo.writeframes(struct.pack(f"<{len(norm_samples)}h", *norm_samples))
    out_rms, out_db = wav_rms_dbfs(dst_wav)
    return raw_db, out_rms, out_db
