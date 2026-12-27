from __future__ import annotations
from typing import Any
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from .media import (
    is_valid_mp4_boxes,
    _normalize_pcm16_wav,
    wav_rms_dbfs,
    _chunked_copy_verify,
    _file_sha256,
)


def _render_window_media(job: dict[str, Any]) -> dict[str, Any]:
    """Encode local scratch media, verify boxes + RMS, then chunk-copy to out."""
    ffmpeg_bin = str(job["ffmpeg_bin"])
    out_media_dir = Path(job["out_media_dir"])
    tag = str(job["tag"])
    st = float(job["start_s"])
    dur = float(job["duration_s"])

    with tempfile.TemporaryDirectory(prefix="wb_slice_") as td:
        tdp = Path(td)
        # 1. Bit-identical mute video V_full with even dimensions and fast start
        v_tmp = tdp / f"{tag}__V_full.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-ss",
                f"{st:.3f}",
                "-t",
                f"{dur:.3f}",
                "-i",
                job["video_mp4"],
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(v_tmp),
            ],
            check=True,
        )
        if not is_valid_mp4_boxes(v_tmp):
            raise RuntimeError(f"Encoded MP4 failed ftyp+moov check: {v_tmp}")

        def _cut_wav(src: str, name: str) -> Path:
            dst_w = tdp / name
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-v",
                    "error",
                    "-nostdin",
                    "-y",
                    "-ss",
                    f"{st:.3f}",
                    "-t",
                    f"{dur:.3f}",
                    "-i",
                    src,
                    "-vn",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(dst_w),
                ],
                check=True,
            )
            return dst_w

        a1_raw = _cut_wav(job["stem_a1_wav"], f"{tag}__a1_raw.wav")
        a2_raw = _cut_wav(job["stem_a2_wav"], f"{tag}__a2_raw.wav")
        bg_tmp = _cut_wav(job["stem_bg_wav"], f"{tag}__bg_raw.wav")
        mix_raw = _cut_wav(job["mix_wav"], f"{tag}__aumix_raw.wav")

        # Verify real studio acoustic signal (> -65 dBFS) and loudness-normalize all active stems
        # to uniform -20.0 dBFS (eliminating 24-bit headroom attenuation & inter-stem loudness cues)
        a1_tmp = tdp / f"{tag}__a1.wav"
        a2_tmp = tdp / f"{tag}__a2.wav"
        mix_tmp = tdp / f"{tag}__aumix.wav"
        raw_db_a1, rms_a1, db_a1 = _normalize_pcm16_wav(a1_raw, a1_tmp)
        raw_db_a2, _rms_a2, db_a2 = _normalize_pcm16_wav(a2_raw, a2_tmp)
        raw_db_mix, _rms_mix, db_mix = _normalize_pcm16_wav(mix_raw, mix_tmp)

        # Build B3a irrelevant -18dB background keep track
        # Normalize bg stem to -18 dB relative to normalized a1 RMS (+18 dB foreground SNR).
        rms_bg, _ = wav_rms_dbfs(bg_tmp)
        target_bg_gain = (
            rms_a1 * (10.0 ** (-18.0 / 20.0)) / max(rms_bg, 1e-6) if rms_bg > 0 else 0.0
        )
        a1_bg_tmp = tdp / f"{tag}__a1_bg_keep.wav"
        with wave.open(str(a1_tmp), "rb") as w1, wave.open(str(bg_tmp), "rb") as wbg:
            n = min(w1.getnframes(), wbg.getnframes())
            s1 = struct.unpack(f"<{n}h", w1.readframes(n))
            sbg = struct.unpack(f"<{n}h", wbg.readframes(n))
            mixed = [
                max(-32767, min(32767, round(x1 + target_bg_gain * xbg)))
                for x1, xbg in zip(s1, sbg, strict=True)
            ]
        with wave.open(str(a1_bg_tmp), "wb") as wo:
            wo.setnchannels(1)
            wo.setsampwidth(2)
            wo.setframerate(16000)
            wo.writeframes(struct.pack(f"<{len(mixed)}h", *mixed))

        # Build exact 0.0 RMS digital silence WAV matching duration
        sil_tmp = tdp / f"{tag}__silence.wav"
        n_sil = round(dur * 16000)
        with wave.open(str(sil_tmp), "wb") as ws:
            ws.setnchannels(1)
            ws.setsampwidth(2)
            ws.setframerate(16000)
            ws.writeframes(b"\x00\x00" * n_sil)
        rms_sil, db_sil = wav_rms_dbfs(sil_tmp)
        if rms_sil != 0.0:
            raise RuntimeError(f"Silent trap WAV is non-zero RMS: {rms_sil}")

        # Sequential chunk-copy & fsync to final destination
        persisted: dict[str, dict[str, Any]] = {}
        for key, src_f in (
            ("video_full", v_tmp),
            ("audio_a1", a1_tmp),
            ("audio_a2", a2_tmp),
            ("audio_a1_bg_keep", a1_bg_tmp),
            ("audio_silence", sil_tmp),
            ("audio_mix", mix_tmp),
        ):
            dst_f = out_media_dir / src_f.name
            sz = _chunked_copy_verify(src_f, dst_f)
            persisted[key] = {
                "rel_path": f"media/{src_f.name}",
                "bytes": sz,
                "sha256": _file_sha256(dst_f),
            }

    return {
        "tag": tag,
        "media": persisted,
        "acoustics": {
            "a1_raw_rms_dbfs": raw_db_a1,
            "a2_raw_rms_dbfs": raw_db_a2,
            "mix_raw_rms_dbfs": raw_db_mix,
            "a1_norm_rms_dbfs": db_a1,
            "a2_norm_rms_dbfs": db_a2,
            "mix_norm_rms_dbfs": db_mix,
            "bg_keep_snr_db": 18.0,
            "silence_rms": rms_sil,
            "silence_dbfs": db_sil,
        },
    }
