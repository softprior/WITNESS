from __future__ import annotations
from typing import Any
import os
import re
import time
import subprocess
from pathlib import Path
from .media import _is_valid_mp4_file, _is_valid_wav_file, _sequential_copy_atomic

_FFMPEG_VP9_CACHE = {}


def _ffmpeg_supports_vp9(ffmpeg_bin: str) -> bool:
    """Return True only if ffmpeg >= 4.x (MP4 vp09 FourCC demuxer) AND includes a VP9 decoder."""
    cached = _FFMPEG_VP9_CACHE.get(ffmpeg_bin)
    if cached is not None:
        return cached
    try:
        ver = subprocess.run(
            [ffmpeg_bin, "-version"],
            capture_output=True,
            text=True,
            check=False,
        )
        # Ancient ffmpeg 2.x/3.x (e.g. libswscale 3.x) lists vp9 in -decoders for WebM
        # but lacks the 2016 MP4 `vp09` FourCC demuxer mapping needed for Ego4D MP4s.
        ver_m = re.search(r"ffmpeg version\s+(?:n)?(\d+)\.", ver.stdout)
        major_ok = (ver.returncode == 0) and (ver_m is not None) and (int(ver_m.group(1)) >= 4)
        if not major_ok:
            _FFMPEG_VP9_CACHE[ffmpeg_bin] = False
            return False
        res = subprocess.run(
            [ffmpeg_bin, "-v", "quiet", "-decoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        ok = res.returncode == 0 and (" vp9 " in res.stdout or " libvpx-vp9 " in res.stdout)
    except OSError:
        ok = False
    _FFMPEG_VP9_CACHE[ffmpeg_bin] = ok
    return ok


def _slice_video_with_pyav(
    src_mp4: str, st: float, dur: float, local_v: Path, *, crf: int = 22
) -> None:
    """Encode a frame-accurate, video-only MP4 slice with even dimensions."""
    from fractions import Fraction
    import av

    en = float(st) + float(dur)
    with av.open(src_mp4) as in_c:
        if not in_c.streams.video:
            raise RuntimeError(f"No video stream in {src_mp4}")
        v_in = in_c.streams.video[0]
        v_in.thread_type = "AUTO"
        tb = float(v_in.time_base) if v_in.time_base is not None else (1.0 / 30.0)
        raw_rate = v_in.average_rate or v_in.guessed_rate or Fraction(30, 1)
        rate_int = max(1, min(60, round(float(raw_rate)))) if float(raw_rate) > 0 else 30
        out_w = max(2, int(v_in.codec_context.width) // 2 * 2)
        out_h = max(2, int(v_in.codec_context.height) // 2 * 2)

        if st > 0.0:
            try:
                in_c.seek(int(max(0.0, st - 1.0) * av.time_base), backward=True, any_frame=False)
            except Exception:
                in_c.seek(0)

        with av.open(
            str(local_v), mode="w", format="mp4", options={"movflags": "+faststart"}
        ) as out_c:
            v_out = None
            for cname, opts in (
                ("libx264", {"preset": "ultrafast", "crf": str(int(crf))}),
                ("libopenh264", {}),
                ("mpeg4", {}),
            ):
                try:
                    v_out = out_c.add_stream(cname, rate=rate_int)
                    if opts:
                        v_out.options = opts
                    break
                except Exception:
                    v_out = None
            if v_out is None:
                raise RuntimeError(
                    "PyAV found no usable MP4 video encoder (tried libx264/libopenh264/mpeg4)"
                )
            v_out.width = out_w
            v_out.height = out_h
            v_out.pix_fmt = "yuv420p"
            v_out.time_base = Fraction(1, rate_int)
            none_pict = getattr(getattr(av.video.frame, "PictureType", None), "NONE", None)

            written = 0
            for frame in in_c.decode(v_in):
                pts_s = (float(frame.pts) * tb) if frame.pts is not None else None
                if pts_s is not None:
                    if pts_s + 1e-3 < st:
                        continue
                    if pts_s > en + 1e-3:
                        break
                f_out = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                f_out.pts = written
                f_out.time_base = Fraction(1, rate_int)
                if none_pict is not None:
                    f_out.pict_type = none_pict
                for pkt in v_out.encode(f_out):
                    out_c.mux(pkt)
                written += 1
            for pkt in v_out.encode(None):
                out_c.mux(pkt)
            if written == 0:
                raise RuntimeError(f"PyAV decoded 0 frames in [{st:.3f}, {en:.3f}] from {src_mp4}")


def slice_av_segment(args: tuple[str, float, float, str, str, str]) -> dict[str, Any]:
    """Encode on seekable storage, then verify the copied media."""
    import tempfile

    src_mp4, st, en, dst_v_str, dst_a_str, ffmpeg_bin = args
    dst_v, dst_a = Path(dst_v_str), Path(dst_a_str)
    dst_v.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, round(en - st, 3))
    local_stage = Path(tempfile.gettempdir()) / f"witness-ffmpeg-stage-{os.getpid()}"
    local_stage.mkdir(parents=True, exist_ok=True)

    if not _is_valid_mp4_file(dst_v):
        local_v = local_stage / f"{dst_v.stem}.{os.getpid()}.{time.time_ns()}.mp4"
        try:
            if _ffmpeg_supports_vp9(ffmpeg_bin):
                ff_res = subprocess.run(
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
                        src_mp4,
                        "-an",
                        "-vf",
                        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "22",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(local_v),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ff_res.returncode != 0:
                    local_v.unlink(missing_ok=True)
                    _FFMPEG_VP9_CACHE[ffmpeg_bin] = False
                    _slice_video_with_pyav(src_mp4, st, dur, local_v, crf=22)
            else:
                _slice_video_with_pyav(src_mp4, st, dur, local_v, crf=22)
            if not _is_valid_mp4_file(local_v):
                raise RuntimeError(f"ffmpeg/PyAV produced invalid MP4 (missing moov): {local_v}")
            _sequential_copy_atomic(local_v, dst_v)
        finally:
            local_v.unlink(missing_ok=True)

    if not _is_valid_wav_file(dst_a):
        local_a = local_stage / f"{dst_a.stem}.{os.getpid()}.{time.time_ns()}.wav"
        try:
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
                    src_mp4,
                    "-vn",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(local_a),
                ],
                check=True,
            )
            if not _is_valid_wav_file(local_a):
                raise RuntimeError(f"ffmpeg produced invalid WAV: {local_a}")
            _sequential_copy_atomic(local_a, dst_a)
        finally:
            local_a.unlink(missing_ok=True)

    return {"video": str(dst_v), "audio": str(dst_a)}
