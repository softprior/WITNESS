from __future__ import annotations
from typing import Any
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LETTERS_4 = ("A", "B", "C", "D")


def _resolve_ffmpeg() -> str:
    for cand in (os.environ.get("FFMPEG_BIN"), shutil.which("ffmpeg")):
        if cand and Path(cand).is_file():
            return str(cand)
    raise FileNotFoundError("Set FFMPEG_BIN or install ffmpeg on PATH")


def _resolve_ffprobe(ffmpeg_bin: str) -> str:
    sibling = Path(ffmpeg_bin).parent / "ffprobe"
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("ffprobe")
    if found:
        return found
    return "ffprobe"


def _probe_duration_sec(ffprobe_bin: str, mp4_path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(mp4_path),
            ],
            text=True,
            timeout=15,
        ).strip()
        val = float(out)
        if val > 0.5:
            return val
    except Exception:
        pass
    return 90.0


def extract_videomme_wavs(
    video_paths: dict[str, Path],
    wav_cache_dir: Path,
    *,
    cpu_workers: int = 32,
) -> tuple[dict[str, Path], dict[str, float], int]:
    """Extract 16kHz mono WAVs for all unique Video-MME Short MP4s in parallel."""
    ffmpeg_bin = _resolve_ffmpeg()
    ffprobe_bin = _resolve_ffprobe(ffmpeg_bin)
    wav_cache_dir.mkdir(parents=True, exist_ok=True)

    def _one(kv: tuple[str, Path]) -> tuple[str, Path, float, bool]:
        vid, mp4 = kv
        dur = _probe_duration_sec(ffprobe_bin, mp4)
        wav = wav_cache_dir / f"{vid}.wav"
        if wav.is_file() and wav.stat().st_size > 1000:
            return vid, wav, dur, False
        tmp = wav.with_suffix(f".part.{os.getpid()}.wav")
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(mp4),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(tmp),
            ],
            capture_output=True,
            check=False,
        )
        used_silence = False
        if res.returncode != 0 or not tmp.is_file() or tmp.stat().st_size <= 1000:
            tmp.unlink(missing_ok=True)
            # Only if MP4 genuinely lacks an audio stream, synthesize matched-length silent WAV
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=16000:cl=mono",
                    "-t",
                    f"{min(dur, 180.0):.2f}",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    str(tmp),
                ],
                check=True,
            )
            used_silence = True
        os.replace(tmp, wav)
        return vid, wav, dur, used_silence

    wav_map: dict[str, Path] = {}
    dur_map: dict[str, float] = {}
    silent_cnt = 0
    with ThreadPoolExecutor(
        max_workers=max(1, min(int(cpu_workers), len(video_paths) or 1))
    ) as pool:
        for vid, wav, dur, was_silent in pool.map(_one, sorted(video_paths.items())):
            wav_map[vid] = wav
            dur_map[vid] = dur
            if was_silent:
                silent_cnt += 1
    return wav_map, dur_map, silent_cnt


def load_videomme_short_items(
    rows: list[dict[str, Any]],
    videos_dir: Path,
    wav_map: dict[str, Path],
    dur_map: dict[str, float],
    *,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Build deterministic Video-MME Short 900-item MCQ list (native AV, subtitles off)."""
    items: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("duration") or "").strip().lower() != "short":
            continue
        vid = str(row["videoID"]).strip()
        qid = str(row["question_id"]).strip()
        mp4 = videos_dir / f"{vid}.mp4"
        if not mp4.is_file() or mp4.stat().st_size <= 0:
            raise FileNotFoundError(f"Missing Video-MME Short MP4: {mp4}")
        wav = wav_map[vid]
        gold = str(row["answer"]).strip().upper()
        if gold not in LETTERS_4:
            raise ValueError(f"Invalid Video-MME gold answer {gold!r} for {qid}")
        options = [str(o).strip() for o in (row.get("options") or [])]
        if len(options) != 4:
            raise ValueError(f"Expected 4 options for {qid}, got {len(options)}")
        q_full = f"{str(row['question']).strip()}\nOptions:\n" + "\n".join(options)
        items.append(
            {
                "item_id": f"videomme_short:{qid}",
                "video_id": vid,
                "video_path": str(mp4),
                "audio_path": str(wav),
                "question": q_full,
                "choices": options,
                "domain": str(row.get("domain") or "unknown").strip(),
                "sub_category": str(row.get("sub_category") or "unknown").strip(),
                "task_type": str(row.get("task_type") or "unknown").strip(),
                "gold_answer": gold,
                "valid_letters": list(LETTERS_4),
                "duration_seconds": float(dur_map.get(vid, 90.0)),
            }
        )
    items.sort(key=lambda r: r["item_id"])
    if limit and limit > 0:
        items = items[:limit]
    return items


def summarize_videomme_short_results(
    records: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute overall accuracy, Brier score, per-domain & per-task_type breakdowns."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    ok = sum(1 for r in records if bool(r.get("correct")))
    briers: list[float] = []
    by_domain: dict[str, list[bool]] = {}
    by_task: dict[str, list[bool]] = {}
    for r in records:
        iid = r["item_id"]
        meta = items_by_id.get(iid, {})
        dom = str(meta.get("domain", r.get("domain", "unknown")))
        tt = str(meta.get("task_type", r.get("task_type", "unknown")))
        is_ok = bool(r.get("correct"))
        by_domain.setdefault(dom, []).append(is_ok)
        by_task.setdefault(tt, []).append(is_ok)
        cs = r.get("choice_stats") or {}
        probs = cs.get("probs") or {}
        gold = str(r.get("gold_answer") or meta.get("gold_answer") or "").upper()
        if probs and gold in LETTERS_4:
            briers.append(
                sum(
                    (float(probs.get(lt, 0.0)) - (1.0 if lt == gold else 0.0)) ** 2
                    for lt in LETTERS_4
                )
            )

    def _agg(bucket: dict[str, list[bool]]) -> dict[str, Any]:
        return {
            k: {
                "n": len(v),
                "ok": sum(v),
                "acc_pct": round(100.0 * sum(v) / max(1, len(v)), 2),
            }
            for k, v in sorted(bucket.items())
        }

    return {
        "n": n,
        "ok": ok,
        "acc_pct": round(100.0 * ok / n, 2),
        "mean_brier": round(sum(briers) / len(briers), 4) if briers else None,
        "by_domain": _agg(by_domain),
        "by_task_type": _agg(by_task),
    }
