from __future__ import annotations
from typing import Any
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from ..prompt import SYSTEM_PROMPT
from . import choice as g2
from .. import media as m2
from .daily import _parse_duration_seconds
import time

LETTERS_5 = ("A", "B", "C", "D", "E")

DAVE_TYPE_LABELS = {
    "regular": "multimodal_synchronisation",
    "none_of_the_above_no_sound": "sound_absence_detection",
    "none_of_the_above_incorrect_audio": "sound_discrimination",
}

_DAVE_ORDINALS = ("first", "second", "third", "fourth")

_DAVE_ORDINAL_RE = re.compile(r"^(first|second|third|fourth) time:\s*(.*)$")


def validate_dave_choices_and_gold(row: dict[str, Any]) -> tuple[list[str], int]:
    """Mirror the published DAVE shuffled-choice & gold validator."""
    task = row["choice_metadata"]["audio_visual_alignment"]
    choices, gold = task["choices"], task["ground_truth"]
    if (
        not isinstance(choices, list)
        or len(choices) != 5
        or any(not isinstance(c, str) or not c.strip() for c in choices)
        or type(gold) is not int
        or not 0 <= gold < 5
        or choices[-1].strip().lower() != "none of the above"
    ):
        raise ValueError("DAVE expects 5 choices ending in 'None of the above' and valid gold")
    kind = str(row["type"])
    if kind not in DAVE_TYPE_LABELS:
        raise ValueError(f"Unknown DAVE type: {kind!r}")
    if kind != "regular":
        if gold != 4:
            raise ValueError(f"{kind}: published gold must be index 4 (None of the above)")
        return choices, gold
    events, index = row["events"], row["overlayed_event_index"]
    if type(index) is not int or not 0 <= index < len(events) or gold == 4:
        raise ValueError("Regular DAVE item has invalid overlayed_event_index or NOTA gold")
    narration = str(events[index]["narration"]).lower()
    selected = str(choices[gold]).lower()
    m_ord = _DAVE_ORDINAL_RE.fullmatch(selected)
    if m_ord:
        selected = m_ord.group(2)
        occ = sum(str(e["narration"]).lower() == narration for e in events[: index + 1]) - 1
        if occ >= len(_DAVE_ORDINALS) or m_ord.group(1) != _DAVE_ORDINALS[occ]:
            raise ValueError("DAVE shuffled gold ordinal mismatch")
    if selected != narration:
        raise ValueError("DAVE shuffled gold does not match overlaid event narration")
    return choices, gold


def ensure_dave_epic_extracted(dave_root: Path, extract_root: Path) -> Path:
    """Locate or unzip epic.zip once safely (no symlink traversal)."""
    for cand in (dave_root / "epic_files", extract_root / "epic_files"):
        if cand.is_dir() and any(cand.iterdir()):
            return cand
    zip_path = dave_root / "epic.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"Neither epic_files/ nor epic.zip found under {dave_root}")
    extract_root.mkdir(parents=True, exist_ok=True)
    print(f"[dave-epic] extracting {zip_path} -> {extract_root} ...", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        safe_members = []
        for info in zf.infolist():
            if info.filename.startswith("/") or ".." in Path(info.filename).parts:
                raise ValueError(f"Unsafe zip member: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink member: {info.filename}")
            safe_members.append(info)
        zf.extractall(extract_root, members=safe_members)
    files_dir = extract_root / "epic_files"
    if not files_dir.is_dir():
        raise FileNotFoundError(f"epic.zip did not create {files_dir}")
    return files_dir


def _demux_dave_wav(job: tuple[str, str, str]) -> str:
    video_path, wav_path, ffmpeg_bin = job
    dst = Path(wav_path)
    if m2._is_valid_wav_file(dst):
        return wav_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp.wav")
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        str(tmp),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0 or not m2._is_valid_wav_file(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"DAVE audio demux failed for {video_path}: {p.stderr[-400:]}")
    os.replace(tmp, dst)
    return wav_path


def load_dave_epic_items(
    dave_root: Path,
    wav_cache_dir: Path,
    *,
    extract_root: Path | None = None,
    cpu_workers: int = 32,
    ffmpeg_bin: str = "ffmpeg",
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Load DAVE EPIC-Kitchens (854 items) and demux audio strictly from selected video."""
    json_path = dave_root / "epic.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"DAVE epic.json not found: {json_path}")
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Empty or invalid DAVE json: {json_path}")
    if limit and limit > 0:
        raw = raw[:limit]

    files_dir = ensure_dave_epic_extracted(
        dave_root, extract_root or (wav_cache_dir.parent / "dave_epic_extracted")
    )
    wav_cache_dir.mkdir(parents=True, exist_ok=True)

    demux_jobs: dict[str, tuple[str, str, str]] = {}
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(raw):
        choices, gold_idx = validate_dave_choices_and_gold(row)
        raw_v = row.get("video_with_overlayed_audio_path")
        if not raw_v:
            raise KeyError(f"DAVE row {idx} missing video_with_overlayed_audio_path")
        v_path = files_dir / Path(str(raw_v)).name
        if not v_path.is_file() or v_path.stat().st_size <= 0:
            raise FileNotFoundError(f"DAVE video missing or empty: {v_path}")
        wav_path = wav_cache_dir / f"{v_path.stem}.wav"
        demux_jobs[str(wav_path)] = (str(v_path), str(wav_path), ffmpeg_bin)

        sound_cls = str(row["audio_class"]).strip()
        spoken = sound_cls.replace("_", " ")
        lines = "\n".join(f"({letter}) {ch}" for letter, ch in zip(LETTERS_5, choices, strict=True))
        prompt = (
            f"What is the person doing when the {spoken} sound is heard in the background? "
            "Note that the sound might not be present in the video, "
            "in which case the correct answer would be 'None of the above'.\n"
            f"{lines}\n"
            "Answer only with the letter corresponding to your choice: "
            "A, B, C, D, or E. Do not include any other text."
        )
        items.append(
            {
                "item_id": f"dave_epic:{idx:04d}",
                "video_id": v_path.stem,
                "video_path": str(v_path),
                "audio_path": str(wav_path),
                "dave_type": str(row["type"]),
                "dave_task_label": DAVE_TYPE_LABELS[str(row["type"])],
                "audio_class": sound_cls,
                "prompt": prompt,
                "gold_answer": LETTERS_5[gold_idx],
                "valid_letters": list(LETTERS_5),
                "duration_seconds": _parse_duration_seconds(row.get("video_duration"), 20.0),
            }
        )

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, int(cpu_workers))) as pool:
        futs = [pool.submit(_demux_dave_wav, job) for job in demux_jobs.values()]
        for f in as_completed(futs):
            f.result()
    print(
        f"[dave-epic] {len(items)} items ({len(demux_jobs)} unique WAVs demuxed from "
        f"selected videos in {time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return items


def build_dave_conversation(item: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": item["video_path"], "fps": 2.0},
                {"type": "audio", "audio": item["audio_path"]},
                {"type": "text", "text": item["prompt"]},
            ],
        },
    ]


def summarize_dave_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    ok = sum(1 for r in records if r["correct"])
    briers = [
        g2.brier_score(r["choice_stats"]["probs"], r["gold_answer"], LETTERS_5)
        for r in records
        if r.get("choice_stats")
    ]
    by_type: dict[str, Any] = {}
    for dtype in sorted({str(r.get("dave_task_label", "unknown")) for r in records}):
        drs = [r for r in records if str(r.get("dave_task_label", "unknown")) == dtype]
        dok = sum(1 for r in drs if r["correct"])
        db = [
            g2.brier_score(r["choice_stats"]["probs"], r["gold_answer"], LETTERS_5)
            for r in drs
            if r.get("choice_stats")
        ]
        by_type[dtype] = {
            "n": len(drs),
            "ok": dok,
            "acc_pct": round(100.0 * dok / len(drs), 2),
            "mean_brier": round(sum(db) / len(db), 4) if db else None,
        }
    return {
        "n": n,
        "ok": ok,
        "acc_pct": round(100.0 * ok / n, 2),
        "mean_brier": round(sum(briers) / len(briers), 4) if briers else None,
        "by_dave_task": by_type,
    }
