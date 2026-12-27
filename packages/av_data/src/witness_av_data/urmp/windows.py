from __future__ import annotations
from typing import Any
import hashlib
from pathlib import Path
from collections import Counter
from collections.abc import Mapping

INSTRUMENT_FULL_NAMES: dict[str, str] = {
    "vn": "violin",
    "va": "viola",
    "vc": "cello",
    "db": "double bass",
    "fl": "flute",
    "ob": "oboe",
    "cl": "clarinet",
    "bn": "bassoon",
    "sax": "saxophone",
    "tpt": "trumpet",
    "hn": "French horn",
    "tbn": "trombone",
    "tba": "tuba",
}

ALL_URMP_INSTRUMENTS = tuple(sorted(INSTRUMENT_FULL_NAMES))

POSITION_LABELS: dict[int, tuple[str, ...]] = {
    2: ("the left performer", "the right performer"),
    3: ("the left performer", "the middle performer", "the right performer"),
    4: (
        "the far-left performer",
        "the center-left performer",
        "the center-right performer",
        "the far-right performer",
    ),
    5: (
        "the leftmost performer (1st from left)",
        "the 2nd performer from left",
        "the middle performer (3rd from left)",
        "the 4th performer from left",
        "the rightmost performer (5th from left)",
    ),
}


def parse_urmp_notes_file(path: Path) -> list[tuple[float, float]]:
    """Parse URMP Notes_*.txt -> list of active note intervals [(onset_s, offset_s), ...]."""
    intervals: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        onset = float(parts[0])
        dur = float(parts[2])
        if dur > 0:
            intervals.append((onset, onset + dur))
    return intervals


def active_fraction_in_window(
    intervals: list[tuple[float, float]], start: float, end: float
) -> float:
    """Exact merged fraction of [start, end] covered by active notes (0.0..1.0)."""
    dur = end - start
    if dur <= 0 or not intervals:
        return 0.0
    clipped = sorted((max(start, s), min(end, e)) for s, e in intervals if e > start and s < end)
    if not clipped:
        return 0.0
    merged: list[tuple[float, float]] = [clipped[0]]
    for s, e in clipped[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    covered = sum(e - s for s, e in merged)
    return round(min(1.0, covered / dur), 4)


def discover_urmp_pieces(urmp_root: Path) -> list[dict[str, Any]]:
    """Discover all complete URMP pieces present under urmp_root with verified track files."""
    pieces: list[dict[str, Any]] = []
    for pdir in sorted(urmp_root.iterdir()):
        if not pdir.is_dir() or pdir.name == "Supplementary_Files":
            continue
        vids = sorted(p for p in pdir.glob("Vid_*.mp4") if not p.name.endswith(".partial"))
        mixes = sorted(pdir.glob("AuMix_*.wav"))
        seps = sorted(pdir.glob("AuSep_*.wav"))
        if not vids or not mixes or len(seps) < 2:
            continue

        tracks: list[dict[str, Any]] = []
        for sep in seps:
            tokens = sep.stem.split("_")
            # AuSep_<idx>_<inst>_<piece...>
            if len(tokens) < 4:
                continue
            t_idx = int(tokens[1])
            inst = tokens[2].lower()
            if inst not in INSTRUMENT_FULL_NAMES:
                continue
            notes_matches = sorted(pdir.glob(f"Notes_{t_idx}_{inst}_*.txt"))
            if not notes_matches:
                continue
            intervals = parse_urmp_notes_file(notes_matches[0])
            tracks.append(
                {
                    "track_index": t_idx,
                    "instrument_code": inst,
                    "instrument_name": INSTRUMENT_FULL_NAMES[inst],
                    "stem_wav": str(sep.resolve()),
                    "notes_txt": str(notes_matches[0].resolve()),
                    "note_intervals": intervals,
                    "max_note_end": max((e for _, e in intervals), default=0.0),
                }
            )
        tracks.sort(key=lambda t: t["track_index"])
        if len(tracks) < 2 or len(tracks) not in POSITION_LABELS:
            continue
        inst_counts = Counter(t["instrument_code"] for t in tracks)
        pos_labels = POSITION_LABELS[len(tracks)]
        for i, tr in enumerate(tracks):
            tr["position_label"] = pos_labels[i]
            tr["is_unique_instrument"] = inst_counts[tr["instrument_code"]] == 1

        distinct_inst_codes = sorted(inst_counts)
        if len(distinct_inst_codes) < 2:
            continue
        unique_tracks = [t for t in tracks if t["is_unique_instrument"]]
        pieces.append(
            {
                "piece_id": pdir.name,
                "video_mp4": str(vids[0].resolve()),
                "mix_wav": str(mixes[0].resolve()),
                "n_performers": len(tracks),
                "tracks": tracks,
                "distinct_instrument_codes": distinct_inst_codes,
                "has_distinct_unique_pair": len(unique_tracks) >= 2,
                "duration_notes_end": max(t["max_note_end"] for t in tracks),
            }
        )
    return pieces


def select_active_windows(
    piece: Mapping[str, Any],
    *,
    window_seconds: float = 6.0,
    min_active_frac: float = 0.60,
    max_windows_per_piece: int = 3,
    min_gap_seconds: float = 2.0,
) -> list[dict[str, Any]]:
    """Select non-overlapping windows where >=2 distinct-instrument tracks are active.

    Prefers pairs of UNIQUELY-TYPED performers (zero same-instrument ambiguity for spatial
    Left/Middle/Right attribution); falls back on mixed-duplicate pieces (e.g. vn/vn/vc) to
    distinct-instrument-class pairs explicitly tagged ``routing_mode='instrument_class'`` so
    ground truth stays 100% physically unambiguous.
    """
    tracks = list(piece["tracks"])
    unique_tracks = [t for t in tracks if t["is_unique_instrument"]]
    if len(unique_tracks) >= 2:
        t1, t2 = unique_tracks[0], unique_tracks[1]
        routing_mode = "performer_position"
    else:
        # Mixed-duplicate ensemble (e.g. vn, vn, vc): pair the unique instrument with one
        # distinct-class instrument and ask instrument-class routing.
        t1 = unique_tracks[0] if unique_tracks else tracks[0]
        t2 = next(t for t in tracks if t["instrument_code"] != t1["instrument_code"])
        routing_mode = "instrument_class"

    bg_candidates = [
        t for t in tracks if t["track_index"] not in {t1["track_index"], t2["track_index"]}
    ]
    bg_track = bg_candidates[0] if bg_candidates else t2

    max_t = float(piece["duration_notes_end"]) - window_seconds
    if max_t <= 2.0:
        return []

    scored: list[tuple[float, float, float, float]] = []
    cur = 2.0
    while cur <= max_t:
        f1 = active_fraction_in_window(t1["note_intervals"], cur, cur + window_seconds)
        f2 = active_fraction_in_window(t2["note_intervals"], cur, cur + window_seconds)
        if f1 >= min_active_frac and f2 >= min_active_frac:
            scored.append((min(f1, f2), cur, f1, f2))
        cur += 1.0

    # Greedy non-overlapping selection sorted by highest joint playing activity
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen: list[dict[str, Any]] = []
    for _score, s_t, f1, f2 in scored:
        e_t = round(s_t + window_seconds, 3)
        if any(
            not (e_t + min_gap_seconds <= w["start_s"] or s_t >= w["end_s"] + min_gap_seconds)
            for w in chosen
        ):
            continue
        chosen.append(
            {
                "window_index": len(chosen),
                "start_s": round(s_t, 3),
                "end_s": e_t,
                "routing_mode": routing_mode,
                "track_a1": t1["track_index"],
                "track_a2": t2["track_index"],
                "track_bg": bg_track["track_index"],
                "a1_active_frac": f1,
                "a2_active_frac": f2,
            }
        )
        if len(chosen) >= max_windows_per_piece:
            break
    chosen.sort(key=lambda w: w["start_s"])
    for idx, w in enumerate(chosen):
        w["window_index"] = idx
    return chosen


def _choose_absent_instrument(present_codes: list[str], seed_key: str) -> str:
    """Deterministically select a real URMP instrument family strictly absent from the ensemble."""
    # Pick strictly absent URMP instrument so gold='No' is 100% unambiguous.
    present_set = set(present_codes)
    absent = [c for c in ALL_URMP_INSTRUMENTS if c not in present_set]
    if not absent:
        raise ValueError("Piece contains every URMP instrument; cannot choose absent instrument")
    idx = int(hashlib.sha256(seed_key.encode()).hexdigest()[:8], 16) % len(absent)
    return absent[idx]
