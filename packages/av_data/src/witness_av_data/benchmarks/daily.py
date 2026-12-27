from __future__ import annotations
from typing import Any
import json
from pathlib import Path
from ..prompt import SYSTEM_PROMPT
from . import choice as g2

LETTERS_4 = ("A", "B", "C", "D")


def _resolve_daily_media(video_id: str, videos_roots: list[Path]) -> tuple[Path, Path]:
    for root in videos_roots:
        vdir = root / video_id
        vp = vdir / f"{video_id}_video.mp4"
        ap = vdir / f"{video_id}_audio.wav"
        if vp.is_file() and ap.is_file() and vp.stat().st_size > 0 and ap.stat().st_size > 0:
            return vp, ap
    raise FileNotFoundError(f"Daily-Omni media not found for video_id={video_id} in {videos_roots}")


def _parse_duration_seconds(raw: Any, default: float) -> float:
    if raw is None:
        return float(default)
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().rstrip("sS").strip()
    try:
        return float(s) if s else float(default)
    except ValueError:
        return float(default)


def load_daily_full_items(
    qa_path: Path,
    videos_dir: Path,
    cards_dir: Path | None = None,
    *,
    limit: int = 0,
) -> list[dict[str, Any]]:
    """Load full Daily-Omni 1,197-item corpus with optional shot-cut metadata."""
    raw = json.loads(qa_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Invalid Daily-Omni qa.json: {qa_path}")

    v_roots = [videos_dir]

    # Optional shot-cut counts for 0 / 1-10 / 11+ stratification
    cuts_by_vid: dict[str, int] = {}
    if cards_dir is not None and cards_dir.is_dir():
        for cp in cards_dir.glob("*.json"):
            try:
                cd = json.loads(cp.read_text(encoding="utf-8"))
                vid_k = str(
                    cd.get("source_id")
                    or cd.get("video_id")
                    or cp.name.removesuffix(".media-index.json").removesuffix(".json")
                )
                cuts = cd.get("shot_cuts_020")
                if isinstance(cuts, list):
                    cuts_by_vid[vid_k] = len(cuts)
                else:
                    sa_cnt = (cd.get("shot_audit") or {}).get("shot_cut_count_020")
                    if isinstance(sa_cnt, int):
                        cuts_by_vid[vid_k] = sa_cnt
            except Exception:
                continue

    items: list[dict[str, Any]] = []
    for idx, row in enumerate(raw):
        vid = str(row["video_id"]).strip()
        vp, ap = _resolve_daily_media(vid, v_roots)
        choices = list(row["Choice"])
        gold = str(row["Answer"]).strip().upper()
        if gold not in LETTERS_4:
            raise ValueError(f"Daily-Omni row {idx} invalid gold: {gold!r}")
        n_cuts = cuts_by_vid.get(vid)
        if n_cuts is None:
            cut_stratum = "unknown"
        elif n_cuts == 0:
            cut_stratum = "0_cuts_continuous"
        elif n_cuts <= 10:
            cut_stratum = "1_to_10_cuts"
        else:
            cut_stratum = "11plus_cuts_cliff"
        items.append(
            {
                "item_id": f"daily_full:{idx:04d}",
                "video_id": vid,
                "video_path": str(vp),
                "audio_path": str(ap),
                "question": str(row["Question"]).strip(),
                "choices": choices,
                "qa_type": str(row.get("Type") or row.get("type") or "unknown").strip(),
                "shot_cuts_020": n_cuts,
                "cut_stratum": cut_stratum,
                "gold_answer": gold,
                "valid_letters": list(LETTERS_4),
                "duration_seconds": _parse_duration_seconds(row.get("video_duration"), 30.0),
            }
        )
    if limit and limit > 0:
        items = items[:limit]
    return items


def build_daily_full_conversation(item: dict[str, Any]) -> list[dict[str, Any]]:
    prompt = (
        "\nYour task is to accurately answer multiple-choice questions based on the given "
        "video and audio together.\n"
        "Select the single most accurate answer from the given choices.\n"
        f"Question: {item['question']}\n"
        f"Choices: {item['choices']}\n"
        "Your answer should be a capital letter representing your choice: A, B, C, or D. "
        "Don't generate any other text.\n"
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": item["video_path"]},
                {"type": "audio", "audio": item["audio_path"]},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def summarize_daily_full_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    ok = sum(1 for r in records if r["correct"])
    briers = [
        g2.brier_score(r["choice_stats"]["probs"], r["gold_answer"], LETTERS_4)
        for r in records
        if r.get("choice_stats")
    ]
    by_type: dict[str, Any] = {}
    for qt in sorted({str(r.get("qa_type", "unknown")) for r in records}):
        qrs = [r for r in records if str(r.get("qa_type", "unknown")) == qt]
        qok = sum(1 for r in qrs if r["correct"])
        by_type[qt] = {"n": len(qrs), "ok": qok, "acc_pct": round(100.0 * qok / len(qrs), 2)}
    by_cuts: dict[str, Any] = {}
    for cs in sorted({str(r.get("cut_stratum", "unknown")) for r in records}):
        crs = [r for r in records if str(r.get("cut_stratum", "unknown")) == cs]
        cok = sum(1 for r in crs if r["correct"])
        by_cuts[cs] = {"n": len(crs), "ok": cok, "acc_pct": round(100.0 * cok / len(crs), 2)}
    return {
        "n": n,
        "ok": ok,
        "acc_pct": round(100.0 * ok / n, 2),
        "mean_brier": round(sum(briers) / len(briers), 4) if briers else None,
        "by_qa_type": by_type,
        "by_cut_stratum": by_cuts,
    }
