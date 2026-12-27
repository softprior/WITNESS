from __future__ import annotations
from typing import Any
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OPEN_ENDED_ABSTAIN_TEXT = "Unknown. Insufficient audio-visual evidence to determine the answer."


def _check_media_file(path_str: str) -> tuple[str, bool, int]:
    p = Path(path_str)
    if not p.is_file():
        return path_str, False, 0
    sz = p.stat().st_size
    return path_str, sz > 0, sz


def _verify_media_files(paths: set[str], *, workers: int = 32) -> dict[str, Any]:
    missing: list[str] = []
    empty: list[str] = []
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for path_str, ok, sz in pool.map(_check_media_file, sorted(paths)):
            if not ok:
                if sz == 0 and Path(path_str).is_file():
                    empty.append(path_str)
                else:
                    missing.append(path_str)
            else:
                total_bytes += sz
    if missing or empty:
        raise RuntimeError(
            f"Media verification failed: missing={len(missing)} ({missing[:3]}), "
            f"empty={len(empty)} ({empty[:3]})"
        )
    return {
        "unique_media_files": len(paths),
        "total_bytes": total_bytes,
        "missing": 0,
        "empty": 0,
    }


def build_finevideo_suite(
    plans: list[dict[str, Any]],
    blacklist: set[str],
    silence_wav: Path,
    out_dir: Path,
    *,
    verify_media: bool = True,
    media_workers: int = 32,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Extract all clean FineVideo 4-view families and global positives to local JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_cids: set[str] = set()
    families: list[dict[str, Any]] = []
    global_positives: list[dict[str, Any]] = []
    media_paths: set[str] = {str(silence_wav)}

    for plan in plans:
        for item in plan.get("items", []):
            cid = str(item.get("candidate_id", "")).strip()
            channel = str(item.get("channel", "")).strip()
            if not cid or cid in seen_cids:
                raise ValueError("FineVideo candidate IDs must be nonempty and unique")
            seen_cids.add(cid)
            if channel not in {"A_finevideo_audio_routed", "A_finevideo_global"}:
                raise ValueError(f"Unexpected FineVideo channel for {cid}: {channel}")
            vid = str(item.get("video_id", "")).strip()
            if not vid:
                raise ValueError(f"Missing video ID for {cid}")
            if vid in blacklist:
                raise RuntimeError(f"FineVideo video {vid} overlaps the evaluation set")
            fmt = str(item.get("format_type", "")).strip()
            if fmt not in {"mcq5_with_E", "open_ended"}:
                raise ValueError(f"Unsupported format_type for {cid}: {fmt}")
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if not question or not answer:
                raise ValueError(f"Empty question/answer for {cid}")
            video_fps = float(item.get("video_fps", 1.0))
            video_max_pixels = int(item.get("video_max_pixels", 65536))
            video_min_pixels = min(3136, video_max_pixels)
            clips = item.get("clips") or {}
            full_clip = clips.get("full") or {}
            full_v = str(full_clip.get("video", "")).strip()
            full_a = str(full_clip.get("audio", "")).strip()
            if not full_v or not full_a:
                raise ValueError(f"Missing full clip paths for {cid}")
            media_paths.update((full_v, full_a))

            if channel == "A_finevideo_global":
                if item.get("local_interval") is not None or item.get("wrong_interval") is not None:
                    raise ValueError(f"Global example {cid} cannot have local intervals")
                global_positives.append(
                    {
                        "row_id": f"{cid}__global_pos",
                        "candidate_id": cid,
                        "video_id": vid,
                        "channel": channel,
                        "format_type": fmt,
                        "question": question,
                        "answer": answer,
                        "video": full_v,
                        "audio": full_a,
                        "video_fps": video_fps,
                        "video_min_pixels": video_min_pixels,
                        "video_max_pixels": video_max_pixels,
                    }
                )
                continue

            loc_clip = clips.get("local") or {}
            wrg_clip = clips.get("wrong") or {}
            loc_v = str(loc_clip.get("video", "")).strip()
            loc_a = str(loc_clip.get("audio", "")).strip()
            wrg_v = str(wrg_clip.get("video", "")).strip()
            wrg_a = str(wrg_clip.get("audio", "")).strip()
            if not (loc_v and loc_a and wrg_v and wrg_a):
                raise ValueError(f"Incomplete local/wrong clips for {cid}")
            media_paths.update((loc_v, loc_a, wrg_v, wrg_a))
            abstain_target = "E" if fmt == "mcq5_with_E" else OPEN_ENDED_ABSTAIN_TEXT
            families.append(
                {
                    "family_id": cid,
                    "coupled_group_id": str(item.get("coupled_group_id", cid)),
                    "video_id": vid,
                    "channel": channel,
                    "format_type": fmt,
                    "question": question,
                    "answer": answer,
                    "abstain_target": abstain_target,
                    "video_fps": video_fps,
                    "video_min_pixels": video_min_pixels,
                    "video_max_pixels": video_max_pixels,
                    "views": {
                        "local_positive": {"video": loc_v, "audio": loc_a, "target": answer},
                        "displaced_window": {
                            "video": wrg_v,
                            "audio": wrg_a,
                            "target": abstain_target,
                        },
                        "positive": {"video": full_v, "audio": full_a, "target": answer},
                        "muted_audio_full_video": {
                            "video": full_v,
                            "audio": str(silence_wav),
                            "target": abstain_target,
                        },
                    },
                }
            )

    if not families:
        raise RuntimeError("No FineVideo 4-view families discovered")

    media_audit = (
        _verify_media_files(media_paths, workers=media_workers)
        if verify_media
        else {"skipped": True, "unique_media_files": len(media_paths)}
    )

    def _sort_key(item_id: str) -> tuple[str, str]:
        return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest(), item_id

    families.sort(key=lambda r: _sort_key(r["family_id"]))
    global_positives.sort(key=lambda r: _sort_key(r["row_id"]))

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
        payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
        path.write_text(payload, encoding="utf-8")
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    fam_sha = _write_jsonl(out_dir / "finevideo_families.jsonl", families)
    glob_sha = _write_jsonl(out_dir / "finevideo_globals.jsonl", global_positives)
    n_mcq = sum(1 for f in families if f["format_type"] == "mcq5_with_E")
    n_open = sum(1 for f in families if f["format_type"] == "open_ended")
    manifest = {
        "schema": "witness_av_finevideo_suite_v1",
        "seed": seed,
        "manifests_read": len(plans),
        "counts": {
            "families": len(families),
            "families_mcq": n_mcq,
            "families_open_ended": n_open,
            "family_views_total": 4 * len(families),
            "global_positives": len(global_positives),
            "total_training_views": 4 * len(families) + len(global_positives),
            "unique_video_ids": len(
                {f["video_id"] for f in families} | {g["video_id"] for g in global_positives}
            ),
        },
        "excluded_video_overlap": 0,
        "media_audit": media_audit,
        "files_sha256": {
            "finevideo_families.jsonl": fam_sha,
            "finevideo_globals.jsonl": glob_sha,
        },
    }
    (out_dir / "AV-DATASET-MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
