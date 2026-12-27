"""Portable manifests reconstruct prescribed windows; they never select new examples."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path

from .finevideo import build_finevideo_suite
from .media import ensure_silent_wav
from .segments import slice_av_segment


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_asset(root, relative):
    """Reject traversal and verify that the resolved asset is a nonempty file."""
    root = Path(root).resolve()
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Manifest assets must use relative paths without traversal")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing, empty, or escaped media asset: {relative}")
    return path


def read_manifest(path, *, expected_sha256=None):
    path = Path(path)
    actual = sha256_file(path)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError("Manifest checksum differs from the requested frozen version")
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or not value.get("items"):
        raise ValueError("Manifest must be a nonempty object containing items")
    return value, actual


def build_finevideo_from_manifest(
    manifest_path, source_root, destination, *, expected_sha256, ffmpeg="ffmpeg"
):
    """Rebuild all four views from pinned QA, membership, and exact source windows.

    Required item fields: candidate_id, video_id, source_rel, source_sha256,
    channel, format_type, question, answer, clip_start, clip_end, local_interval,
    wrong_interval. The manifest must include daily_omni_excluded_video_ids.
    The manifest defines sample membership and timing.
    """
    manifest, manifest_digest = read_manifest(manifest_path, expected_sha256=expected_sha256)
    if manifest.get("schema") != "witness_finevideo_sources_v1":
        raise ValueError("Expected a frozen witness_finevideo_sources_v1 manifest")
    excluded = manifest.get("daily_omni_excluded_video_ids")
    if not isinstance(excluded, list) or not excluded:
        raise ValueError("A nonempty evaluation exclusion list is required")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    media = destination / "media"
    media.mkdir(exist_ok=True)
    silence = ensure_silent_wav(media / "silence_60s.wav", duration_s=60.0)
    items, seen, source_hashes, clips = [], set(), {}, {}
    for original in manifest["items"]:
        item = dict(original)
        candidate = item["candidate_id"]
        if candidate in seen:
            raise ValueError(f"Duplicate candidate: {candidate}")
        seen.add(candidate)
        if item["video_id"] in excluded:
            raise ValueError(f"Evaluation contamination: {item['video_id']}")
        source = local_asset(source_root, item.pop("source_rel"))
        expected = item.pop("source_sha256")
        if source not in source_hashes:
            source_hashes[source] = sha256_file(source)
        if source_hashes[source] != expected:
            raise ValueError(f"Source checksum mismatch: {source.name}")
        windows = {"full": [item["clip_start"], item["clip_end"]]}
        if item.get("local_interval") is not None:
            if item.get("wrong_interval") is None:
                raise ValueError("A local window requires its paired displaced window")
            windows.update(local=item["local_interval"], wrong=item["wrong_interval"])
        item["clips"] = {}
        for kind, interval in windows.items():
            start, end = map(float, interval)
            if start < 0 or end <= start:
                raise ValueError(f"Invalid {kind} interval for {candidate}")
            key = (source_hashes[source], start, end)
            if key not in clips:
                tag = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
                clips[key] = slice_av_segment(
                    (
                        str(source),
                        start,
                        end,
                        str(media / f"{tag}.mp4"),
                        str(media / f"{tag}.wav"),
                        ffmpeg,
                    )
                )
            item["clips"][kind] = clips[key]
        items.append(item)
    report = build_finevideo_suite([{"items": items}], set(excluded), silence, destination)
    report["source_manifest_sha256"] = manifest_digest
    (destination / "SOURCE-RECEIPT.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


MEDIA_KEYS = {"video", "audio", "video_path", "audio_path"}


def resolve_item_media(item, media_root):
    """Resolve only known media fields; preserve prompt, answer, and view metadata."""
    if isinstance(item, list):
        return [resolve_item_media(value, media_root) for value in item]
    if not isinstance(item, dict):
        return item
    result = {}
    for key, value in item.items():
        if key in MEDIA_KEYS and isinstance(value, str):
            result[key] = str(local_asset(media_root, value))
        elif key == "audio_paths":
            result[key] = [str(local_asset(media_root, path)) for path in value]
        else:
            result[key] = resolve_item_media(value, media_root)
    return result
