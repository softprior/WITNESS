"""Prepare public AV media from fixed manifests or original benchmark annotations."""

from __future__ import annotations
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "benchmark",
        choices=("finevideo", "urmp-switch", "daily-omni", "dave", "deaftest", "videomme-short"),
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    args.destination.mkdir(parents=True, exist_ok=True)
    if args.benchmark == "finevideo":
        from witness_av_data.manifest import build_finevideo_from_manifest

        if not args.annotations or not args.manifest_sha256:
            parser.error("FineVideo requires the exact source manifest and its SHA-256")
        result = build_finevideo_from_manifest(
            args.annotations,
            args.source_root,
            args.destination,
            expected_sha256=args.manifest_sha256,
        )
        print(json.dumps(result))
        return 0
    if args.benchmark == "urmp-switch":
        from witness_av_data.urmp.build import build_witness_bench_urmp

        result = build_witness_bench_urmp(
            args.source_root,
            args.destination,
            cpu_workers=args.workers,
            urmp_manifest_path=args.annotations,
        )
        print(json.dumps({"items": len(result["items"])}))
        return 0
    if not args.annotations and args.benchmark != "dave":
        parser.error("This benchmark requires --annotations")
    if (
        args.benchmark == "dave"
        and args.annotations
        and args.annotations.resolve() != (args.source_root / "epic.json").resolve()
    ):
        parser.error("DAVE uses the published source-root/epic.json annotation")
    if args.benchmark == "daily-omni":
        from witness_av_data.benchmarks.daily import load_daily_full_items

        items = load_daily_full_items(args.annotations, args.source_root)
    elif args.benchmark == "dave":
        from witness_av_data.benchmarks.dave import load_dave_epic_items

        items = load_dave_epic_items(
            args.source_root, args.destination / "assets", cpu_workers=args.workers
        )
    elif args.benchmark == "deaftest":
        from witness_av_data.benchmarks.deaftest import extract_deaftest_items

        items = extract_deaftest_items(args.annotations, args.destination / "media")
    else:
        import pyarrow.parquet as pq
        from witness_av_data.benchmarks.videomme import (
            extract_videomme_wavs,
            load_videomme_short_items,
        )

        rows = pq.read_table(args.annotations).to_pylist()
        paths = {
            row["videoID"]: args.source_root / f"{row['videoID']}.mp4"
            for row in rows
            if str(row.get("duration", "")).strip().lower() == "short"
        }
        wavs, durations, _ = extract_videomme_wavs(
            paths, args.destination / "media", cpu_workers=args.workers
        )
        items = load_videomme_short_items(rows, args.source_root, wavs, durations)
    # Builder-produced absolute paths are local execution artifacts. The evaluator
    # consumes a relative manifest rooted at a caller-selected media directory.
    roots = [args.source_root.resolve(), args.destination.resolve()]
    import os

    media_root = Path(os.path.commonpath([str(path) for path in roots]))

    def relative(value, key=None):
        if isinstance(value, dict):
            return {name: relative(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [relative(item, "audio_path" if key == "audio_paths" else key) for item in value]
        if key in {"video", "audio", "video_path", "audio_path"} and isinstance(value, str):
            return str(Path(value).resolve().relative_to(media_root))
        return value

    path = args.destination / "manifest.json"
    path.write_text(
        json.dumps({"benchmark": args.benchmark, "items": relative(items)}, indent=2) + "\n"
    )
    from witness_av_data.manifest import sha256_file

    print(
        json.dumps(
            {"manifest": str(path), "sha256": sha256_file(path), "media_root": str(media_root)}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
