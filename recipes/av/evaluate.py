"""Single-device, deterministic evaluation of six fixed AV benchmark protocols."""

from __future__ import annotations
import argparse
import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

from witness_av_data.benchmarks import daily, daily_unknown, dave, deaftest, urmp, videomme
from witness_av_data.benchmarks.videomme_prompt import build_videomme_conversation
from witness_av_data.manifest import read_manifest, resolve_item_media, local_asset
from witness_av_data.urmp.score import score_witness_bench_predictions

BENCHMARKS = ("daily-unknown", "daily-omni", "dave", "deaftest", "urmp-switch", "videomme-short")


def _validate_daily_unknown(item, index):
    """Check the five views and scoring metadata before loading the model."""
    label = f"Daily-Unk item {index}"
    if not isinstance(item, dict):
        raise ValueError(f"{label} must be an object")

    def nonempty(value):
        return isinstance(value, str) and bool(value.strip())

    for name in ("item_id", "video_id", "qa_type", "question", "video_path", "audio_path"):
        if not nonempty(item.get(name)):
            raise ValueError(f"{label} requires a nonempty {name}")
    if item.get("gold_answer") not in daily.LETTERS_4:
        raise ValueError(f"{label} requires gold_answer A, B, C or D")

    choices = item.get("choices")
    if isinstance(choices, str):
        # A preformatted prompt may use one line or one option per line.
        parts = re.split(r"(?:^|\s)\(?([A-E])[.):]\s*", choices.strip())
        valid = parts[1::2] == list("ABCD") and all(map(nonempty, parts[2::2]))
    else:
        valid = isinstance(choices, list) and len(choices) == 4 and all(map(nonempty, choices))
        if valid:
            for letter, choice in zip("ABCD", choices, strict=True):
                prefix = re.match(r"\s*\(?([A-E])[.):]\s*", choice)
                if prefix and (prefix[1] != letter or not nonempty(choice[prefix.end() :])):
                    valid = False
    if not valid:
        raise ValueError(f"{label} requires four nonempty choices A through D")

    clips = item.get("clips")
    for view in ("c4", "c6"):
        interval = item.get(f"{view}_interval")
        if not (
            isinstance(interval, (list, tuple))
            and len(interval) == 2
            and all(type(t) in (int, float) and math.isfinite(t) for t in interval)
            and 0 <= interval[0] < interval[1]
        ):
            raise ValueError(f"{label} requires {view}_interval in seconds with 0 <= start < end")
        clip = clips.get(view) if isinstance(clips, dict) else None
        for key in ("video", "audio"):
            if not isinstance(clip, dict) or not nonempty(clip.get(key)):
                raise ValueError(f"{label} requires clips.{view}.{key}")
    if tuple(item["c4_interval"]) == tuple(item["c6_interval"]):
        raise ValueError(f"{label} requires distinct c4_interval and c6_interval")


def evaluation_jobs(benchmark, items, media_root):
    builders = {
        "daily-omni": daily.build_daily_full_conversation,
        "dave": dave.build_dave_conversation,
        "deaftest": deaftest.build_deaftest_conversation,
        "videomme-short": build_videomme_conversation,
    }
    if benchmark == "daily-unknown":
        for index, item in enumerate(items):
            _validate_daily_unknown(item, index)
    ids = [item["item_id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Benchmark manifest contains duplicate item IDs")
    jobs = []
    for raw in items:
        item = resolve_item_media(raw, media_root)
        item.setdefault("video_id", item.get("group_id", item["item_id"]))
        if benchmark == "daily-unknown":
            item["valid_letters"] = list("ABCDE")
            for condition in daily_unknown.UNKNOWN_CONDITIONS:
                conditioned = dict(item, condition=condition)
                jobs.append(
                    (conditioned, daily_unknown.build_daily_unknown_conversation(item, condition))
                )
        elif benchmark == "urmp-switch":
            local_asset(media_root, item["video_rel"])
            local_asset(media_root, item["audio_rel"])
            jobs.append(
                (item, urmp.build_witness_bench_conversation(item, bench_root=Path(media_root)))
            )
        else:
            jobs.append((item, builders[benchmark](item)))
    return jobs


def score(benchmark, items, records, manifest_path):
    expected = {
        (item["item_id"], condition)
        for item in items
        for condition in (
            daily_unknown.UNKNOWN_CONDITIONS if benchmark == "daily-unknown" else (None,)
        )
    }
    actual = [(row["item_id"], row.get("condition")) for row in records]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Predictions must cover the exact benchmark population once")
    by_id = {item["item_id"]: item for item in items}
    # Use the manifest as the sole source of answer keys.
    records = [
        dict(row, correct=row["predicted_letter"] == by_id[row["item_id"]]["gold_answer"])
        for row in records
    ]
    if benchmark == "daily-unknown":
        return daily_unknown.summarize_daily_unknown_results(records, by_id)
    if benchmark == "videomme-short":
        return videomme.summarize_videomme_short_results(records, by_id)
    if benchmark == "urmp-switch":
        return score_witness_bench_predictions(Path(manifest_path), records)
    scorer = {
        "daily-omni": daily.summarize_daily_full_results,
        "dave": dave.summarize_dave_results,
        "deaftest": deaftest.summarize_deaftest_results,
    }[benchmark]
    return scorer(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--base-model", default="models/Qwen2.5-Omni-7B")
    parser.add_argument("--adapter")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--audit-inputs", action="store_true")
    args = parser.parse_args(argv)
    if any((args.output_dir / name).exists() for name in ("predictions.jsonl", "RESULTS.json")):
        raise FileExistsError(
            f"Existing AV evaluation in {args.output_dir}. Use a fresh directory."
        )
    manifest, digest = read_manifest(args.manifest, expected_sha256=args.manifest_sha256)
    items = manifest["items"]
    jobs = evaluation_jobs(args.benchmark, items, args.media_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        benchmark=args.benchmark,
        manifest_sha256=digest,
        items=len(items),
        model_calls=len(jobs),
        subtitles=False,
        decoding="greedy",
        batch_size=1,
    )
    if args.audit_inputs:
        (args.output_dir / "INPUT-AUDIT.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt))
        return 0
    import torch
    from qwen_omni_utils import process_mm_info
    from .model_loader import load_model
    from .inference import _run_batched_mcq

    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "torchvision")
    model, processor = load_model(args.base_model, adapter=args.adapter, device=args.device)
    predictor = SimpleNamespace(model=model, thinker=model.thinker, processor=processor)
    letters = sorted({letter for item, _ in jobs for letter in item["valid_letters"]})
    letter_ids = {}
    for letter in letters:
        ids = processor.tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected one token for option {letter}")
        letter_ids[letter] = int(ids[0])
    eos = processor.tokenizer.eos_token_id
    eos_ids = {int(eos)} if isinstance(eos, int) else set(eos or [])
    records = []
    with (args.output_dir / "predictions.jsonl").open("x") as stream:
        for item, conversation in jobs:
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
            result = _run_batched_mcq(
                predictor,
                torch.device(args.device),
                letter_ids,
                eos,
                eos_ids,
                [(item, conversation, audios, images, videos)],
            )[0]
            # Preserve fields even for an explicit context refusal.
            for field in ("condition", "question_type_id"):
                if field in item:
                    result[field] = item[field]
            records.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
    receipt["results"] = score(args.benchmark, items, records, args.manifest)
    (args.output_dir / "RESULTS.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
