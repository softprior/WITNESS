# AV data and protocols

This optional package contains the AV construction and scoring functions used by WITNESS. It has no model-training dependency. Media construction additionally needs `ffmpeg` and `ffprobe` on `PATH`. The variable `FFMPEG_BIN` can select the executable for Video-MME. Install the media extra for PyAV, image decoding, and Parquet annotations.

```bash
pip install -e 'packages/av_data[media]'
```

The evaluation tools support Daily-Unknown, Daily-Omni, DAVE, DeafTest,
URMP-Switch and Video-MME Short. Video-MME uses audiovisual input without subtitles.

## Input manifests

Supply the source media and a manifest of questions and time windows for FineVideo.
For Daily-Unknown, supply evaluation items with aligned and displaced windows.
For the default training batch, supply at least eight families and one global example.

A FineVideo source manifest uses schema `witness_finevideo_sources_v1`, a nonempty `daily_omni_excluded_video_ids` list, and `items`. Include these fields in every item.

- `candidate_id`, `video_id`, `channel`, `format_type`, `question`, and `answer`.
- `source_rel` and the source file's `source_sha256`.
- `clip_start`, `clip_end`, `local_interval`, and `wrong_interval` in source seconds.
- Optional `coupled_group_id`, `video_fps`, and `video_max_pixels`.

Channels are `A_finevideo_audio_routed` and `A_finevideo_global`; formats are `mcq5_with_E` and `open_ended`. Global items have null local and displaced intervals. All source paths are relative to a caller-selected root and must remain within that root. The builder verifies the manifest and source checksums before reconstructing windows. Its four family views are local positive, displaced window, full positive, and the same full video with an exact 60-second silent audio track.

Set `FINEVIDEO_MANIFEST_SHA256` to the SHA-256 of the source manifest before building.

```bash
python -m data_tools.build_av finevideo \
  --source-root data/finevideo \
  --annotations data/finevideo-sources.json \
  --manifest-sha256 "$FINEVIDEO_MANIFEST_SHA256" \
  --destination data/av-suite
```

URMP construction selects active note windows using the fixed recipe, constructs normalized stem/silence/background interventions, and writes the benchmark manifest, contamination blocklist, and checksums. Scoring treats routing and existence questions as separate strata.

```bash
python -m data_tools.build_av urmp-switch \
  --source-root data/URMP --destination data/urmp-switch
```

## Evaluation inputs

Use `python -m data_tools.build_av NAME --source-root DIR --destination OUT`.
For the four general tasks, use the `manifest`, `sha256` and `media_root` printed
by the builder. The media root can be a common parent of DIR and OUT.

| NAME | Source files | Additional argument |
| --- | --- | --- |
| `urmp-switch` | URMP piece directories with video, mix, stems and note files | None |
| `daily-omni` | `<id>/<id>_video.mp4` and `<id>/<id>_audio.wav` | `--annotations DIR/qa.json` |
| `videomme-short` | `<videoID>.mp4` | `--annotations DIR/test.parquet` |
| `deaftest` | Parquet with embedded audio | `--annotations DIR/test.parquet` |
| `dave` | `epic.json` and `epic_files` or `epic.zip` | None |

For Daily-Unk, supply a JSON object with an `items` list. Each item uses the
Daily-Omni fields `item_id`, `video_id`, `qa_type`, `question`, `choices`, `gold_answer`,
`video_path` and `audio_path`. Include four choices and a gold letter A through D.
Add `c4_interval` and `c6_interval` as distinct start and end times in seconds.
Provide files for the aligned and displaced windows under `clips.c4` and `clips.c6`,
each with `video` and `audio` paths. Media paths are relative to `--media-root`.
Exact sample matching depends on the question and window selections.

## Evaluation

Use the same manifest and SHA-256 for all models. To check the manifest digest,
required fields and media paths before inference, add `--audit-inputs`.
For URMP-Switch, set `URMP_MANIFEST_SHA256` from the entry for
`WITNESS-BENCH-MANIFEST.json` in `data/urmp-switch/SHA256SUMS.txt`.

```sh
python -m recipes.av.evaluate --benchmark urmp-switch \
  --manifest data/urmp-switch/WITNESS-BENCH-MANIFEST.json \
  --manifest-sha256 "$URMP_MANIFEST_SHA256" --media-root data/urmp-switch \
  --base-model models/Qwen2.5-Omni-7B --output-dir runs/eval/urmp-base
```

Add `--adapter` with the adapter directory for WITNESS or SyncCE. Give each run
a fresh output directory. For Daily-Unk use `--benchmark daily-unknown` and
supply its manifest, digest and media root. The evaluator writes `predictions.jsonl`
and `RESULTS.json` in the selected directory.

### Read the metrics

For Table 2, use the [paired metrics](../../recipes/evaluation/av_metrics.py)
on first-token logits. Keep the Base predictions fixed for the low-JSD subset.
Use at least four independent source groups for split-half calibration.
Both views need choice logits for each scored pair.

```python
import json
from pathlib import Path
from recipes.evaluation.av_metrics import score_daily_unk, score_urmp_switch


def rows(run):
    path = Path(run) / "predictions.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


manifest = json.loads(Path("data/urmp-switch/WITNESS-BENCH-MANIFEST.json").read_text())
urmp = score_urmp_switch(rows("runs/eval/urmp-witness"), manifest["items"])
daily = score_daily_unk(rows("runs/eval/daily-witness"), rows("runs/eval/daily-base"))
```

Read `auroc` and `tpr10_pct` from each return value. For Daily-Unk also read
`low_jsd_auroc`, `tpr5_pct`, `sd_b`, `u4_false_unk_pct` and `u6_unk_pct`.
URMP Flip and Stuck are under `results.routing_group_metrics` in `RESULTS.json`.
Gen-4 is the unweighted mean of `results.acc_pct` for the four general tasks.

[SoftPrior License 1.0](LICENSE) applies to this code. Separately distributed weights, datasets and media retain their upstream licenses.
