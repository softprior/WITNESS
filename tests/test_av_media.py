"""Real CPU media construction, frozen-view membership, and benchmark scoring."""

import hashlib
import json
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from witness_av_data.manifest import build_finevideo_from_manifest, sha256_file
from witness_av_data.urmp.build import build_witness_bench_urmp
from witness_av_data.urmp.media import wav_rms_dbfs
from witness_av_data.urmp.score import score_witness_bench_predictions
from recipes.av.evaluate import evaluation_jobs, score


def wav(path, frequency, duration=12):
    samples = [
        round(6000 * math.sin(2 * math.pi * frequency * i / 16000)) for i in range(16000 * duration)
    ]
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def video(path, duration=12, audio=True):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=32x32:r=5:d={duration}",
    ]
    if audio:
        command += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=16000:duration={duration}",
            "-c:a",
            "aac",
        ]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    subprocess.run(command, check=True, capture_output=True)


@pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="ffmpeg is required for real media construction"
)
def test_finevideo_manifest_rebuilds_exact_windows_and_silence(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    original = sources / "source.mp4"
    video(original)
    item = dict(
        candidate_id="family-a",
        video_id="public-video",
        source_rel="source.mp4",
        source_sha256=sha256_file(original),
        channel="A_finevideo_audio_routed",
        format_type="open_ended",
        question="What sound?",
        answer="A tone.",
        clip_start=0.0,
        clip_end=8.0,
        local_interval=[1.0, 3.0],
        wrong_interval=[5.0, 7.0],
    )
    glob = dict(
        item,
        candidate_id="global-a",
        channel="A_finevideo_global",
        local_interval=None,
        wrong_interval=None,
    )
    manifest = dict(
        schema="witness_finevideo_sources_v1",
        daily_omni_excluded_video_ids=["held-out"],
        items=[item, glob],
    )
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(manifest))
    target = tmp_path / "built"
    report = build_finevideo_from_manifest(path, sources, target, expected_sha256=sha256_file(path))
    assert report["counts"]["families"] == 1
    assert report["counts"]["global_positives"] == 1
    family = json.loads((target / "finevideo_families.jsonl").read_text())
    views = family["views"]
    assert views["positive"]["video"] == views["muted_audio_full_video"]["video"]
    assert views["positive"]["audio"] != views["muted_audio_full_video"]["audio"]
    assert wav_rms_dbfs(Path(views["muted_audio_full_video"]["audio"]))[0] == 0
    assert views["displaced_window"]["target"].startswith("Unknown.")
    assert views["local_positive"]["target"] == "A tone."
    with wave.open(views["local_positive"]["audio"], "rb") as audio:
        assert audio.getnframes() / audio.getframerate() == pytest.approx(2.0, abs=0.02)
    manifest["daily_omni_excluded_video_ids"].append("public-video")
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contamination"):
        build_finevideo_from_manifest(
            path, sources, tmp_path / "rejected", expected_sha256=sha256_file(path)
        )


@pytest.mark.skipif(
    not shutil.which("ffmpeg"), reason="ffmpeg is required for real media construction"
)
def test_urmp_real_pcm_interventions_and_strict_scoring(tmp_path):
    source = tmp_path / "sources"
    piece = source / "01_fixture_vn_fl_cl"
    piece.mkdir(parents=True)
    video(piece / "Vid_fixture.mp4", audio=False)
    wav(piece / "AuMix_fixture.wav", 500)
    for index, (instrument, frequency) in enumerate((("vn", 440), ("fl", 660), ("cl", 880)), 1):
        wav(piece / f"AuSep_{index}_{instrument}_fixture.wav", frequency)
        (piece / f"Notes_{index}_{instrument}_fixture.txt").write_text("0 60 12\n")
    destination = tmp_path / "benchmark"
    manifest = build_witness_bench_urmp(source, destination, max_windows_per_piece=1, cpu_workers=1)
    assert manifest["anti_shortcut_certification"]["certified_zero_visual_shortcut"]
    assert manifest["anti_shortcut_certification"]["certified_existence_50_50_balanced"]
    from witness_av_data.urmp.score import certify_anti_shortcut_bounds

    changed = [dict(item) for item in manifest["items"]]
    silent = next(x for x in changed if x["clause"] == "B4_abstain_silent_trap")
    silent["question"] += " Changed prompt."
    bounds = certify_anti_shortcut_bounds(changed, manifest["groups"])
    assert not bounds["certified_zero_visual_shortcut"]
    assert bounds["v_only_paired_B1_B4_silent_trap_theoretical_ceiling_pct"] == 100
    assert len(manifest["items"]) == 8
    assert len({item["video_sha256"] for item in manifest["items"]}) == 1
    for item in manifest["items"]:
        if item["clause"] in {"B4_abstain_silent_trap", "E_muted_abstain"}:
            assert wav_rms_dbfs(destination / item["audio_rel"])[0] == 0
    manifest_path = destination / "WITNESS-BENCH-MANIFEST.json"
    # A fixed policy cannot follow an audio swap or distinguish presence from absence.
    predictions = [
        dict(item_id=item["item_id"], predicted_letter="A") for item in manifest["items"]
    ]
    result = score_witness_bench_predictions(manifest_path, predictions)
    assert result["routing_group_metrics"]["all_B1_B2_B3_B4_joint_group_ok_pct"] == 0
    assert result["existence_bgmix_separate_stratum"]["balanced_50_50_acc_pct"] == 50
    with pytest.raises(ValueError, match="population"):
        score("urmp-switch", manifest["items"], predictions + predictions[:1], manifest_path)
    jobs = evaluation_jobs("urmp-switch", manifest["items"], destination)
    assert len(jobs) == 8
    for line in (destination / "SHA256SUMS.txt").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        assert hashlib.sha256((destination / relative).read_bytes()).hexdigest() == digest
