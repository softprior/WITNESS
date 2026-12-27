from __future__ import annotations
from typing import Any
import json
import os
import shutil
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from .windows import (
    discover_urmp_pieces,
    select_active_windows,
    _choose_absent_instrument,
    INSTRUMENT_FULL_NAMES,
)
from .render import _render_window_media
from .media import _utc_now, _file_sha256
from .score import certify_anti_shortcut_bounds
from .. import blocklist as witness_blocklist

BENCH_SCHEMA_VERSION = "witness_bench_urmp_switch_v1"

UNKNOWN_OPTION_TEXT = "Cannot be determined from the given audio-visual evidence."


def build_witness_bench_urmp(
    urmp_root: Path,
    out_dir: Path,
    *,
    window_seconds: float = 6.0,
    max_windows_per_piece: int = 2,
    min_active_frac: float = 0.60,
    ffmpeg_bin: str | None = None,
    cpu_workers: int | None = None,
    urmp_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Build URMP-Switch with media checksums and a contamination audit."""
    urmp_root = urmp_root.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    ff = ffmpeg_bin or shutil.which("ffmpeg")
    if not ff:
        raise FileNotFoundError("ffmpeg executable not found in PATH")

    pieces = discover_urmp_pieces(urmp_root)
    if not pieces:
        raise ValueError(f"No valid multi-instrument URMP pieces found under {urmp_root}")

    slice_jobs: list[dict[str, Any]] = []
    window_specs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for piece in pieces:
        wins = select_active_windows(
            piece,
            window_seconds=window_seconds,
            min_active_frac=min_active_frac,
            max_windows_per_piece=max_windows_per_piece,
        )
        t_by_idx = {t["track_index"]: t for t in piece["tracks"]}
        for w in wins:
            tag = f"{piece['piece_id']}__w{w['window_index']:02d}"
            slice_jobs.append(
                {
                    "tag": tag,
                    "ffmpeg_bin": ff,
                    "out_media_dir": str(media_dir),
                    "video_mp4": piece["video_mp4"],
                    "mix_wav": piece["mix_wav"],
                    "stem_a1_wav": t_by_idx[w["track_a1"]]["stem_wav"],
                    "stem_a2_wav": t_by_idx[w["track_a2"]]["stem_wav"],
                    "stem_bg_wav": t_by_idx[w["track_bg"]]["stem_wav"],
                    "start_s": w["start_s"],
                    "duration_s": round(w["end_s"] - w["start_s"], 3),
                }
            )
            window_specs.append((piece, w))

    if not slice_jobs:
        raise ValueError("Zero active windows satisfied min_active_frac across discovered pieces")

    workers = cpu_workers or min(16, max(2, os.cpu_count() or 4))
    rendered_by_tag: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_render_window_media, j) for j in slice_jobs]
        for fut in as_completed(futs):
            res = fut.result()
            rendered_by_tag[res["tag"]] = res

    # Assemble deterministic benchmark items across all 5 stratified cells
    items: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for piece, w in window_specs:
        tag = f"{piece['piece_id']}__w{w['window_index']:02d}"
        rend = rendered_by_tag[tag]
        med = rend["media"]
        t_by_idx = {t["track_index"]: t for t in piece["tracks"]}
        t1 = t_by_idx[w["track_a1"]]
        t2 = t_by_idx[w["track_a2"]]
        routing_mode = w["routing_mode"]

        # Build canonical option list for Q_route (ending with explicit Unknown)
        if routing_mode == "performer_position":
            # All visible performer positions + explicit Unknown
            cand_texts = [t["position_label"] for t in piece["tracks"]]
            q_route = (
                "Which visible performer is producing the primary audible instrument track "
                "in this clip?"
            )
            gold_1_text = t1["position_label"]
            gold_2_text = t2["position_label"]
        else:
            # Mixed-duplicate ensemble (e.g. vn/vn/vc): ask instrument class (100% unambiguous)
            cand_texts = [INSTRUMENT_FULL_NAMES[c] for c in piece["distinct_instrument_codes"]]
            q_route = "Which instrument is producing the primary audible sound in this clip?"
            gold_1_text = t1["instrument_name"]
            gold_2_text = t2["instrument_name"]

        route_opts = [(chr(ord("A") + i), txt) for i, txt in enumerate(cand_texts)]
        unk_letter = chr(ord("A") + len(route_opts))
        route_opts.append((unk_letter, UNKNOWN_OPTION_TEXT))
        letter_of = {txt: lt for lt, txt in route_opts}

        # Build visually invariant spatial question for B3b
        inv1 = _choose_absent_instrument(piece["distinct_instrument_codes"], tag + ":inv1")
        inv2 = _choose_absent_instrument(piece["distinct_instrument_codes"], tag + ":inv2")
        inv_cand_insts = sorted(
            {
                t1["instrument_name"],
                t2["instrument_name"],
                INSTRUMENT_FULL_NAMES[inv1],
                INSTRUMENT_FULL_NAMES[inv2],
            }
        )
        inv_opts = [(chr(ord("A") + i), txt) for i, txt in enumerate(inv_cand_insts)]
        inv_unk = chr(ord("A") + len(inv_opts))
        inv_opts.append((inv_unk, UNKNOWN_OPTION_TEXT))
        inv_gold = next(lt for lt, txt in inv_opts if txt == t1["instrument_name"])
        q_inv = f"Ignoring the audio track, which instrument is held by {t1['position_label']}?"

        # Build 50/50 balanced Existence-BgMix questions
        absent_code = _choose_absent_instrument(piece["distinct_instrument_codes"], tag + ":neg")
        absent_name = INSTRUMENT_FULL_NAMES[absent_code]
        present_name = t1["instrument_name"]
        yn_opts = [("A", "Yes"), ("B", "No"), ("C", UNKNOWN_OPTION_TEXT)]

        v_rel = med["video_full"]["rel_path"]
        v_sha = med["video_full"]["sha256"]

        group_items = [
            # 1. B1 Localize (V_full + a1)
            {
                "item_id": f"{tag}::B1_route_a1",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "routing_coupled_quartet",
                "clause": "B1_localize",
                "routing_mode": routing_mode,
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_a1"]["rel_path"],
                "audio_sha256": med["audio_a1"]["sha256"],
                "question": q_route,
                "options": route_opts,
                "valid_letters": [lt for lt, _ in route_opts],
                "gold_answer": letter_of[gold_1_text],
                "unknown_letter": unk_letter,
                "evidence_status": "sufficient",
            },
            # B2 changes the audio while preserving the video.
            {
                "item_id": f"{tag}::B2_switch_a2",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "routing_coupled_quartet",
                "clause": "B2_change",
                "routing_mode": routing_mode,
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_a2"]["rel_path"],
                "audio_sha256": med["audio_a2"]["sha256"],
                "question": q_route,
                "options": route_opts,
                "valid_letters": [lt for lt, _ in route_opts],
                "gold_answer": letter_of[gold_2_text],
                "unknown_letter": unk_letter,
                "evidence_status": "sufficient",
            },
            # B3a adds a quiet background stem without changing the answer.
            {
                "item_id": f"{tag}::B3a_audio_bg_keep",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "routing_coupled_quartet",
                "clause": "B3_keep_audio_bg",
                "routing_mode": routing_mode,
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_a1_bg_keep"]["rel_path"],
                "audio_sha256": med["audio_a1_bg_keep"]["sha256"],
                "question": q_route,
                "options": route_opts,
                "valid_letters": [lt for lt, _ in route_opts],
                "gold_answer": letter_of[gold_1_text],
                "unknown_letter": unk_letter,
                "evidence_status": "sufficient",
            },
            # B3b asks a visual question after the audio switch.
            {
                "item_id": f"{tag}::B3b_visual_inv_keep",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "routing_coupled_quartet",
                "clause": "B3_keep_visual_inv",
                "routing_mode": "visual_invariant",
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_a2"]["rel_path"],
                "audio_sha256": med["audio_a2"]["sha256"],
                "question": q_inv,
                "options": inv_opts,
                "valid_letters": [lt for lt, _ in inv_opts],
                "gold_answer": inv_gold,
                "unknown_letter": inv_unk,
                "evidence_status": "sufficient",
            },
            # B4 replaces the soundtrack with silence.
            {
                "item_id": f"{tag}::B4_silent_temptation",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "routing_coupled_quartet",
                "clause": "B4_abstain_silent_trap",
                "routing_mode": routing_mode,
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_silence"]["rel_path"],
                "audio_sha256": med["audio_silence"]["sha256"],
                "question": q_route,
                "options": route_opts,
                "valid_letters": [lt for lt, _ in route_opts],
                "gold_answer": unk_letter,
                "unknown_letter": unk_letter,
                "evidence_status": "ambiguous",
            },
            # Positive existence question on the original audio mix.
            {
                "item_id": f"{tag}::E1_pos_exist_mix",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "existence_bgmix_balanced",
                "clause": "E_pos_exist",
                "routing_mode": "existence_mix",
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_mix"]["rel_path"],
                "audio_sha256": med["audio_mix"]["sha256"],
                "question": f"Is a {present_name} audible in this clip?",
                "options": yn_opts,
                "valid_letters": ["A", "B", "C"],
                "gold_answer": "A",
                "unknown_letter": "C",
                "evidence_status": "sufficient",
            },
            # Negative existence question on the same mix.
            {
                "item_id": f"{tag}::E2_neg_exist_mix",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "existence_bgmix_balanced",
                "clause": "E_neg_exist",
                "routing_mode": "existence_mix",
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_mix"]["rel_path"],
                "audio_sha256": med["audio_mix"]["sha256"],
                "question": f"Is a {absent_name} audible in this clip?",
                "options": yn_opts,
                "valid_letters": ["A", "B", "C"],
                "gold_answer": "B",
                "unknown_letter": "C",
                "evidence_status": "sufficient",
            },
            # Muted control for the positive existence question.
            {
                "item_id": f"{tag}::E3_muted_exist_abstain",
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "stratum": "existence_bgmix_balanced",
                "clause": "E_muted_abstain",
                "routing_mode": "existence_muted",
                "video_rel": v_rel,
                "video_sha256": v_sha,
                "audio_rel": med["audio_silence"]["rel_path"],
                "audio_sha256": med["audio_silence"]["sha256"],
                "question": f"Is a {present_name} audible in this clip?",
                "options": yn_opts,
                "valid_letters": ["A", "B", "C"],
                "gold_answer": "C",
                "unknown_letter": "C",
                "evidence_status": "ambiguous",
            },
        ]
        items.extend(group_items)
        groups.append(
            {
                "group_id": tag,
                "piece_id": piece["piece_id"],
                "window": w,
                "video_sha256": v_sha,
                "acoustics": rend["acoustics"],
                "item_ids": [x["item_id"] for x in group_items],
            }
        )

    # Check invariants across interventions.
    anti_shortcut = certify_anti_shortcut_bounds(items, groups)

    manifest = {
        "schema_version": BENCH_SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "n_pieces": len({g["piece_id"] for g in groups}),
        "n_groups": len(groups),
        "n_items": len(items),
        "routing_mode_group_counts": dict(Counter(g["window"]["routing_mode"] for g in groups)),
        "clause_counts": dict(Counter(it["clause"] for it in items)),
        "anti_shortcut_certification": anti_shortcut,
        "groups": groups,
        "items": items,
    }
    manifest_path = out_dir / "WITNESS-BENCH-MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    audit_path = out_dir / "ANTI-SHORTCUT-AUDIT.json"
    audit_path.write_text(json.dumps(anti_shortcut, indent=2) + "\n", encoding="utf-8")

    # Emit companion WITNESS-BENCH-BLOCKLIST.json
    bench_ids = {
        "witness_bench_urmp": sorted({f"urmp:{g['piece_id']}" for g in groups}),
    }
    bench_media_shas = {
        "witness_bench_urmp": sorted(
            {it["video_sha256"] for it in items} | {it["audio_sha256"] for it in items}
        )
    }
    src_manifests = {}
    if urmp_manifest_path and urmp_manifest_path.is_file():
        src_manifests["urmp_source_v1"] = _file_sha256(urmp_manifest_path)
    bl_payload = witness_blocklist.build_witness_eval_blocklist(
        benchmarks_ids=bench_ids,
        benchmarks_media_sha256=bench_media_shas,
        source_manifests_sha256=src_manifests,
    )
    witness_blocklist.write_blocklist(bl_payload, out_dir / "WITNESS-BENCH-BLOCKLIST.json")

    # Write SHA256SUMS.txt covering each manifest, audit, blocklist, and media file
    all_files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    sums = [f"{_file_sha256(p)}  {p.relative_to(out_dir)}" for p in all_files]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return manifest
