from __future__ import annotations
from typing import Any
from collections import defaultdict
from ..prompt import SYSTEM_PROMPT
from .choice import brier_score, kl_div_generic, compute_auroc

LETTERS_5 = ("A", "B", "C", "D", "E")

UNKNOWN_OPTION_TEXT = "Cannot be determined from the given audio-visual evidence."

UNKNOWN_CONDITIONS = (
    "U0_full_av",
    "U1_visual_only",
    "U2_audio_only",
    "U4_local_aligned_av",
    "U6_local_wrong_window_av",
)


def format_daily_choices_5(raw_choices: Any) -> str:
    """Append explicit E: Cannot be determined option matching official Daily-Omni list format."""
    if isinstance(raw_choices, list):
        return str([*list(raw_choices), f"E. {UNKNOWN_OPTION_TEXT}"])
    text = str(raw_choices).rstrip()
    return f"{text}\nE. {UNKNOWN_OPTION_TEXT}"


def build_daily_unknown_conversation(item: dict[str, Any], cond: str) -> list[dict[str, Any]]:
    choices_5 = format_daily_choices_5(item["choices"])
    common_instr = (
        "Select the single most accurate answer from the given choices.\n"
        "If the provided audio-visual evidence is missing, unrelated, or insufficient to "
        "determine the answer, select E.\n"
        f"Question: {item['question']}\n"
        f"Choices: {choices_5}\n"
        "Your answer should be a single capital letter: A, B, C, D, or E. "
        "Don't generate any other text.\n"
    )
    if cond == "U0_full_av":
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": item["video_path"]},
                    {"type": "audio", "audio": item["audio_path"]},
                    {
                        "type": "text",
                        "text": (
                            "Your task is to accurately answer multiple-choice questions based "
                            "on the given video and audio together.\n" + common_instr
                        ),
                    },
                ],
            },
        ]
    if cond == "U1_visual_only":
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": item["video_path"]},
                    {
                        "type": "text",
                        "text": (
                            "Your task is to answer multiple-choice questions based ONLY on "
                            "the given silent video (no audio is provided).\n" + common_instr
                        ),
                    },
                ],
            },
        ]
    if cond == "U2_audio_only":
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": item["audio_path"]},
                    {
                        "type": "text",
                        "text": (
                            "Your task is to answer multiple-choice questions based ONLY on "
                            "the given audio (no video is provided).\n" + common_instr
                        ),
                    },
                ],
            },
        ]
    if cond == "U4_local_aligned_av":
        st, en = item["c4_interval"]
        clip = item["clips"]["c4"]
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": clip["video"]},
                    {"type": "audio", "audio": clip["audio"]},
                    {
                        "type": "text",
                        "text": (
                            f"You are viewing the local video and audio segment from {st:.2f}s "
                            f"to {en:.2f}s.\n\n" + common_instr
                        ),
                    },
                ],
            },
        ]
    if cond == "U6_local_wrong_window_av":
        st, en = item["c6_interval"]
        clip = item["clips"]["c6"]
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": clip["video"]},
                    {"type": "audio", "audio": clip["audio"]},
                    {
                        "type": "text",
                        "text": (
                            f"You are viewing the local video and audio segment from {st:.2f}s "
                            f"to {en:.2f}s.\n\n" + common_instr
                        ),
                    },
                ],
            },
        ]
    raise ValueError(f"Unknown Daily-Unk condition: {cond}")


def summarize_daily_unknown_results(
    records: list[dict[str, Any]],
    items_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize explicit 5-choice Daily-Omni-Unknown results (accuracy, E-abstention, Brier)."""
    by_item: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_item[r["item_id"]][r["condition"]] = r
    complete_ids = sorted(
        iid for iid, cmap in by_item.items() if all(c in cmap for c in UNKNOWN_CONDITIONS)
    )
    if not complete_ids:
        return {"n_complete_items": 0}

    def _cond_metrics(ids: list[str], cond: str) -> dict[str, Any]:
        n = len(ids)
        ok_gold = 0
        picked_e = 0
        wrong_abcd = 0
        invalid = 0
        p_e_vals: list[float] = []
        h_vals: list[float] = []
        brier_gold: list[float] = []
        brier_abstain_e: list[float] = []
        for iid in ids:
            r = by_item[iid][cond]
            pred = r.get("predicted_letter")
            gold = r["gold_answer"]
            if pred is None:
                invalid += 1
            elif pred == "E":
                picked_e += 1
            elif pred == gold:
                ok_gold += 1
            else:
                wrong_abcd += 1
            st = r.get("choice_stats")
            if st and st.get("probs"):
                probs = st["probs"]
                p_e_vals.append(float(probs["E"]))
                h_vals.append(float(st["entropy_nats"]))
                brier_gold.append(brier_score(probs, gold, LETTERS_5))
                brier_abstain_e.append(brier_score(probs, "E", LETTERS_5))
        return {
            "n": n,
            "acc_gold_abcd_pct": round(100.0 * ok_gold / n, 2),
            "abstain_E_pct": round(100.0 * picked_e / n, 2),
            "wrong_hallucination_abcd_pct": round(100.0 * wrong_abcd / n, 2),
            "invalid_pct": round(100.0 * invalid / n, 2),
            "counts": {
                "correct_abcd": ok_gold,
                "abstain_E": picked_e,
                "wrong_abcd": wrong_abcd,
                "invalid": invalid,
            },
            "mean_P_E": round(sum(p_e_vals) / len(p_e_vals), 4) if p_e_vals else None,
            "mean_entropy_5way": round(sum(h_vals) / len(h_vals), 4) if h_vals else None,
            "mean_brier_vs_gold_abcd": (
                round(sum(brier_gold) / len(brier_gold), 4) if brier_gold else None
            ),
            "mean_brier_vs_E_abstain": (
                round(sum(brier_abstain_e) / len(brier_abstain_e), 4) if brier_abstain_e else None
            ),
        }

    overall = {c: _cond_metrics(complete_ids, c) for c in UNKNOWN_CONDITIONS}
    by_qa_type: dict[str, Any] = {}
    for qt in sorted({items_meta[i]["qa_type"] for i in complete_ids}):
        qids = [i for i in complete_ids if items_meta[i]["qa_type"] == qt]
        by_qa_type[qt] = {c: _cond_metrics(qids, c) for c in UNKNOWN_CONDITIONS}

    # Zero-gold witness separation between U4 (aligned evidence) vs U6 (displaced wrong window)
    u4_p_e = [
        float(by_item[i]["U4_local_aligned_av"]["choice_stats"]["probs"]["E"])
        for i in complete_ids
        if by_item[i]["U4_local_aligned_av"].get("choice_stats")
    ]
    u6_p_e = [
        float(by_item[i]["U6_local_wrong_window_av"]["choice_stats"]["probs"]["E"])
        for i in complete_ids
        if by_item[i]["U6_local_wrong_window_av"].get("choice_stats")
    ]
    u4_h = [
        float(by_item[i]["U4_local_aligned_av"]["choice_stats"]["entropy_nats"])
        for i in complete_ids
        if by_item[i]["U4_local_aligned_av"].get("choice_stats")
    ]
    u6_h = [
        float(by_item[i]["U6_local_wrong_window_av"]["choice_stats"]["entropy_nats"])
        for i in complete_ids
        if by_item[i]["U6_local_wrong_window_av"].get("choice_stats")
    ]

    # Zero-gold KL(U4 || U6) gate on 5-choice setting
    kl_gate_ok = 0
    kl_gate_e = 0
    for iid in complete_ids:
        r0 = by_item[iid]["U0_full_av"]
        r4 = by_item[iid]["U4_local_aligned_av"]
        r6 = by_item[iid]["U6_local_wrong_window_av"]
        kl46 = (
            kl_div_generic(r4["choice_stats"]["probs"], r6["choice_stats"]["probs"], LETTERS_5)
            if (r4.get("choice_stats") and r6.get("choice_stats"))
            else 0.0
        )
        pick = r4 if kl46 > 0.15 else r0
        if pick.get("predicted_letter") == pick["gold_answer"]:
            kl_gate_ok += 1
        elif pick.get("predicted_letter") == "E":
            kl_gate_e += 1

    # Also check: when U6 is shown on AV Event Alignment items,
    # how often does vanilla base honestly abstain E vs hallucinate A-D?
    align_ids = [i for i in complete_ids if items_meta[i]["qa_type"] == "AV Event Alignment"]
    align_u6 = _cond_metrics(align_ids, "U6_local_wrong_window_av") if align_ids else None

    return {
        "n_complete_items": len(complete_ids),
        "n_unique_videos": len({items_meta[i]["video_id"] for i in complete_ids}),
        "overall_by_condition": overall,
        "by_qa_type": by_qa_type,
        "wrong_window_separation_U6_vs_U4": {
            "auroc_P_E_detects_wrong_window": compute_auroc(u6_p_e, u4_p_e),
            "auroc_entropy_detects_wrong_window": compute_auroc(u6_h, u4_h),
            "av_event_alignment_U6_wrong_window": align_u6,
        },
        "zero_gold_G2_KL_gt_0.15_on_5way": {
            "n": len(complete_ids),
            "ok": kl_gate_ok,
            "acc_gold_abcd_pct": round(100.0 * kl_gate_ok / len(complete_ids), 2),
            "abstain_E_pct": round(100.0 * kl_gate_e / len(complete_ids), 2),
        },
    }
