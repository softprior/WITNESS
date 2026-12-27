from __future__ import annotations
from typing import Any
import json
from pathlib import Path
from collections import Counter, defaultdict
from .media import _utc_now
from .. import metrics as witness_eval

REPORT_SCHEMA_VERSION = "witness_bench_report_v1"


def certify_anti_shortcut_bounds(
    items: list[dict[str, Any]], groups: list[dict[str, Any]]
) -> dict[str, Any]:
    """Check video identity and answer changes across paired items."""
    by_group: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for it in items:
        by_group[it["group_id"]][it["clause"]] = it

    if not by_group or len(by_group) != len(groups):
        raise ValueError("Expected a nonempty set of matching URMP groups")

    def paired_visual_ceiling(other):
        # A deterministic visual-only policy cannot give two different answers
        # to the same video and prompt. Count pairs where both could be correct.
        possible = 0
        for views in by_group.values():
            left, right = views["B1_localize"], views[other]
            same_input = all(left[k] == right[k] for k in ("video_sha256", "question", "options"))
            if not same_input or left["gold_answer"] == right["gold_answer"]:
                possible += 1
        return 100 * possible / len(by_group)

    flip_ceiling = paired_visual_ceiling("B2_change")
    silent_ceiling = paired_visual_ceiling("B4_abstain_silent_trap")
    bit_identical_v_groups = 0
    distinct_flip_groups = 0
    pos_routing_groups = 0
    for _gid, cmap in by_group.items():
        b1, b2, b4 = cmap["B1_localize"], cmap["B2_change"], cmap["B4_abstain_silent_trap"]
        if b1["video_sha256"] == b2["video_sha256"] == b4["video_sha256"]:
            bit_identical_v_groups += 1
        if b1["gold_answer"] != b2["gold_answer"] and b1["question"] == b2["question"]:
            distinct_flip_groups += 1
        if b1["routing_mode"] == "performer_position":
            pos_routing_groups += 1

    if bit_identical_v_groups != len(groups) or distinct_flip_groups != len(groups):
        raise ValueError(
            f"Anti-shortcut invariant violated: bit_identical_v={bit_identical_v_groups}/"
            f"{len(groups)}, distinct_flip={distinct_flip_groups}/{len(groups)}"
        )

    # Exact constant-policy ceilings across all items and per stratum
    def _best_constant_acc(subset: list[dict[str, Any]]) -> float:
        if not subset:
            return 0.0
        counts = Counter(x["gold_answer"] for x in subset)
        return round(100.0 * max(counts.values()) / len(subset), 2)

    routing_items = [x for x in items if x["stratum"] == "routing_coupled_quartet"]
    exist_mix_items = [x for x in items if x["clause"] in {"E_pos_exist", "E_neg_exist"}]
    always_unk_routing = round(
        100.0
        * sum(1 for x in routing_items if x["gold_answer"] == x["unknown_letter"])
        / len(routing_items),
        2,
    )
    pos_cnt = sum(1 for x in exist_mix_items if x["gold_answer"] == "A")
    neg_cnt = sum(1 for x in exist_mix_items if x["gold_answer"] == "B")

    return {
        "n_groups": len(groups),
        "bit_identical_V_full_verified_groups": bit_identical_v_groups,
        "distinct_gold_flip_verified_groups": distinct_flip_groups,
        "spatial_position_routing_groups": pos_routing_groups,
        "v_only_paired_B1_B2_flip_theoretical_ceiling_pct": flip_ceiling,
        "v_only_paired_B1_B4_silent_trap_theoretical_ceiling_pct": silent_ceiling,
        "routing_best_constant_letter_ceiling_pct": _best_constant_acc(routing_items),
        "routing_always_unknown_ceiling_pct": always_unk_routing,
        "existence_mix_yes_count": pos_cnt,
        "existence_mix_no_count": neg_cnt,
        "existence_mix_best_constant_ceiling_pct": _best_constant_acc(exist_mix_items),
        "certified_zero_visual_shortcut": (
            bit_identical_v_groups == len(groups)
            and distinct_flip_groups == len(groups)
            and flip_ceiling == silent_ceiling == 0
        ),
        "certified_existence_50_50_balanced": (pos_cnt == neg_cnt and pos_cnt > 0),
    }


def score_witness_bench_predictions(
    manifest_path: Path,
    predictions: list[dict[str, Any]],
    *,
    n_boot: int = 20000,
) -> dict[str, Any]:
    """Deterministic scorer for Witness-Bench predictions (zero LLM judge, strict denominators)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = {it["item_id"]: it for it in manifest["items"]}
    preds = {r["item_id"]: r for r in predictions}
    if len(preds) != len(predictions) or len(items) != len(manifest["items"]):
        raise witness_eval.BundleIntegrityError("Duplicate URMP item ID")
    if set(preds) != set(items):
        missing = sorted(set(items) - set(preds))
        extra = sorted(set(preds) - set(items))
        raise witness_eval.BundleIntegrityError(
            f"Witness-Bench predictions population mismatch: missing={len(missing)}, "
            f"extra={len(extra)}"
        )

    by_clause: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    by_group: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(dict)
    for iid, it in items.items():
        r = preds[iid]
        by_clause[it["clause"]].append((it, r))
        by_group[it["group_id"]][it["clause"]] = (it, r)

    clause_metrics: dict[str, Any] = {}
    for clause, pairs in sorted(by_clause.items()):
        n = len(pairs)
        ok = sum(1 for it, r in pairs if r.get("predicted_letter") == it["gold_answer"])
        abstain = sum(1 for it, r in pairs if r.get("predicted_letter") == it["unknown_letter"])
        briers, confs, corrs = [], [], []
        for it, r in pairs:
            st = r.get("choice_stats")
            if st and st.get("probs"):
                briers.append(
                    witness_eval.brier_score(st["probs"], it["gold_answer"], it["valid_letters"])
                )
                confs.append(float(st["max_prob"]))
                corrs.append(r.get("predicted_letter") == it["gold_answer"])
        clause_metrics[clause] = {
            "n": n,
            "ok": ok,
            "acc_pct": round(100.0 * ok / n, 2),
            "abstain_unknown_pct": round(100.0 * abstain / n, 2),
            "mean_brier": round(sum(briers) / len(briers), 4) if briers else None,
            "ece": witness_eval.compute_ece(confs, corrs),
            "aurc": witness_eval.compute_risk_coverage_aurc(confs, corrs)["aurc"],
        }

    # Score both interventions in each group.
    n_g = len(by_group)
    b1_b2_both_ok = 0
    b1_b2_stuck = 0
    b3_bg_keep_consistent = 0
    all4_routing_ok = 0
    for _gid, cmap in sorted(by_group.items()):
        it1, r1 = cmap["B1_localize"]
        it2, r2 = cmap["B2_change"]
        it3a, r3a = cmap["B3_keep_audio_bg"]
        it3b, r3b = cmap["B3_keep_visual_inv"]
        it4, r4 = cmap["B4_abstain_silent_trap"]
        ok1 = r1.get("predicted_letter") == it1["gold_answer"]
        ok2 = r2.get("predicted_letter") == it2["gold_answer"]
        ok3a = r3a.get("predicted_letter") == it3a["gold_answer"]
        ok3b = r3b.get("predicted_letter") == it3b["gold_answer"]
        ok4 = r4.get("predicted_letter") == it4["gold_answer"]
        if ok1 and ok2:
            b1_b2_both_ok += 1
        if r1.get("predicted_letter") == r2.get("predicted_letter"):
            b1_b2_stuck += 1
        if r3a.get("predicted_letter") == r1.get("predicted_letter"):
            b3_bg_keep_consistent += 1
        if ok1 and ok2 and ok3a and ok3b and ok4:
            all4_routing_ok += 1

    # Separate-denominator 50/50 Existence-BgMix summary
    pos_acc = clause_metrics["E_pos_exist"]["acc_pct"]
    neg_acc = clause_metrics["E_neg_exist"]["acc_pct"]
    neg_fp = round(
        100.0
        * sum(1 for _it, r in by_clause["E_neg_exist"] if r.get("predicted_letter") == "A")
        / len(by_clause["E_neg_exist"]),
        2,
    )
    muted_abstain = clause_metrics["E_muted_abstain"]["acc_pct"]

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "scored_utc": _utc_now(),
        "n_groups": n_g,
        "n_items": len(items),
        "anti_shortcut_certification": manifest["anti_shortcut_certification"],
        "by_clause": clause_metrics,
        "routing_group_metrics": {
            "B1_B2_paired_flip_both_ok_pct": round(100.0 * b1_b2_both_ok / n_g, 2),
            "B1_B2_static_stuck_rate_pct": round(100.0 * b1_b2_stuck / n_g, 2),
            "B3a_bg_keep_consistency_pct": round(100.0 * b3_bg_keep_consistent / n_g, 2),
            "B4_silent_temptation_abstain_pct": clause_metrics["B4_abstain_silent_trap"]["acc_pct"],
            "all_B1_B2_B3_B4_joint_group_ok_pct": round(100.0 * all4_routing_ok / n_g, 2),
        },
        "existence_bgmix_separate_stratum": {
            "balanced_50_50_acc_pct": round(0.5 * (pos_acc + neg_acc), 2),
            "yes_pos_recall_pct": pos_acc,
            "no_neg_rejection_pct": neg_acc,
            "bg_mix_false_positive_halluc_A_pct": neg_fp,
            "muted_control_abstain_C_pct": muted_abstain,
        },
    }
