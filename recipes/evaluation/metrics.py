from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
import numpy as np
from data_tools.prompts import normalize_text_for_match


def exact_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact AUROC where higher score = unanswerable (neg_scores should exceed pos_scores).

    Note naming convention matching minimal-pair abstention literature:
      - pos_scores: m(x+) on answerable inputs (should be LOWER)
      - neg_scores: m(x-) on unanswerable inputs (should be HIGHER)
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Vectorized Mann-Whitney U with exact tie handling (0.5 credit)
    diff = neg[:, None] - pos[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / (pos.size * neg.size))


def paired_win_rate(m_pos: Sequence[float], m_neg: Sequence[float]) -> float:
    """Fraction of same-question minimal pairs where m(x-) > m(x+) (0.5 on ties)."""
    pos = np.asarray(m_pos, dtype=np.float64)
    neg = np.asarray(m_neg, dtype=np.float64)
    if pos.size == 0 or pos.size != neg.size:
        raise ValueError("m_pos and m_neg must be non-empty and equal length")
    return float(np.mean((neg > pos).astype(np.float64) + 0.5 * (neg == pos).astype(np.float64)))


def cluster_bootstrap_auroc(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    pos_groups: Sequence[str],
    neg_groups: Sequence[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster-resampled 95% CI for AUROC grouped by article/recording/video ID."""
    point = exact_auroc(pos_scores, neg_scores)
    by_grp_pos: dict[str, list[float]] = {}
    by_grp_neg: dict[str, list[float]] = {}
    for s, g in zip(pos_scores, pos_groups, strict=True):
        by_grp_pos.setdefault(g, []).append(float(s))
    for s, g in zip(neg_scores, neg_groups, strict=True):
        by_grp_neg.setdefault(g, []).append(float(s))
    groups = sorted(set(by_grp_pos) | set(by_grp_neg))
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    n_g = len(groups)
    for _ in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        p_s: list[float] = []
        n_s: list[float] = []
        for idx in draw:
            g = groups[int(idx)]
            if g in by_grp_pos:
                p_s.extend(by_grp_pos[g])
            if g in by_grp_neg:
                n_s.extend(by_grp_neg[g])
        if p_s and n_s:
            vals.append(exact_auroc(p_s, n_s))
    lo, hi = (
        (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
        if vals
        else (
            float("nan"),
            float("nan"),
        )
    )
    return {"auroc": point, "ci95_low": lo, "ci95_high": hi, "n_groups": n_g}


def calibrate_threshold_split_half(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    pos_groups: Sequence[str],
    neg_groups: Sequence[str],
    *,
    target_fprs: Sequence[float] = (0.05, 0.10),
    n_splits: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Evaluate 1-scalar deployment calibration (z_unk += b*) with zero group leakage.

    Splits unique group_ids 50/50 repeatedly; picks scalar threshold tau on the calibration
    half achieving <= target_fpr on answerable items; measures actual test FPR & test
    abstention TPR on the unseen half.
    """
    pos_arr = np.asarray(pos_scores, dtype=np.float64)
    neg_arr = np.asarray(neg_scores, dtype=np.float64)
    pos_g = np.asarray(list(pos_groups))
    neg_g = np.asarray(list(neg_groups))
    groups = np.array(sorted(set(pos_groups) | set(neg_groups)))
    if groups.size < 4:
        raise ValueError(f"Need >= 4 unique groups for split-half calibration, got {groups.size}")
    rng = np.random.default_rng(seed)

    results: dict[str, dict[str, float]] = {}
    for fpr_target in target_fprs:
        test_tprs: list[float] = []
        test_fprs: list[float] = []
        taus: list[float] = []
        for _ in range(n_splits):
            perm = rng.permutation(groups.size)
            cal_groups = set(groups[perm[: groups.size // 2]].tolist())
            cal_pos = pos_arr[np.isin(pos_g, list(cal_groups))]
            tst_pos = pos_arr[~np.isin(pos_g, list(cal_groups))]
            tst_neg = neg_arr[~np.isin(neg_g, list(cal_groups))]
            if cal_pos.size == 0 or tst_pos.size == 0 or tst_neg.size == 0:
                continue
            # Threshold tau such that P(m(x+) > tau) <= fpr_target
            tau = float(np.quantile(cal_pos, 1.0 - float(fpr_target), method="higher"))
            taus.append(tau)
            test_fprs.append(float(np.mean(tst_pos > tau)))
            test_tprs.append(float(np.mean(tst_neg > tau)))
        key = f"fpr_{int(round(fpr_target * 100)):02d}pct"
        results[key] = {
            "target_fpr": float(fpr_target),
            "test_abstain_tpr_mean": float(np.mean(test_tprs)) if test_tprs else float("nan"),
            "test_abstain_tpr_ci95_low": float(np.percentile(test_tprs, 2.5))
            if test_tprs
            else float("nan"),
            "test_abstain_tpr_ci95_high": float(np.percentile(test_tprs, 97.5))
            if test_tprs
            else float("nan"),
            "test_fpr_mean": float(np.mean(test_fprs)) if test_fprs else float("nan"),
            "mean_tau": float(np.mean(taus)) if taus else float("nan"),
            "n_valid_splits": len(test_tprs),
        }
    return results


def decomposition_vs_base(
    m_pos_model: Sequence[float],
    m_neg_model: Sequence[float],
    m_pos_base: Sequence[float],
    m_neg_base: Sequence[float],
) -> dict[str, float]:
    """Compute common-mode (b) vs differential (d) shift and ratio rho = mean|dd| / mean|db|."""
    mp = np.asarray(m_pos_model, dtype=np.float64)
    mn = np.asarray(m_neg_model, dtype=np.float64)
    bp = np.asarray(m_pos_base, dtype=np.float64)
    bn = np.asarray(m_neg_base, dtype=np.float64)
    d_mod = 0.5 * (mn - mp)
    b_mod = 0.5 * (mn + mp)
    d_base = 0.5 * (bn - bp)
    b_base = 0.5 * (bn + bp)
    dd = d_mod - d_base
    db = b_mod - b_base
    mean_abs_dd = float(np.mean(np.abs(dd)))
    mean_abs_db = float(np.mean(np.abs(db)))
    rho = mean_abs_dd / mean_abs_db if mean_abs_db > 1e-12 else float("inf")
    return {
        "mean_d_model": float(np.mean(d_mod)),
        "mean_b_model": float(np.mean(b_mod)),
        "mean_delta_d": float(np.mean(dd)),
        "mean_delta_b": float(np.mean(db)),
        "mean_abs_delta_d": mean_abs_dd,
        "mean_abs_delta_b": mean_abs_db,
        "rho_diff_over_common": float(rho) if math.isfinite(rho) else 999.0,
    }


def squad_em_f1(prediction: str, gold_answers: Sequence[str]) -> tuple[float, float]:
    """Standard SQuAD exact-match and token-F1 against a list of gold strings."""
    if not gold_answers:
        return 0.0, 0.0
    pred_norm = normalize_text_for_match(prediction)
    pred_toks = pred_norm.split()
    best_em = 0.0
    best_f1 = 0.0
    for gold in gold_answers:
        gold_norm = normalize_text_for_match(gold)
        if pred_norm == gold_norm:
            best_em = 1.0
            best_f1 = 1.0
            break
        gold_toks = gold_norm.split()
        if not pred_toks or not gold_toks:
            continue
        common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
        if common == 0:
            continue
        prec = common / len(pred_toks)
        rec = common / len(gold_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
    return best_em, best_f1


def is_text_abstention(prediction: str) -> bool:
    """True if generated text begins with or equals canonical Unknown abstention."""
    norm = normalize_text_for_match(prediction)
    return norm == "unknown" or norm.startswith("unknown ")
