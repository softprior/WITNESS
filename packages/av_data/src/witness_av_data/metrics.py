from __future__ import annotations
from typing import Any
from collections import defaultdict
from collections.abc import Mapping, Iterable


class BundleIntegrityError(ValueError):
    """Raised fail-closed when an evaluation artifact violates hash, coverage, or pairing rules."""


def brier_score(
    probs: Mapping[str, float], target_letter: str, valid_letters: Iterable[str]
) -> float:
    letters = tuple(valid_letters)
    return round(
        sum((float(probs[ch]) - (1.0 if ch == target_letter else 0.0)) ** 2 for ch in letters),
        6,
    )


def compute_ece(
    confidences: list[float], correctness: list[bool], *, n_bins: int = 10
) -> float | None:
    """Standard L1 Expected Calibration Error over uniform confidence bins."""
    if not confidences or len(confidences) != len(correctness):
        return None
    n = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c <= hi if b == 0 else lo < c <= hi)]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(1.0 if correctness[i] else 0.0 for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def compute_risk_coverage_aurc(scores: list[float], correctness: list[bool]) -> dict[str, Any]:
    """Exact Area Under Risk-Coverage Curve (lower is better; 0.0 = perfect selective ranking).

    Sorts items descending by confidence score ``scores`` and evaluates cumulative selective
    risk at every coverage k/N (tie-averaged deterministically by group mean risk).
    """
    if not scores or len(scores) != len(correctness):
        return {"aurc": None, "n": 0, "curve_deciles": []}
    n = len(scores)
    # Deterministic tie-safe grouping: equal confidence values share their group average error
    by_score: dict[float, list[bool]] = defaultdict(list)
    for sc, ok in zip(scores, correctness, strict=True):
        by_score[round(float(sc), 8)].append(bool(ok))
    ordered_errors: list[float] = []
    for sc in sorted(by_score, reverse=True):
        grp = by_score[sc]
        grp_err = sum(0.0 if ok else 1.0 for ok in grp) / len(grp)
        ordered_errors.extend([grp_err] * len(grp))

    cum_err = 0.0
    risks: list[float] = []
    for k, err in enumerate(ordered_errors, 1):
        cum_err += err
        risks.append(cum_err / k)
    aurc = sum(risks) / n
    deciles: list[dict[str, float]] = []
    for pct in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        k = max(1, min(n, round(n * pct / 100.0)))
        deciles.append(
            {
                "coverage_pct": round(100.0 * k / n, 1),
                "selective_risk_pct": round(100.0 * risks[k - 1], 2),
                "selective_acc_pct": round(100.0 * (1.0 - risks[k - 1]), 2),
            }
        )
    return {"aurc": round(aurc, 4), "n": n, "curve_deciles": deciles}
