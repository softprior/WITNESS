from __future__ import annotations
from typing import Any
import re
import math


def extract_choice_letter(raw: str, valid_letters: tuple[str, ...]) -> str | None:
    """Strictly extract a single uppercase option letter from valid_letters."""
    text = (raw or "").strip()
    if not text:
        return None
    valid_set = set(valid_letters)
    # 1. Exact single letter or leading "(E)" / "E." / "E:" / "E "
    m = re.match(r"^\s*\(?([A-Z])\)?(?:[\.\:\)\s]|$)", text)
    if m and m.group(1) in valid_set:
        return m.group(1)
    # 2. Explicit "option_X" or "answer is X"
    m = re.search(r"(?:option[_\s]+|answer\s*(?:is|:)\s*\(?)([A-Z])\b", text, re.IGNORECASE)
    if m and m.group(1).upper() in valid_set:
        return m.group(1).upper()
    # 3. Short reply containing a unique standalone valid uppercase letter
    if len(text) <= 24:
        hits = [ch for ch in re.findall(r"\b([A-Z])\b", text) if ch in valid_set]
        if len(hits) == 1:
            return hits[0]
    return None


def summarize_choice_logits(
    full_logits_1d: list[float] | Any,
    letter_token_ids: dict[str, int],
    valid_letters: tuple[str, ...],
) -> dict[str, Any]:
    """Exact FP32 step-0 softmax over valid_letters, entropy, margin, and full-vocab mass."""
    import torch

    vec = (
        full_logits_1d.detach().float().cpu()
        if isinstance(full_logits_1d, torch.Tensor)
        else torch.tensor(full_logits_1d, dtype=torch.float32)
    )
    raw = {ch: float(vec[letter_token_ids[ch]].item()) for ch in valid_letters}
    t = torch.tensor([raw[ch] for ch in valid_letters], dtype=torch.float32)
    probs_t = torch.softmax(t, dim=0)
    probs = {ch: round(float(probs_t[i].item()), 6) for i, ch in enumerate(valid_letters)}
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs.values())
    sorted_p = sorted(probs.values(), reverse=True)
    margin = (sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else sorted_p[0]
    lse_full = float(torch.logsumexp(vec, dim=0).item())
    vocab_mass = sum(math.exp(raw[ch] - lse_full) for ch in valid_letters)
    argmax_letter = max(valid_letters, key=lambda ch: raw[ch])
    return {
        "valid_letters": list(valid_letters),
        "logits": {ch: round(raw[ch], 4) for ch in valid_letters},
        "probs": probs,
        "argmax_letter": argmax_letter,
        "entropy_nats": round(entropy, 6),
        "max_prob": round(sorted_p[0], 6),
        "margin_top1_top2": round(margin, 6),
        "choice_vocab_mass": round(min(1.0, vocab_mass), 6),
    }


def brier_score(
    probs: dict[str, float], target_letter: str, valid_letters: tuple[str, ...]
) -> float:
    return round(
        sum(
            (float(probs[ch]) - (1.0 if ch == target_letter else 0.0)) ** 2 for ch in valid_letters
        ),
        6,
    )


def kl_div_generic(
    p: dict[str, float], q: dict[str, float], valid_letters: tuple[str, ...]
) -> float:
    eps = 1e-9
    return round(
        sum(
            max(float(p[ch]), eps) * math.log(max(float(p[ch]), eps) / max(float(q[ch]), eps))
            for ch in valid_letters
        ),
        6,
    )


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact rank-based AUROC (Mann-Whitney U), pure stdlib, handles ties."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return round(wins / (len(pos_scores) * len(neg_scores)), 4)
