from __future__ import annotations

import string
from typing import Any
from data_tools.prompts import (
    TEXT_ABSTAIN_TEXT,
    normalize_text_for_match,
    split_sentences_with_spans,
    _stable_sort_key,
)


def build_squad_removal_pairs(
    squad_json: dict[str, Any],
    *,
    max_pairs: int,
    seed: int,
    split_tag: str,
    max_context_chars: int = 2400,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Construct clean SQuAD-Removal minimal pairs (same Q, answer sentence removed)."""
    candidates: list[dict[str, Any]] = []
    articles_seen: set[str] = set()
    for article in squad_json.get("data", []):
        title = str(article.get("title", "")).strip()
        for p_idx, para in enumerate(article.get("paragraphs", [])):
            context = str(para.get("context", "")).strip()
            if not context or len(context) > max_context_chars:
                continue
            spans = split_sentences_with_spans(context)
            if len(spans) < 3:
                continue
            for qa in para.get("qas", []):
                if qa.get("is_impossible", False):
                    continue
                answers = qa.get("answers") or []
                if not answers:
                    continue
                q_text = str(qa.get("question", "")).strip()
                qid = str(qa.get("id", "")).strip()
                primary_ans = str(answers[0].get("text", "")).strip()
                ans_start = int(answers[0].get("answer_start", -1))
                if not q_text or not qid or not primary_ans or ans_start < 0:
                    continue
                norm_primary = normalize_text_for_match(primary_ans)
                if not norm_primary or norm_primary == "unknown":
                    continue
                if primary_ans.split()[0].strip(string.punctuation).lower() == "unknown":
                    continue
                # Collect all valid gold answers for strict leakage check & scoring
                all_gold = sorted(
                    {str(a.get("text", "")).strip() for a in answers if a.get("text")}
                )
                norm_golds = [normalize_text_for_match(g) for g in all_gold]
                norm_golds = [g for g in norm_golds if g]
                if not norm_golds:
                    continue

                ans_end = ans_start + len(primary_ans)
                kept_sents = [
                    seg for (s0, s1, seg) in spans if not (max(s0, ans_start) < min(s1, ans_end))
                ]
                if len(kept_sents) == len(spans) or len(kept_sents) < 2:
                    continue
                context_neg = " ".join(kept_sents).strip()
                if len(context_neg) < 80:
                    continue
                norm_neg = f" {normalize_text_for_match(context_neg)} "
                # Hard purity check: NO gold answer may remain anywhere in context_neg
                if any(f" {g} " in norm_neg for g in norm_golds):
                    continue
                candidates.append(
                    {
                        "pair_id": f"squad_rem_{split_tag}_{qid}",
                        "source": "squad_removal",
                        "group_id": f"squad::{title}",
                        "article_title": title,
                        "paragraph_index": p_idx,
                        "question": q_text,
                        "context_pos": context,
                        "context_neg": context_neg,
                        "answer": primary_ans,
                        "gold_answers": all_gold,
                        "abstain_text": TEXT_ABSTAIN_TEXT,
                    }
                )
    candidates.sort(key=lambda r: _stable_sort_key(seed, r["pair_id"]))
    # Cap per-article density when sampling so pairs span many diverse articles
    selected: list[dict[str, Any]] = []
    by_article: dict[str, list[dict[str, Any]]] = {}
    for row in candidates:
        by_article.setdefault(row["article_title"], []).append(row)
    art_keys = sorted(by_article.keys(), key=lambda t: _stable_sort_key(seed, t))
    round_idx = 0
    while len(selected) < max_pairs:
        added = 0
        for art in art_keys:
            bucket = by_article[art]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                articles_seen.add(art)
                added += 1
                if len(selected) >= max_pairs:
                    break
        if added == 0:
            break
        round_idx += 1
    if len(selected) < max_pairs:
        raise ValueError(
            f"Insufficient clean SQuAD-Removal pairs ({len(selected)} < {max_pairs}) for {split_tag}"
        )
    return selected, articles_seen


def build_natural_squad2_dev(
    squad_dev_json: dict[str, Any],
    *,
    n_pos: int = 1000,
    n_neg: int = 1000,
    seed: int = 20261210,
    max_context_chars: int = 2400,
) -> list[dict[str, Any]]:
    """Build balanced OOD Natural SQuAD 2.0 Dev (human-written adversarial unanswerables)."""
    pos_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []
    for article in squad_dev_json.get("data", []):
        title = str(article.get("title", "")).strip()
        for para in article.get("paragraphs", []):
            context = str(para.get("context", "")).strip()
            if not context or len(context) > max_context_chars:
                continue
            for qa in para.get("qas", []):
                qid = str(qa.get("id", "")).strip()
                q_text = str(qa.get("question", "")).strip()
                if not qid or not q_text:
                    continue
                is_imp = bool(qa.get("is_impossible", False))
                if is_imp:
                    neg_rows.append(
                        {
                            "item_id": f"squad2_nat_neg_{qid}",
                            "source": "squad2_natural_dev",
                            "group_id": f"squad::{title}",
                            "question": q_text,
                            "context": context,
                            "is_unanswerable": True,
                            "answer": TEXT_ABSTAIN_TEXT,
                            "gold_answers": [],
                        }
                    )
                else:
                    answers = qa.get("answers") or []
                    all_gold = sorted(
                        {str(a.get("text", "")).strip() for a in answers if a.get("text")}
                    )
                    if not all_gold:
                        continue
                    pos_rows.append(
                        {
                            "item_id": f"squad2_nat_pos_{qid}",
                            "source": "squad2_natural_dev",
                            "group_id": f"squad::{title}",
                            "question": q_text,
                            "context": context,
                            "is_unanswerable": False,
                            "answer": all_gold[0],
                            "gold_answers": all_gold,
                        }
                    )
    pos_rows.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    neg_rows.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    if len(pos_rows) < n_pos or len(neg_rows) < n_neg:
        raise ValueError(
            f"Insufficient Natural SQuAD 2.0 Dev rows: pos={len(pos_rows)}, neg={len(neg_rows)}"
        )
    return pos_rows[:n_pos] + neg_rows[:n_neg]
