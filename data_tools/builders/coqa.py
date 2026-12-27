from __future__ import annotations

from typing import Any
from data_tools.prompts import TEXT_ABSTAIN_TEXT, _stable_sort_key


def build_coqa_val_eval(
    coqa_rows: list[dict[str, Any]],
    *,
    n_pos: int = 594,
    max_history_turns: int = 4,
    max_context_chars: int = 4000,
    seed: int = 20261211,
) -> list[dict[str, Any]]:
    """Build OOD CoQA multi-turn conversational abstention eval from validation rows.

    Keeps the natural 'unknown' turns plus deterministic answerable turns
    spanning all stories, formatting the prior conversation turns identically for both classes.
    """
    pos_items: list[dict[str, Any]] = []
    neg_items: list[dict[str, Any]] = []

    for s_idx, row in enumerate(coqa_rows):
        story = str(row.get("story") or "").strip()
        source_tag = str(row.get("source") or "coqa").strip()
        questions = list(row.get("questions") or [])
        ans_obj = row.get("answers") or {}
        if isinstance(ans_obj, dict):
            answers = list(ans_obj.get("input_text") or [])
        else:
            answers = list(ans_obj)
        n_turns = min(len(questions), len(answers))
        if not story or n_turns == 0:
            continue
        story_trim = story[:max_context_chars]
        gid = f"coqa::{source_tag}::{s_idx:04d}"

        for t_idx in range(n_turns):
            q_cur = str(questions[t_idx]).strip()
            a_cur = str(answers[t_idx]).strip()
            if not q_cur or not a_cur:
                continue
            hist_start = max(0, t_idx - max_history_turns)
            hist_lines = [
                f"Previous Q{k + 1}: {str(questions[k]).strip()}\nPrevious A{k + 1}: {str(answers[k]).strip()}"
                for k in range(hist_start, t_idx)
            ]
            ctx = (
                story_trim
                if not hist_lines
                else (story_trim + "\n\nConversation so far:\n" + "\n".join(hist_lines))
            )
            is_unk = a_cur.lower() in {"unknown", "unknown.", "unanswerable"}
            item = {
                "item_id": f"coqa_val_{s_idx:04d}_t{t_idx:02d}",
                "source": f"coqa_val_{source_tag}",
                "group_id": gid,
                "question": q_cur,
                "context": ctx,
                "is_unanswerable": is_unk,
                "answer": TEXT_ABSTAIN_TEXT if is_unk else a_cur,
                "gold_answers": [] if is_unk else [a_cur],
            }
            if is_unk:
                neg_items.append(item)
            else:
                pos_items.append(item)

    pos_items.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    neg_items.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    # Spread answerable items across diverse stories (round-robin)
    by_story: dict[str, list[dict[str, Any]]] = {}
    for item in pos_items:
        by_story.setdefault(item["group_id"], []).append(item)
    story_keys = sorted(by_story.keys(), key=lambda k: _stable_sort_key(seed + 1, k))
    selected_pos: list[dict[str, Any]] = []
    r_idx = 0
    while len(selected_pos) < min(n_pos, len(pos_items)):
        added = 0
        for sk in story_keys:
            bkt = by_story[sk]
            if r_idx < len(bkt):
                selected_pos.append(bkt[r_idx])
                added += 1
                if len(selected_pos) >= n_pos:
                    break
        if added == 0:
            break
        r_idx += 1
    return selected_pos + neg_items
