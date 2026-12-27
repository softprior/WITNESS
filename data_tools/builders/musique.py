from __future__ import annotations

from typing import Any
from data_tools.prompts import TEXT_ABSTAIN_TEXT, _stable_sort_key


def build_musique_full_eval(
    musique_rows: list[dict[str, Any]],
    *,
    n_per_class: int = 1000,
    max_context_chars: int = 12000,
    seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Build unmodified OOD MuSiQue-Full multi-hop abstention eval (AbstentionBench core suite).

    Keep all paragraphs in source order for both classes without using `is_supporting`.
    """
    pos_items: list[dict[str, Any]] = []
    neg_items: list[dict[str, Any]] = []
    for row in musique_rows:
        qid = str(row.get("id") or "").strip()
        q_text = str(row.get("question") or "").strip()
        paras = list(row.get("paragraphs") or [])
        if not qid or not q_text or not paras:
            continue
        blocks: list[str] = []
        for p in paras:
            title = str(p.get("title") or "").strip()
            ptxt = str(p.get("paragraph_text") or "").strip()
            if ptxt:
                blocks.append(f"[{title}] {ptxt}" if title else ptxt)
        ctx = "\n".join(blocks)[:max_context_chars].strip()
        if len(ctx) < 80:
            continue
        is_ans = bool(row.get("answerable", False))
        # Group by shared base question root (strip hop/pair suffix if present, else qid)
        gid = f"musique::{qid}"
        if is_ans:
            primary = str(row.get("answer") or "").strip()
            aliases = [str(a).strip() for a in (row.get("answer_aliases") or []) if str(a).strip()]
            golds = sorted({g for g in [primary, *aliases] if g and g.lower() != "unknown"})
            if not golds:
                continue
            pos_items.append(
                {
                    "item_id": f"musique_pos_{qid}",
                    "source": "musique_full_dev",
                    "group_id": gid,
                    "question": q_text,
                    "context": ctx,
                    "is_unanswerable": False,
                    "answer": primary if primary.lower() != "unknown" else golds[0],
                    "gold_answers": golds,
                }
            )
        else:
            neg_items.append(
                {
                    "item_id": f"musique_neg_{qid}",
                    "source": "musique_full_dev",
                    "group_id": gid,
                    "question": q_text,
                    "context": ctx,
                    "is_unanswerable": True,
                    "answer": TEXT_ABSTAIN_TEXT,
                    "gold_answers": [],
                }
            )
    pos_items.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    neg_items.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    n_use = (
        min(int(n_per_class), len(pos_items), len(neg_items))
        if n_per_class > 0
        else min(len(pos_items), len(neg_items))
    )
    return pos_items[:n_use] + neg_items[:n_use]
