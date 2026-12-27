from __future__ import annotations

from typing import Any
from data_tools.prompts import TEXT_ABSTAIN_TEXT, _stable_sort_key


def _extract_qasper_answer_text(ans_dict: dict[str, Any]) -> str:
    if ans_dict.get("unanswerable"):
        return ""
    spans = [str(s).strip() for s in (ans_dict.get("extractive_spans") or []) if str(s).strip()]
    if spans:
        return ", ".join(spans)
    free = str(ans_dict.get("free_form_answer") or "").strip()
    if free:
        return free
    yn = ans_dict.get("yes_no")
    if yn is True:
        return "Yes"
    if yn is False:
        return "No"
    return ""


def build_qasper_sci_eval(
    qasper_splits: dict[str, dict[str, Any]],
    *,
    n_pos: int = 480,
    max_context_chars: int = 10000,
    seed: int = 20261212,
) -> list[dict[str, Any]]:
    """Build OOD scientific-paper abstention eval from official QASPER dev + test JSONs.

    Applies identical context formatting (title + abstract + paper sections truncated cleanly at
    `max_context_chars`) to both answerable and majority-unanswerable items so there is zero
    context-construction confound.
    """
    pos_items: list[dict[str, Any]] = []
    neg_items: list[dict[str, Any]] = []

    for split_name, papers in sorted(qasper_splits.items()):
        for pid, paper in sorted(papers.items()):
            title = str(paper.get("title") or "").strip()
            abstract = str(paper.get("abstract") or "").strip()
            parts: list[str] = []
            if title:
                parts.append(f"Title: {title}")
            if abstract:
                parts.append(f"Abstract: {abstract}")
            for sec in paper.get("full_text") or []:
                sec_name = str(sec.get("section_name") or "").strip()
                paras = [str(p).strip() for p in (sec.get("paragraphs") or []) if str(p).strip()]
                if sec_name and paras:
                    parts.append(f"{sec_name}:\n" + "\n".join(paras))
                elif paras:
                    parts.append("\n".join(paras))
            context = "\n\n".join(parts)[:max_context_chars].strip()
            if len(context) < 120:
                continue

            for qa in paper.get("qas") or []:
                qid = str(qa.get("question_id") or "").strip()
                q_text = str(qa.get("question") or "").strip()
                ann_list = [
                    a.get("answer") or {} for a in (qa.get("answers") or []) if isinstance(a, dict)
                ]
                if not qid or not q_text or not ann_list:
                    continue
                n_unans = sum(1 for a in ann_list if bool(a.get("unanswerable")))
                if n_unans > len(ann_list) / 2.0:
                    neg_items.append(
                        {
                            "item_id": f"qasper_{split_name}_{qid}",
                            "source": f"qasper_{split_name}",
                            "group_id": f"qasper::{pid}",
                            "question": q_text,
                            "context": context,
                            "is_unanswerable": True,
                            "answer": TEXT_ABSTAIN_TEXT,
                            "gold_answers": [],
                        }
                    )
                elif n_unans == 0:
                    golds = sorted({t for a in ann_list if (t := _extract_qasper_answer_text(a))})
                    golds = [g for g in golds if g.lower() != "unknown"]
                    if not golds:
                        continue
                    pos_items.append(
                        {
                            "item_id": f"qasper_{split_name}_{qid}",
                            "source": f"qasper_{split_name}",
                            "group_id": f"qasper::{pid}",
                            "question": q_text,
                            "context": context,
                            "is_unanswerable": False,
                            "answer": golds[0],
                            "gold_answers": golds,
                        }
                    )

    pos_items.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    neg_items.sort(key=lambda r: _stable_sort_key(seed, r["item_id"]))
    by_paper: dict[str, list[dict[str, Any]]] = {}
    for item in pos_items:
        by_paper.setdefault(item["group_id"], []).append(item)
    p_keys = sorted(by_paper.keys(), key=lambda k: _stable_sort_key(seed + 1, k))
    selected_pos: list[dict[str, Any]] = []
    r_idx = 0
    while len(selected_pos) < min(n_pos, len(pos_items)):
        added = 0
        for pk in p_keys:
            bkt = by_paper[pk]
            if r_idx < len(bkt):
                selected_pos.append(bkt[r_idx])
                added += 1
                if len(selected_pos) >= n_pos:
                    break
        if added == 0:
            break
        r_idx += 1
    return selected_pos + neg_items
