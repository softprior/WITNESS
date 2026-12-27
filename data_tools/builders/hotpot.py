from __future__ import annotations

import hashlib
import json
import random
import string
from pathlib import Path
from typing import Any
from data_tools.prompts import TEXT_ABSTAIN_TEXT, normalize_text_for_match, _stable_sort_key


def _normalize_hotpot_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Normalize either official CMU JSON or Hugging Face Parquet HotpotQA row."""
    raw_sf = rec.get("supporting_facts")
    sf_pairs: list[tuple[str, int]] = []
    if isinstance(raw_sf, dict):
        titles = raw_sf.get("title") or []
        sids = raw_sf.get("sent_id") or []
        sf_pairs = [(str(t), int(i)) for t, i in zip(titles, sids, strict=True)]
    elif isinstance(raw_sf, list):
        sf_pairs = [(str(pair[0]), int(pair[1])) for pair in raw_sf]

    raw_ctx = rec.get("context")
    ctx_paras: list[tuple[str, list[str]]] = []
    if isinstance(raw_ctx, dict):
        titles = raw_ctx.get("title") or []
        sents_list = raw_ctx.get("sentences") or []
        for t, sents in zip(titles, sents_list, strict=True):
            ctx_paras.append((str(t), [str(s) for s in sents]))
    elif isinstance(raw_ctx, list):
        for pair in raw_ctx:
            ctx_paras.append((str(pair[0]), [str(s) for s in pair[1]]))

    return {
        "id": str(rec.get("_id") or rec.get("id") or "").strip(),
        "question": str(rec.get("question", "")).strip(),
        "answer": str(rec.get("answer", "")).strip(),
        "supporting_facts": sf_pairs,
        "context": ctx_paras,
    }


def load_hotpot_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Load HotpotQA rows from either JSON or Parquet files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        if path.suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError(f"Expected list in HotpotQA JSON {path}")
            rows.extend(_normalize_hotpot_record(r) for r in raw)
        elif path.suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            for rec in table.to_pylist():
                rows.append(_normalize_hotpot_record(rec))
        else:
            raise ValueError(f"Unsupported HotpotQA file format: {path}")
    return rows


def build_hotpot_removal_pairs(
    records: list[dict[str, Any]],
    *,
    max_pairs: int,
    seed: int,
    split_tag: str,
    max_context_chars: int = 3200,
    num_distractors: int = 2,
    exclude_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Construct clean multi-hop HotpotQA-Removal minimal pairs.

    x+: 2 gold paragraphs + 2 distractor paragraphs (shuffled deterministically).
    x-: exact same 4 paragraphs with ONLY the gold supporting_facts sentences removed.
    """
    excluded = exclude_ids or set()
    candidates: list[dict[str, Any]] = []
    for raw in records:
        rec = (
            _normalize_hotpot_record(raw)
            if "_id" in raw or isinstance(raw.get("context"), dict)
            else raw
        )
        qid = rec["id"]
        if not qid or qid in excluded:
            continue
        question = rec["question"]
        answer = rec["answer"]
        if not question or not answer:
            continue
        norm_ans = normalize_text_for_match(answer)
        # Keep extractive answers (skip yes/no so absence of answer string is 100% verifiable)
        if not norm_ans or norm_ans in {"yes", "no", "unknown"}:
            continue
        if answer.split()[0].strip(string.punctuation).lower() == "unknown":
            continue
        sf_set = {(str(t), int(i)) for t, i in rec["supporting_facts"]}
        if len(sf_set) < 2:
            continue
        gold_titles = {t for t, _ in sf_set}
        gold_paras = [(t, sents) for t, sents in rec["context"] if t in gold_titles and sents]
        dist_paras = [(t, sents) for t, sents in rec["context"] if t not in gold_titles and sents]
        if len(gold_paras) < 2 or len(dist_paras) < num_distractors:
            continue
        # Deterministically pick distractors and shuffle paragraph order
        rng = random.Random(int(hashlib.sha256(f"{seed}:{qid}".encode()).hexdigest()[:12], 16))
        chosen_dist = dist_paras[:num_distractors]
        paras = list(gold_paras) + list(chosen_dist)
        rng.shuffle(paras)

        pos_blocks: list[str] = []
        neg_blocks: list[str] = []
        removed_count = 0
        neg_sent_count = 0
        for title, sents in paras:
            pos_txt = " ".join(s.strip() for s in sents if s.strip())
            if pos_txt:
                pos_blocks.append(f"[{title}] {pos_txt}")
            kept = []
            for s_idx, sent in enumerate(sents):
                if (title, s_idx) in sf_set:
                    removed_count += 1
                elif sent.strip():
                    kept.append(sent.strip())
            neg_sent_count += len(kept)
            if kept:
                neg_blocks.append(f"[{title}] {' '.join(kept)}")
        if removed_count < 2 or neg_sent_count < 4:
            continue
        context_pos = "\n".join(pos_blocks).strip()
        context_neg = "\n".join(neg_blocks).strip()
        if not context_pos or not context_neg or len(context_pos) > max_context_chars:
            continue
        if len(context_neg) < 150 or context_pos == context_neg:
            continue
        # Hard purity check: answer must appear in context_pos and NOT in context_neg
        norm_pos = f" {normalize_text_for_match(context_pos)} "
        norm_neg = f" {normalize_text_for_match(context_neg)} "
        if f" {norm_ans} " not in norm_pos or f" {norm_ans} " in norm_neg:
            continue
        group_key = "|".join(sorted(gold_titles))
        candidates.append(
            {
                "pair_id": f"hotpot_rem_{split_tag}_{qid}",
                "source": "hotpot_removal",
                "group_id": f"hotpot::{group_key}",
                "hotpot_id": qid,
                "gold_titles": sorted(gold_titles),
                "question": question,
                "context_pos": context_pos,
                "context_neg": context_neg,
                "answer": answer,
                "gold_answers": [answer],
                "abstain_text": TEXT_ABSTAIN_TEXT,
            }
        )
    candidates.sort(key=lambda r: _stable_sort_key(seed, r["pair_id"]))
    selected = candidates[:max_pairs]
    if len(selected) < max_pairs:
        raise ValueError(
            f"Insufficient clean HotpotQA-Removal pairs ({len(selected)} < {max_pairs}) for {split_tag}"
        )
    used_ids = {r["hotpot_id"] for r in selected}
    return selected, used_ids


def _discover_hotpot_files(data_dir: Path) -> tuple[list[Path], list[Path]]:
    """Find HotpotQA train and validation files (supports JSON or HF Parquet)."""
    train_json = data_dir / "hotpot_train_v1.1.json"
    dev_json = data_dir / "hotpot_dev_distractor_v1.json"
    if train_json.is_file() and dev_json.is_file():
        return [train_json], [dev_json]
    train_pqs = sorted(data_dir.glob("hotpot_train*.parquet"))
    dev_pqs = sorted(data_dir.glob("hotpot_val*.parquet")) + sorted(
        data_dir.glob("hotpot_dev*.parquet")
    )
    if train_pqs and dev_pqs:
        return train_pqs, dev_pqs
    raise FileNotFoundError(
        f"HotpotQA train/dev files not found in {data_dir} "
        "(expected hotpot_train_v1.1.json + hotpot_dev_distractor_v1.json or hotpot_*.parquet)"
    )
