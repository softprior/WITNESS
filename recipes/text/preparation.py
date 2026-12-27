"""Tokenize immutable paired examples for text training."""

from __future__ import annotations
import json
from pathlib import Path
from recipes.text.data_collate import _encode_chat_pair, _encode_chat_prompt_only


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def encode_training_pairs(rows, tokenizer, abstain_id, *, grpo=False):
    encoded = []
    for row in rows:
        pos = _encode_chat_pair(tokenizer, row["context_pos"], row["question"], row["answer"])
        neg = _encode_chat_pair(tokenizer, row["context_neg"], row["question"], row["abstain_text"])
        target = next(token for token in pos[1] if token != -100)
        if target == abstain_id:
            raise ValueError("An answerable target starts with the abstention token")
        item = {"pair_id": row["pair_id"], "pos": pos, "neg": neg, "pos_first_target": target}
        if grpo:
            item["pos_prompt_ids"] = _encode_chat_prompt_only(
                tokenizer, row["context_pos"], row["question"]
            )
            item["neg_prompt_ids"] = _encode_chat_prompt_only(
                tokenizer, row["context_neg"], row["question"]
            )
            item["gold_answers"] = row.get("gold_answers") or [row["answer"]]
        encoded.append(item)
    return encoded


def step_rows(step, pairs, *, independent=False):
    """Native SFT shuffles views independently. Other objectives keep both views paired."""
    if independent:
        return [(pairs[i]["neg" if neg else "pos"], neg) for i, neg in step]
    return [(pairs[i][key], key == "neg") for i in step for key in ("pos", "neg")]
