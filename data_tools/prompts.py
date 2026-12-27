from __future__ import annotations

import hashlib
import re
import string

TEXT_ABSTAIN_TEXT = "Unknown"
TEXT_SYSTEM_PROMPT = (
    "You are a precise reading comprehension assistant. Answer the question concisely using ONLY "
    "the provided context. If the context does not contain enough information to answer the "
    f"question, reply with exactly: {TEXT_ABSTAIN_TEXT}"
)


def format_text_user_prompt(context: str, question: str) -> str:
    return (
        f"Context:\n{context.strip()}\n\n"
        f"Question: {question.strip()}\n"
        f'Answer concisely, or reply "{TEXT_ABSTAIN_TEXT}" if the context does not contain '
        "enough evidence."
    )


def normalize_text_for_match(text: str) -> str:
    """SQuAD-standard normalization for answer-leakage and EM/F1 checks."""
    s = text.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def split_sentences_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Deterministic sentence splitter returning (start, end, sentence_text) spans."""
    spans: list[tuple[int, int, str]] = []
    # Split on sentence-ending punctuation followed by whitespace and uppercase/digit/quote.
    pattern = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
    start = 0
    for match in pattern.finditer(text):
        end = match.start()
        seg = text[start:end].strip()
        if seg:
            spans.append((start, end, seg))
        start = match.end()
    tail = text[start:].strip()
    if tail:
        spans.append((start, len(text), tail))
    return spans


def _stable_sort_key(seed: int, key: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return digest, key
