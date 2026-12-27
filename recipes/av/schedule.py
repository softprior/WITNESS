from __future__ import annotations
from typing import Any
import random
import hashlib
import json


def _build_av_schedule(
    families: list[dict[str, Any]],
    globals_list: list[dict[str, Any]],
    *,
    epochs: int,
    families_per_step: int,
    globals_per_step: int,
    seed: int,
) -> tuple[list[list[dict[str, Any]]], str]:
    """Build the same deterministic family and anchor schedule for SyncCE and WITNESS."""
    rng = random.Random(seed)
    steps: list[list[dict[str, Any]]] = []
    g_order = list(range(len(globals_list)))
    rng.shuffle(g_order)
    g_cursor = 0
    step_ids_for_hash: list[list[str]] = []

    for _ep in range(epochs):
        f_order = list(range(len(families)))
        rng.shuffle(f_order)
        rem = len(f_order) % families_per_step
        if rem:
            f_order.extend(f_order[: families_per_step - rem])
        for s in range(0, len(f_order), families_per_step):
            batch_items: list[dict[str, Any]] = []
            ids_here: list[str] = []
            for fi in f_order[s : s + families_per_step]:
                batch_items.append({"kind": "family", "data": families[fi]})
                ids_here.append(families[fi]["family_id"])
            for _ in range(globals_per_step):
                gi = g_order[g_cursor % len(g_order)]
                g_cursor += 1
                batch_items.append({"kind": "global", "data": globals_list[gi]})
                ids_here.append(globals_list[gi]["row_id"])
            steps.append(batch_items)
            step_ids_for_hash.append(ids_here)

    sha = hashlib.sha256(
        json.dumps(step_ids_for_hash, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return steps, sha
