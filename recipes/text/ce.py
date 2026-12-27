"""Cross entropy for independently shuffled and matched views."""

from witness.losses import standard_masked_ce_per_row

from .data_collate import _collate_right_pad


def backward_ce_step(rows, *, model, pad_id, device, micro_batch_pairs):
    micro_rows = 2 * micro_batch_pairs
    if not rows or micro_rows < 1 or len(rows) % micro_rows:
        raise ValueError("Expected complete microbatches")
    accum = len(rows) // micro_rows
    total = 0.0
    for start in range(0, len(rows), micro_rows):
        chunk = rows[start : start + micro_rows]
        ids, mask, labels = _collate_right_pad([row[0] for row in chunk], pad_id, device)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        loss = standard_masked_ce_per_row(logits, labels).mean() / accum
        loss.backward()
        total += float(loss.detach())
    return {"loss": total}
