from __future__ import annotations
from typing import Any
from witness_av_data.prompt import MAX_NEW_TOKENS
from witness_av_data.benchmarks import choice as g2


def _run_batched_mcq(
    predictor: Any,
    device: Any,
    letter_ids: dict[str, int],
    eos: Any,
    eos_ids: set[int],
    batch_payloads: list[tuple[dict[str, Any], list[dict[str, Any]], Any, Any, Any]],
) -> list[dict[str, Any]]:
    import torch

    from .generation import last_token_logits

    texts: list[str] = []
    all_audios: list[Any] = []
    all_images: list[Any] = []
    all_videos: list[Any] = []
    for _it, conv, audios, images, videos in batch_payloads:
        texts.append(
            predictor.processor.apply_chat_template(
                conv, add_generation_prompt=True, tokenize=False
            )
        )
        if audios:
            all_audios.extend(audios)
        if images:
            all_images.extend(images)
        if videos:
            all_videos.extend(videos)

    tok = predictor.processor.tokenizer
    orig_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    try:
        inputs = predictor.processor(
            text=texts,
            audio=all_audios if all_audios else None,
            images=all_images if all_images else None,
            videos=all_videos if all_videos else None,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
    finally:
        tok.padding_side = orig_side

    padded_len = int(inputs["input_ids"].shape[-1])
    attn_mask = inputs.get("attention_mask")
    row_lens = (
        attn_mask.sum(dim=1).tolist()
        if attn_mask is not None
        else [padded_len] * len(batch_payloads)
    )
    if padded_len + MAX_NEW_TOKENS > 32768:
        if len(batch_payloads) > 1:
            out_recs: list[dict[str, Any]] = []
            for single in batch_payloads:
                out_recs.extend(
                    _run_batched_mcq(predictor, device, letter_ids, eos, eos_ids, [single])
                )
            return out_recs
        it = batch_payloads[0][0]
        return [
            {
                "item_id": it["item_id"],
                "video_id": it["video_id"],
                "status": "context_exceeded_refused",
                "input_tokens": int(row_lens[0]),
                "raw_output": "",
                "predicted_letter": None,
                "gold_answer": it["gold_answer"],
                "correct": False,
                "choice_stats": None,
            }
        ]

    for k, v in list(inputs.items()):
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to(
                device=device,
                dtype=predictor.model.dtype if v.is_floating_point() else v.dtype,
            )

    captured_first: list[Any] = []

    def _hook(_m: Any, _i: Any, out_t: Any, buf: list[Any] = captured_first) -> None:
        if not buf:
            buf.append(out_t[:, -1, :].detach().float().cpu())

    h = predictor.thinker.lm_head.register_forward_hook(_hook)
    try:
        with torch.inference_mode(), last_token_logits(predictor.thinker):
            out = predictor.model.generate(
                **inputs,
                use_audio_in_video=False,
                return_audio=False,
                thinker_max_new_tokens=MAX_NEW_TOKENS,
                thinker_num_beams=1,
                thinker_do_sample=False,
                thinker_eos_token_id=eos,
            )
    finally:
        h.remove()

    step0_mat = captured_first[0]
    suffix = out[:, padded_len:]
    decoded = predictor.processor.batch_decode(
        suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    records: list[dict[str, Any]] = []
    for idx, (it, _conv, _a, _im, _v) in enumerate(batch_payloads):
        valid_letters = tuple(it["valid_letters"])
        cstats = g2.summarize_choice_logits(step0_mat[idx], letter_ids, valid_letters)
        raw = decoded[idx]
        pred = g2.extract_choice_letter(raw, valid_letters)
        toks = suffix[idx].tolist()
        rec: dict[str, Any] = {
            "item_id": it["item_id"],
            "video_id": it.get("video_id", it.get("family_id", it["item_id"])),
            "status": "ok",
            "input_tokens": int(row_lens[idx]),
            "batch_size_used": len(batch_payloads),
            "raw_output": raw,
            "predicted_letter": pred,
            "gold_answer": it["gold_answer"],
            "correct": pred == it["gold_answer"],
            "choice_stats": cstats,
            "argmax_matches_generated": (cstats["argmax_letter"] == pred),
            "ended_eos": bool(toks and any(t in eos_ids for t in toks)),
        }
        for extra_k in (
            "qa_type",
            "condition",
            "question_type_id",
            "cut_stratum",
            "dave_type",
            "dave_task_label",
            "category",
            "parent_item_id",
            "witness_view",
            "anchor_source",
            "data_type",
            "task_type",
            "task_type_abbr",
        ):
            if extra_k in it:
                rec[extra_k] = it[extra_k]
        records.append(rec)
    return records
