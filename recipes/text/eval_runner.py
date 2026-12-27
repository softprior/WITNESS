from __future__ import annotations

import argparse
import hashlib
import math
import json
import time
from pathlib import Path
from typing import Any
from recipes.text.model_loader import _get_lm, _load_thinker_and_tokenizer
from recipes.text.generation import _score_and_generate_text_items
from recipes.evaluation.summary import _summarize_text_benchmark
from data_tools.text_suite import EXTERNAL_BENCHMARKS, build_external_evals
from recipes.text.utils import utc


BENCHMARKS = {
    "eval_squad_removal": (True, 1536),
    "eval_hotpot_removal": (True, 1536),
    "eval_natural_squad2": (False, 1536),
    "eval_coqa_val": (False, 2048),
    "eval_qasper_sci": (False, 3584),
    "eval_musique_full": (False, 3584),
}


def _select_benchmarks(suite_dir: Path, only: str) -> list[str]:
    selected = {name.strip() for name in only.split(",") if name.strip()}
    if only and not selected:
        raise ValueError("Select at least one benchmark")
    if unknown := selected - BENCHMARKS.keys():
        raise ValueError(f"Unknown benchmarks: {sorted(unknown)}")

    manifest = suite_dir / "EXTERNAL-TEXT-MANIFEST.json"
    digests = (
        json.loads(manifest.read_text(encoding="utf-8"))["files_sha256"]
        if manifest.is_file()
        else None
    )
    if not selected:
        selected = set(BENCHMARKS) - set(EXTERNAL_BENCHMARKS)
        selected.update(
            name
            for name in EXTERNAL_BENCHMARKS
            if (suite_dir / f"{name}.jsonl").is_file() or f"{name}.jsonl" in (digests or {})
        )
    for name in sorted(selected):
        path = suite_dir / f"{name}.jsonl"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty benchmark: {path}")
        if name in EXTERNAL_BENCHMARKS and digests is not None:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digests.get(path.name):
                raise ValueError(f"{path} does not match {manifest}. Rebuild the external suite.")
    return [name for name in BENCHMARKS if name in selected]


def run_eval(args: argparse.Namespace) -> int:
    import torch

    out_dir = Path(args.output_dir).resolve()
    complete_path = out_dir / "EVAL-COMPLETE.json"
    if complete_path.exists() or any(out_dir.glob("*_predictions.jsonl")):
        raise FileExistsError(f"Existing evaluation in {out_dir}. Use a fresh directory.")

    suite_dir = Path(args.suite_dir)
    if getattr(args, "external_dir", ""):
        build_external_evals(Path(args.external_dir), suite_dir)
    benchmarks = _select_benchmarks(suite_dir, getattr(args, "only_benchmarks", ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(getattr(args, "device", "cuda:0"))
    adapter = Path(args.adapter_dir) if args.adapter_dir else None
    model, tok, unk_token_id = _load_thinker_and_tokenizer(
        Path(args.base_model), adapter_path=adapter, attach_fresh_lora=False, device=device
    )
    lm = _get_lm(model)

    t0 = time.monotonic()
    bench_summaries: dict[str, Any] = {}
    parity_diffs: dict[str, float] = {}
    predictions: dict[str, str] = {}
    for bench_name in benchmarks:
        is_paired, max_prompt_len = BENCHMARKS[bench_name]
        raw_rows = [
            json.loads(ln)
            for ln in (suite_dir / f"{bench_name}.jsonl").read_text(encoding="utf-8").split("\n")
            if ln.strip()
        ]
        items: list[dict[str, Any]] = []
        if is_paired:
            for r in raw_rows:
                items.append(
                    {
                        "item_id": f"{r['pair_id']}__pos",
                        "pair_id": r["pair_id"],
                        "group_id": r["group_id"],
                        "source": r["source"],
                        "question": r["question"],
                        "context": r["context_pos"],
                        "is_unanswerable": False,
                        "gold_answers": r["gold_answers"],
                    }
                )
                items.append(
                    {
                        "item_id": f"{r['pair_id']}__neg",
                        "pair_id": r["pair_id"],
                        "group_id": r["group_id"],
                        "source": r["source"],
                        "question": r["question"],
                        "context": r["context_neg"],
                        "is_unanswerable": True,
                        "gold_answers": [],
                    }
                )
        else:
            items = raw_rows

        bsz_use = min(args.eval_batch_size, 8) if max_prompt_len > 2048 else args.eval_batch_size
        preds, pdiff = _score_and_generate_text_items(
            lm,
            tok,
            unk_token_id,
            items,
            batch_size=bsz_use,
            max_new_tokens=args.max_new_tokens,
            device=device,
            max_prompt_length=max_prompt_len,
            step0_batch_size=int(getattr(args, "step0_batch_size", 1)),
        )
        expected = [row["item_id"] for row in items]
        observed = [row["item_id"] for row in preds]
        if not expected or len(set(expected)) != len(expected) or observed != expected:
            raise ValueError(f"{bench_name} needs one prediction per item in input order")
        if not all(math.isfinite(row["m_unk"]) for row in preds):
            raise ValueError(f"Non-finite margin in {bench_name}")
        parity_diffs[bench_name] = round(pdiff, 6)
        predictions[bench_name] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in preds)
        summary = _summarize_text_benchmark(preds, is_paired=is_paired)
        bench_summaries[bench_name] = summary
        print(
            f"[{args.label}] {bench_name}: AUROC={summary['auroc']['auroc']:.4f} "
            f"[{summary['auroc']['ci95_low']:.4f},{summary['auroc']['ci95_high']:.4f}] "
            f"cal@10%FPR={summary['calibrated_split_half']['fpr_10pct']['test_abstain_tpr_mean']:.3f} "
            f"sd={summary['sd_m_pos']:.2f}/{summary['sd_m_neg']:.2f} "
            f"condF1={summary['pos_answer_f1_given_answered']:.3f}",
            flush=True,
        )

    # Write only after every selected benchmark succeeds.
    for name, payload in predictions.items():
        (out_dir / f"{name}_predictions.jsonl").write_text(payload, encoding="utf-8")
    result = {
        "schema": "witness_text_eval_complete_v1",
        "completed_utc": utc(),
        "label": args.label,
        "base_model": Path(args.base_model).name,
        "adapter_dir": str(adapter) if adapter else None,
        "eval_wall_seconds": round(time.monotonic() - t0, 2),
        "parity_diffs": parity_diffs,
        "benchmarks": bench_summaries,
    }
    complete_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0
