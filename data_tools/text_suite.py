from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from data_tools.prompts import _stable_sort_key
from data_tools.builders.squad import build_squad_removal_pairs, build_natural_squad2_dev
from data_tools.builders.hotpot import (
    _discover_hotpot_files,
    load_hotpot_records,
    build_hotpot_removal_pairs,
)
from data_tools.builders.coqa import build_coqa_val_eval
from data_tools.builders.qasper import build_qasper_sci_eval
from data_tools.builders.musique import build_musique_full_eval


def build_and_save_text_suite(
    raw_dir: Path,
    out_dir: Path,
    *,
    n_train_per_source: int = 1600,
    n_eval_per_source: int = 500,
    n_natural_per_class: int = 1000,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Build SQuAD and HotpotQA pairs and check for overlap between splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    squad_train = json.loads((raw_dir / "squad_train_v2.0.json").read_text(encoding="utf-8"))
    squad_dev = json.loads((raw_dir / "squad_dev_v2.0.json").read_text(encoding="utf-8"))
    hp_train_paths, hp_dev_paths = _discover_hotpot_files(raw_dir)
    hp_train_recs = load_hotpot_records(hp_train_paths)
    hp_dev_recs = load_hotpot_records(hp_dev_paths)

    sq_tr, sq_tr_arts = build_squad_removal_pairs(
        squad_train, max_pairs=n_train_per_source, seed=seed, split_tag="train"
    )
    sq_ev, sq_ev_arts = build_squad_removal_pairs(
        squad_dev, max_pairs=n_eval_per_source, seed=seed + 1, split_tag="dev"
    )
    if sq_tr_arts & sq_ev_arts:
        raise RuntimeError(f"SQuAD article leakage between train/dev: {sq_tr_arts & sq_ev_arts}")

    hp_tr, hp_tr_ids = build_hotpot_removal_pairs(
        hp_train_recs, max_pairs=n_train_per_source, seed=seed + 2, split_tag="train"
    )
    hp_ev, hp_ev_ids = build_hotpot_removal_pairs(
        hp_dev_recs,
        max_pairs=n_eval_per_source,
        seed=seed + 3,
        split_tag="dev",
        exclude_ids=hp_tr_ids,
    )
    if hp_tr_ids & hp_ev_ids:
        raise RuntimeError(f"HotpotQA ID leakage between train/dev: {hp_tr_ids & hp_ev_ids}")

    nat_dev = build_natural_squad2_dev(
        squad_dev, n_pos=n_natural_per_class, n_neg=n_natural_per_class, seed=seed + 4
    )

    train_pairs = sq_tr + hp_tr
    train_pairs.sort(key=lambda r: _stable_sort_key(seed + 10, r["pair_id"]))

    def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> str:
        payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in items)
        path.write_text(payload, encoding="utf-8")
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    files = {
        "train_pairs.jsonl": _write_jsonl(out_dir / "train_pairs.jsonl", train_pairs),
        "eval_squad_removal.jsonl": _write_jsonl(out_dir / "eval_squad_removal.jsonl", sq_ev),
        "eval_hotpot_removal.jsonl": _write_jsonl(out_dir / "eval_hotpot_removal.jsonl", hp_ev),
        "eval_natural_squad2.jsonl": _write_jsonl(out_dir / "eval_natural_squad2.jsonl", nat_dev),
    }
    manifest = {
        "schema": "witness_text_suite_v1",
        "seed": seed,
        "counts": {
            "train_pairs": len(train_pairs),
            "train_squad_removal": len(sq_tr),
            "train_hotpot_removal": len(hp_tr),
            "eval_squad_removal_pairs": len(sq_ev),
            "eval_hotpot_removal_pairs": len(hp_ev),
            "eval_natural_squad2_items": len(nat_dev),
        },
        "overlap_audit": {
            "squad_train_dev_article_overlap": 0,
            "hotpot_train_dev_id_overlap": 0,
        },
        "files_sha256": files,
    }
    (out_dir / "TEXT-DATASET-MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


EXTERNAL_BENCHMARKS = ("eval_coqa_val", "eval_qasper_sci", "eval_musique_full")


def _parquet_rows(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(str(path)).to_pylist()


def build_external_evals(
    external_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Build the supplied external benchmarks. Validate every split before writing."""
    if not external_dir.is_dir():
        raise FileNotFoundError(f"Expected a directory of external inputs: {external_dir}")

    coqa = external_dir / "coqa" / "data" / "validation-00000-of-00001.parquet"
    qasper = {
        split: external_dir / "qasper_raw" / f"qasper-{split}-v0.3.json"
        for split in ("dev", "test")
    }
    musique = external_dir / "musique" / "musique_full_v1.0_dev.jsonl"

    counts: dict[str, int] = {}
    payloads: dict[str, bytes] = {}

    def collect(name: str, items: list[dict[str, Any]]) -> None:
        if not items:
            raise ValueError(f"{name} produced no usable items. Check the source and split.")
        counts[f"{name}_total"] = len(items)
        n_negative = sum(item["is_unanswerable"] for item in items)
        if n_negative in (0, len(items)):
            raise ValueError(f"{name} needs both answerable and unanswerable items")
        counts[f"{name}_unanswerable"] = n_negative
        payloads[f"{name}.jsonl"] = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in items
        ).encode("utf-8")

    if (external_dir / "qasper_raw").is_dir():
        if not all(path.is_file() for path in qasper.values()):
            raise FileNotFoundError("QASPER requires both dev and test v0.3 JSON files")
        splits = {k: json.loads(path.read_text(encoding="utf-8")) for k, path in qasper.items()}
        if not all(splits.values()):
            raise ValueError("QASPER requires nonempty dev and test splits")
        collect("eval_qasper_sci", build_qasper_sci_eval(splits, seed=seed + 1))
    if (external_dir / "coqa").is_dir():
        if not coqa.is_file():
            raise FileNotFoundError(f"Missing CoQA validation file: {coqa}")
        collect("eval_coqa_val", build_coqa_val_eval(_parquet_rows(coqa), seed=seed))
    if (external_dir / "musique").is_dir():
        rows = [
            json.loads(line)
            for line in musique.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if any(not isinstance(row.get("answerable"), bool) for row in rows):
            raise ValueError("MuSiQue-Full requires a boolean answerable field on every row")
        collect("eval_musique_full", build_musique_full_eval(rows, n_per_class=1000, seed=seed + 3))

    if not payloads:
        raise FileNotFoundError(f"No supported external inputs found in {external_dir}")
    for name in EXTERNAL_BENCHMARKS:
        path = out_dir / f"{name}.jsonl"
        if path.is_file() and path.name not in payloads:
            raise FileExistsError(
                f"Rebuilding would leave stale {path}. Supply its source or use a fresh destination."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in payloads.items():
        (out_dir / filename).write_bytes(payload)
    manifest = {
        "schema": "witness_external_text_evals_v1",
        "seed": seed,
        "counts": counts,
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()},
    }
    (out_dir / "EXTERNAL-TEXT-MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
