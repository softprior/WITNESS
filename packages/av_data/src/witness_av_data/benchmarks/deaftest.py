from __future__ import annotations
from typing import Any
import os
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from ..prompt import SYSTEM_PROMPT
from ..media import _check_one_media_file
from . import choice as g2


def extract_deaftest_items(parquet_path: Path, media_dir: Path) -> list[dict[str, Any]]:
    """Extract all Deaftest rows + embedded audio bytes in parallel with header validation."""
    import pyarrow.parquet as pq

    media_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(str(parquet_path))
    table = pf.read()
    n_rows = table.num_rows
    col_names = set(table.schema.names)
    audio_cols = [c for c in ("audio_1", "audio_2", "audio_3", "audio_4") if c in col_names]

    raw_records: list[dict[str, Any]] = []
    write_jobs: list[tuple[Path, bytes]] = []
    for idx in range(n_rows):
        qid = str(table.column("question_id")[idx].as_py())
        qtype = str(table.column("question_type_id")[idx].as_py() or "")
        dtype = str(table.column("data_type")[idx].as_py() or "")
        question = str(table.column("question")[idx].as_py() or "").strip()
        opts_raw = table.column("options")[idx].as_py()
        if not isinstance(opts_raw, list) or not opts_raw:
            raise ValueError(f"Deaftest row {qid}: invalid options {opts_raw!r}")
        options = [(chr(ord("A") + i), str(v).strip()) for i, v in enumerate(opts_raw)]
        valid_letters = [lt for lt, _ in options]
        gold = str(table.column("answer")[idx].as_py() or "").strip().upper()
        if gold not in valid_letters:
            raise ValueError(f"Deaftest row {qid}: gold {gold!r} not in {valid_letters}")

        aud_paths: list[str] = []
        safe_qid = re.sub(r"[^A-Za-z0-9_.-]+", "_", qid)
        for ac in audio_cols:
            val = table.column(ac)[idx].as_py()
            if val is None:
                continue
            blob = val.get("bytes") if isinstance(val, dict) else val
            if not isinstance(blob, (bytes, bytearray)) or len(blob) < 16:
                raise ValueError(f"Deaftest row {qid} {ac}: empty/invalid audio bytes")
            dst = media_dir / f"{idx:04d}_{safe_qid}_{ac}.wav"
            aud_paths.append(str(dst))
            if not dst.is_file() or dst.stat().st_size != len(blob):
                write_jobs.append((dst, bytes(blob)))

        if not aud_paths:
            raise ValueError(f"Deaftest row {qid}: zero audio tracks")

        raw_records.append(
            {
                "item_id": f"deaftest:{idx:04d}:{qid}",
                "question_id": qid,
                "question_type_id": qtype,
                "data_type": dtype,
                "question": question,
                "options": options,
                "valid_letters": valid_letters,
                "gold_answer": gold,
                "audio_paths": aud_paths,
                "total_audio_bytes": sum(
                    len(
                        table.column(ac)[idx].as_py().get("bytes")
                        if isinstance(table.column(ac)[idx].as_py(), dict)
                        else table.column(ac)[idx].as_py()
                    )
                    for ac in audio_cols
                    if table.column(ac)[idx].as_py() is not None
                ),
            }
        )

    def _write_one(job: tuple[Path, bytes]) -> None:
        dst, blob = job
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, dst)

    if write_jobs:
        workers = min(32, max(4, os.cpu_count() or 8))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_write_one, j) for j in write_jobs]
            for f in as_completed(futs):
                f.result()

    # Parallel audio header verification
    all_paths = sorted({p for r in raw_records for p in r["audio_paths"]})
    bad: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(32, max(4, os.cpu_count() or 8))) as pool:
        futs = [pool.submit(_check_one_media_file, "audio", p) for p in all_paths]
        for f in as_completed(futs):
            st = f.result()
            if not st["ok"]:
                bad.append(st)
    if bad:
        raise ValueError(f"Deaftest extracted {len(bad)} unreadable audio files: {bad[:3]}")
    return raw_records


def build_deaftest_conversation(item: dict[str, Any]) -> list[dict[str, Any]]:
    opt_lines = "\n".join(f"{lt}. {txt}" for lt, txt in item["options"])
    valid = item["valid_letters"]
    letters_str = ", ".join(valid[:-1]) + f", or {valid[-1]}" if len(valid) > 1 else valid[0]
    content: list[dict[str, Any]] = [{"type": "audio", "audio": p} for p in item["audio_paths"]]
    prompt = (
        "Your task is to accurately answer the multiple-choice question based on the given "
        "audio clip(s).\n"
        f"Question: {item['question']}\n"
        f"Choices:\n{opt_lines}\n"
        f"Your answer should be a single capital letter: {letters_str}. "
        "Don't generate any other text.\n"
    )
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def summarize_deaftest_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    ok = sum(1 for r in records if r["correct"])
    briers = [
        g2.brier_score(
            r["choice_stats"]["probs"],
            r["gold_answer"],
            tuple(r["choice_stats"]["valid_letters"]),
        )
        for r in records
        if r.get("choice_stats")
    ]
    by_qtype: dict[str, Any] = {}
    for qt in sorted({str(r.get("question_type_id", "")) for r in records}):
        qrs = [r for r in records if str(r.get("question_type_id", "")) == qt]
        qok = sum(1 for r in qrs if r["correct"])
        by_qtype[qt] = {"n": len(qrs), "ok": qok, "acc_pct": round(100.0 * qok / len(qrs), 2)}
    return {
        "n": n,
        "ok": ok,
        "acc_pct": round(100.0 * ok / n, 2),
        "mean_brier": round(sum(briers) / len(briers), 4) if briers else None,
        "by_question_type": by_qtype,
    }
