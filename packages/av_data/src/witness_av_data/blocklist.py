from __future__ import annotations
from typing import Any
import os
import json
import hashlib
from pathlib import Path
from collections.abc import Mapping, Iterable
from datetime import UTC, datetime
from .contamination import SourceIdBlocklist, normalise_source_id, overlap

BLOCKLIST_SCHEMA_VERSION = "witness_eval_blocklist_v1"

AUDIT_SCHEMA_VERSION = "witness_contamination_audit_v1"


class ContaminationError(ValueError):
    """Raised fail-closed whenever a training pool collides with any Witness-Eval source."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_witness_eval_blocklist(
    *,
    benchmarks_ids: Mapping[str, Iterable[str]],
    benchmarks_media_sha256: Mapping[str, Iterable[str]] | None = None,
    source_manifests_sha256: Mapping[str, str] | None = None,
    corrupt_source_notes: Mapping[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Build an immutable, self-verifying Witness-Eval zero-leakage blocklist payload."""
    if not benchmarks_ids and not benchmarks_media_sha256:
        raise ValueError("Cannot build an empty Witness-Eval blocklist")

    # The audit counts and the blocklist must see the same input, including generators.
    benchmarks_ids = {k: tuple(v) for k, v in benchmarks_ids.items()}
    benchmarks_media_sha256 = {k: tuple(v) for k, v in (benchmarks_media_sha256 or {}).items()}
    id_blocklist = SourceIdBlocklist.from_benchmarks(benchmarks_ids)
    source_id_entries = {k: list(v) for k, v in id_blocklist.entries.items()}

    media_merged: dict[str, set[str]] = {}
    for bench, digests in benchmarks_media_sha256.items():
        for dig in digests:
            d = str(dig).strip().lower()
            if len(d) != 64 or any(c not in "0123456789abcdef" for c in d):
                raise ValueError(f"Invalid SHA256 digest for benchmark {bench}: {dig!r}")
            media_merged.setdefault(d, set()).add(str(bench))
    media_sha256_entries = {k: sorted(v) for k, v in sorted(media_merged.items())}

    benchmark_counts = {
        bench: len({normalise_source_id(x) for x in ids if normalise_source_id(x)})
        for bench, ids in sorted(benchmarks_ids.items())
    }
    media_counts = {
        bench: len(set(digests)) for bench, digests in sorted(benchmarks_media_sha256.items())
    }
    core_payload = {
        "source_id_blocklist": source_id_entries,
        "media_sha256_blocklist": media_sha256_entries,
    }
    return {
        "schema_version": BLOCKLIST_SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "total_blocked_source_ids": len(source_id_entries),
        "total_blocked_media_sha256": len(media_sha256_entries),
        "benchmark_source_id_counts": benchmark_counts,
        "benchmark_media_sha256_counts": media_counts,
        "source_manifests_sha256": dict(sorted((source_manifests_sha256 or {}).items())),
        "corrupt_source_notes": dict(sorted((corrupt_source_notes or {}).items())),
        "blocklist_sha256": _canonical_sha256(core_payload),
        **core_payload,
    }


def verify_blocklist_payload(payload: Mapping[str, Any]) -> SourceIdBlocklist:
    """Verify schema and self-binding SHA256 digest of a Witness-Eval blocklist."""
    if payload.get("schema_version") != BLOCKLIST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported blocklist schema_version: {payload.get('schema_version')!r}")
    core = {
        "source_id_blocklist": payload.get("source_id_blocklist"),
        "media_sha256_blocklist": payload.get("media_sha256_blocklist"),
    }
    expected = _canonical_sha256(core)
    if payload.get("blocklist_sha256") != expected:
        raise ValueError(
            f"Blocklist SHA256 mismatch: stored={payload.get('blocklist_sha256')}, "
            f"computed={expected}"
        )
    entries = {
        str(k): tuple(sorted(str(b) for b in v))
        for k, v in sorted(dict(payload["source_id_blocklist"]).items())
    }
    return SourceIdBlocklist(entries=entries)


def write_blocklist(payload: Mapping[str, Any], out_path: Path) -> Path:
    verify_blocklist_payload(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def load_blocklist(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Blocklist JSON must be an object: {path}")
    verify_blocklist_payload(loaded)
    return loaded


def audit_training_pool(
    blocklist_payload: Mapping[str, Any],
    *,
    corpus_name: str,
    candidate_source_ids: Iterable[str],
    candidate_media_sha256: Iterable[str] = (),
    fail_on_overlap: bool = True,
) -> dict[str, Any]:
    """Fail-closed compile-time contamination audit of a candidate training corpus."""
    id_blocklist = verify_blocklist_payload(blocklist_payload)
    media_block: Mapping[str, list[str]] = blocklist_payload["media_sha256_blocklist"]

    norm_candidates = sorted(
        {found for raw in candidate_source_ids if (found := normalise_source_id(raw))}
    )
    by_benchmark: dict[str, list[str]] = {}
    for sid, benches in id_blocklist.entries.items():
        for b in benches:
            by_benchmark.setdefault(b, []).append(sid)

    per_benchmark_reports: dict[str, dict[str, Any]] = {}
    all_colliding_ids: dict[str, list[str]] = {}
    for bench, bench_ids in sorted(by_benchmark.items()):
        rep = overlap(
            benchmark=bench,
            benchmark_ids=bench_ids,
            corpus=corpus_name,
            corpus_ids=norm_candidates,
        )
        per_benchmark_reports[bench] = rep.as_dict()
        for shared_id in rep.shared:
            all_colliding_ids.setdefault(shared_id, []).append(bench)

    colliding_media: dict[str, list[str]] = {}
    norm_media = sorted({str(d).strip().lower() for d in candidate_media_sha256 if str(d).strip()})
    for dig in norm_media:
        if dig in media_block:
            colliding_media[dig] = list(media_block[dig])

    passed = (len(all_colliding_ids) == 0) and (len(colliding_media) == 0)
    audit = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "audited_utc": _utc_now(),
        "corpus": corpus_name,
        "blocklist_sha256": blocklist_payload["blocklist_sha256"],
        "candidate_unique_source_ids": len(norm_candidates),
        "candidate_unique_media_sha256": len(norm_media),
        "colliding_source_id_count": len(all_colliding_ids),
        "colliding_media_sha256_count": len(colliding_media),
        "passed": passed,
        "per_benchmark_id_overlap": per_benchmark_reports,
        "colliding_source_ids": {k: sorted(v) for k, v in sorted(all_colliding_ids.items())},
        "colliding_media_sha256": colliding_media,
    }
    if not passed and fail_on_overlap:
        sample = list(all_colliding_ids.items())[:5]
        raise ContaminationError(
            f"Training pool {corpus_name!r} FAILED zero-leakage audit: "
            f"{len(all_colliding_ids)} colliding source IDs (sample={sample}), "
            f"{len(colliding_media)} colliding media SHA256s."
        )
    return audit


def filter_clean_source_ids(
    blocklist_payload: Mapping[str, Any],
    *,
    corpus_name: str,
    candidate_source_ids: Iterable[str],
) -> tuple[list[str], dict[str, Any]]:
    """Deterministically exclude all blocklisted IDs and re-verify 0 remaining overlap."""
    candidate_source_ids = tuple(candidate_source_ids)
    pre_audit = audit_training_pool(
        blocklist_payload,
        corpus_name=corpus_name,
        candidate_source_ids=candidate_source_ids,
        fail_on_overlap=False,
    )
    blocked = set(pre_audit["colliding_source_ids"])
    clean_ids = sorted(
        {
            found
            for raw in candidate_source_ids
            if (found := normalise_source_id(raw)) and found not in blocked
        }
    )
    post_audit = audit_training_pool(
        blocklist_payload,
        corpus_name=f"{corpus_name}_filtered_clean",
        candidate_source_ids=clean_ids,
        fail_on_overlap=True,
    )
    return clean_ids, {
        "corpus": corpus_name,
        "input_unique_ids": pre_audit["candidate_unique_source_ids"],
        "excluded_blocked_ids": len(blocked),
        "retained_clean_ids": len(clean_ids),
        "pre_filter_audit": pre_audit,
        "post_filter_verified_audit": post_audit,
    }
