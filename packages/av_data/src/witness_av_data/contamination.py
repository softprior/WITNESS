from __future__ import annotations
import json
import re
from pathlib import Path
from collections.abc import Mapping, Iterable
from dataclasses import dataclass

_ID_CHARS = r"[A-Za-z0-9_-]{11}"

_DECORATED_ID = re.compile(rf"^(?P<base>{_ID_CHARS})(?:[_-]\d+)*$")

_MEDIA_SUFFIXES = frozenset(
    {".mp4", ".mkv", ".webm", ".avi", ".mov", ".wav", ".flac", ".mp3", ".m4a", ".json", ".txt"}
)


def normalise_source_id(raw: str | None) -> str | None:
    """Reduce a filename, path, or raw id to the identifier corpora agree on.

    Returns ``None`` only for empty input. An id that does not look like a decorated
    YouTube id is returned as its bare stem rather than dropped, so that corpora
    using their own opaque ids still compare exactly.
    """

    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    stem = Path(text).name
    while (suffix := Path(stem).suffix.lower()) and suffix in _MEDIA_SUFFIXES:
        stem = Path(stem).stem
    if not stem:
        return None
    matched = _DECORATED_ID.match(stem)
    return matched.group("base") if matched else stem


def normalised_ids(raws: Iterable[str | None]) -> set[str]:
    return {found for raw in raws if (found := normalise_source_id(raw))}


@dataclass(frozen=True)
class OverlapReport:
    """What a training corpus shares with an evaluation benchmark, by id."""

    benchmark: str
    corpus: str
    benchmark_ids: int
    corpus_ids: int
    shared: tuple[str, ...]

    @property
    def fraction_of_benchmark(self) -> float:
        return len(self.shared) / self.benchmark_ids if self.benchmark_ids else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "benchmark": self.benchmark,
            "corpus": self.corpus,
            "benchmark_ids": self.benchmark_ids,
            "corpus_ids": self.corpus_ids,
            "shared_count": len(self.shared),
            "fraction_of_benchmark": round(self.fraction_of_benchmark, 6),
            "shared": list(self.shared),
        }


def overlap(
    *,
    benchmark: str,
    benchmark_ids: Iterable[str],
    corpus: str,
    corpus_ids: Iterable[str],
) -> OverlapReport:
    left = normalised_ids(benchmark_ids)
    right = normalised_ids(corpus_ids)
    return OverlapReport(
        benchmark=benchmark,
        corpus=corpus,
        benchmark_ids=len(left),
        corpus_ids=len(right),
        shared=tuple(sorted(left & right)),
    )


@dataclass(frozen=True)
class SourceIdBlocklist:
    """Source video ids that appear in an evaluation benchmark.

    Keeps the benchmark names alongside each id so that a rejection can say which
    benchmark it protects, which is the difference between an actionable exclusion
    report and an unexplained drop.
    """

    entries: Mapping[str, tuple[str, ...]]

    @classmethod
    def from_benchmarks(cls, benchmarks: Mapping[str, Iterable[str]]) -> SourceIdBlocklist:
        merged: dict[str, set[str]] = {}
        for benchmark, ids in benchmarks.items():
            for found in normalised_ids(ids):
                merged.setdefault(found, set()).add(benchmark)
        return cls({key: tuple(sorted(value)) for key, value in sorted(merged.items())})

    @classmethod
    def from_json(cls, path: Path) -> SourceIdBlocklist:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"blocklist must be an object of id -> benchmarks: {path}")
        return cls(
            {
                str(key): tuple(sorted(str(name) for name in value))
                for key, value in sorted(loaded.items())
            }
        )

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {key: list(value) for key, value in self.entries.items()}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def __len__(self) -> int:
        return len(self.entries)

    def blocking(self, raw: str | None) -> tuple[str, ...]:
        """The benchmarks that claim this id, empty if none do."""

        found = normalise_source_id(raw)
        return self.entries.get(found, ()) if found else ()
