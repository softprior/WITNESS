from __future__ import annotations

from datetime import UTC, datetime


def utc() -> str:
    return datetime.now(UTC).isoformat()
