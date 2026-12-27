"""Download or verify named assets from an immutable SHA-256 lock file."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.parse
import urllib.request


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_target(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Asset paths must be nonempty relative paths without parent traversal")
    target = root / path
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Asset path escapes the destination through a symbolic link")
    return target


def fetch_record(record: dict, root: Path, *, verify_only: bool = False) -> list[dict]:
    files = record.get("files", [])
    if not files:
        raise ValueError(
            "This asset has no verified file manifest yet; obtain the specified source first"
        )
    # Validate all entries before creating or downloading anything.
    for entry in files:
        safe_target(root, entry["path"])
        if not re.fullmatch(r"[a-f0-9]{64}", entry.get("sha256", "")):
            raise ValueError("Every asset file requires a full SHA-256 digest")
        if entry.get("url") and urllib.parse.urlparse(entry["url"]).scheme != "https":
            raise ValueError("Downloads require an HTTPS URL")
    report = []
    for entry in files:
        target = safe_target(root, entry["path"])
        if target.is_file() and sha256(target) == entry["sha256"]:
            report.append({"path": entry["path"], "status": "verified"})
            continue
        if verify_only or not entry.get("url"):
            raise ValueError(f"Missing or checksum-mismatched asset: {entry['path']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".download-", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as destination:
                with urllib.request.urlopen(entry["url"], timeout=60) as response:
                    if urllib.parse.urlparse(response.url).scheme != "https":
                        raise ValueError("Download redirected away from HTTPS")
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        destination.write(block)
            if sha256(Path(temporary)) != entry["sha256"]:
                raise ValueError(f"Downloaded checksum mismatch: {entry['path']}")
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
        report.append({"path": entry["path"], "status": "downloaded_and_verified"})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    if args.asset not in lock["assets"]:
        parser.error(f"Unknown asset. Available: {', '.join(lock['assets'])}")
    result = fetch_record(lock["assets"][args.asset], args.root, verify_only=args.verify_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
