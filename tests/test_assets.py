"""Asset integrity and path containment checks without network requests."""

import hashlib
import json
from pathlib import Path

import pytest

from data_tools.fetch_assets import fetch_record, safe_target


def test_omni_lock_includes_speakers_even_for_text_output():
    # Transformers resolves this file in from_pretrained before text generation.
    lock = Path(__file__).resolve().parents[1] / "assets" / "models.lock.json"
    model = json.loads(lock.read_text())["assets"]["qwen_omni_7b"]
    speakers = [entry for entry in model["files"] if entry["path"] == "spk_dict.pt"]
    assert len(speakers) == 1
    prefix = f"https://huggingface.co/{model['repo_id']}/resolve/{model['revision']}"
    assert speakers[0]["url"] == f"{prefix}/spk_dict.pt"
    assert len(bytes.fromhex(speakers[0]["sha256"])) == 32


def test_existing_file_must_match(tmp_path):
    data = b"reference fixture\n"
    (tmp_path / "example.jsonl").write_bytes(data)
    record = {"files": [{"path": "example.jsonl", "sha256": hashlib.sha256(data).hexdigest()}]}
    assert fetch_record(record, tmp_path, verify_only=True)[0]["status"] == "verified"
    (tmp_path / "example.jsonl").write_bytes(data + b"altered")
    with pytest.raises(ValueError, match="checksum"):
        fetch_record(record, tmp_path, verify_only=True)


@pytest.mark.parametrize("path", ["../escape", "/absolute", "nested/../../escape", ""])
def test_unsafe_paths_rejected(tmp_path, path):
    with pytest.raises(ValueError):
        safe_target(tmp_path, path)


def test_symlink_escape_rejected(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic link"):
        safe_target(root, "link/escape")


def test_incomplete_lock_cannot_pass(tmp_path):
    with pytest.raises(ValueError, match="manifest"):
        fetch_record({"files": []}, tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_record({"files": [{"path": "data.jsonl", "sha256": "unknown"}]}, tmp_path)
