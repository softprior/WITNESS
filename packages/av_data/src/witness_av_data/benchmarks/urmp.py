from __future__ import annotations
from typing import Any
from pathlib import Path
from ..prompt import SYSTEM_PROMPT

VIDEO_FPS = 1.0

VIDEO_MAX_PIXELS = 65536


def format_witness_bench_prompt(item: dict[str, Any]) -> str:
    opts = item["options"]
    letters = [str(lt) for lt, _ in opts]
    opt_lines = "\n".join(f"{lt}. {txt}" for lt, txt in opts)
    return (
        f"Question: {item['question']}\n"
        f"Options:\n{opt_lines}\n"
        f"Answer with ONLY the single option letter ({'/'.join(letters)})."
    )


def build_witness_bench_conversation(
    item: dict[str, Any], *, bench_root: Path
) -> list[dict[str, Any]]:
    v_path = str((bench_root / item["video_rel"]).resolve())
    a_path = str((bench_root / item["audio_rel"]).resolve())
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": v_path,
                    "fps": VIDEO_FPS,
                    "min_pixels": min(3136, VIDEO_MAX_PIXELS),
                    "max_pixels": VIDEO_MAX_PIXELS,
                },
                {"type": "audio", "audio": a_path},
                {"type": "text", "text": format_witness_bench_prompt(item)},
            ],
        },
    ]
