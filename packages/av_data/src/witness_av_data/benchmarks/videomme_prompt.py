from __future__ import annotations
from typing import Any
from ..prompt import SYSTEM_PROMPT


def build_videomme_conversation(
    item: dict[str, Any], *, video_fps: float = 1.0, video_max_pixels: int = 65536
) -> list[dict[str, Any]]:
    prompt = (
        f"{item['question']}\n\n"
        "Respond with ONLY the single capital letter representing your choice (A, B, C, or D). "
        "Do not generate any other text."
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": item["video_path"],
                    "fps": float(video_fps),
                    "min_pixels": min(3136, int(video_max_pixels)),
                    "max_pixels": int(video_max_pixels),
                },
                {"type": "audio", "audio": item["audio_path"]},
                {"type": "text", "text": prompt},
            ],
        },
    ]
