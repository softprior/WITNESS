from __future__ import annotations
from typing import Any
import os
from witness_av_data.prompt import SYSTEM_PROMPT


def _build_train_inputs(
    processor: Any,
    video_path: str,
    audio_path: str,
    question: str,
    answer: str,
    *,
    video_fps: float = 1.0,
    video_max_pixels: int = 65536,
) -> tuple[dict[str, Any], Any] | None:
    """Prepare one (video, audio, question, answer) sample with prompt tokens masked -100."""
    from qwen_omni_utils import process_mm_info

    user_conv = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "fps": float(video_fps),
                    "min_pixels": min(3136, int(video_max_pixels)),
                    "max_pixels": int(video_max_pixels),
                },
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": question},
            ],
        },
    ]
    full_conv = [
        *user_conv,
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]
    prompt_text = processor.apply_chat_template(
        user_conv, add_generation_prompt=True, tokenize=False
    )
    full_text = processor.apply_chat_template(
        full_conv, add_generation_prompt=False, tokenize=False
    )
    audios, images, videos = process_mm_info(user_conv, use_audio_in_video=False)
    p_in = processor(
        text=prompt_text,
        audio=audios if (audios is not None and len(audios) > 0) else None,
        images=images if (images is not None and len(images) > 0) else None,
        videos=videos if (videos is not None and len(videos) > 0) else None,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    f_in = processor(
        text=full_text,
        audio=audios if (audios is not None and len(audios) > 0) else None,
        images=images if (images is not None and len(images) > 0) else None,
        videos=videos if (videos is not None and len(videos) > 0) else None,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    p_len = int(p_in["input_ids"].shape[-1])
    f_len = int(f_in["input_ids"].shape[-1])
    if f_len <= p_len or f_len > 32768:
        return None
    labels = f_in["input_ids"].clone()
    labels[:, :p_len] = -100
    return dict(f_in), labels


def _identity_collate(batch: list[Any]) -> Any:
    return batch[0]


def _init_decode_worker(base_model_dir: str) -> None:
    """Load lightweight Qwen2.5-Omni processor once per spawned CPU decode worker."""
    global _WORKER_PROCESSOR
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "torchvision")
    os.environ["OMP_NUM_THREADS"] = "1"
    from transformers import Qwen2_5OmniProcessor

    _WORKER_PROCESSOR = Qwen2_5OmniProcessor.from_pretrained(base_model_dir, local_files_only=True)


def _init_decode_worker_fn(base_model_dir: str, _worker_id: int) -> None:
    _init_decode_worker(base_model_dir)


_WORKER_PROCESSOR: Any = None


class AVItemDecodeDataset:
    """Async CPU multi-worker dataset decoding scheduled AV families & global positives."""

    def __init__(self, items: list[dict[str, Any]], *, inline_processor: Any = None) -> None:
        self.items = items
        self.inline_processor = inline_processor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        spec = self.items[index]
        proc = self.inline_processor if self.inline_processor is not None else _WORKER_PROCESSOR
        if proc is None:
            raise RuntimeError("AV decode worker processor was not initialized")
        if spec["kind"] == "global":
            g = spec["data"]
            prep = _build_train_inputs(
                proc,
                g["video"],
                g["audio"],
                g["question"],
                g["answer"],
                video_fps=float(g["video_fps"]),
                video_max_pixels=int(g["video_max_pixels"]),
            )
            if prep is None:
                raise RuntimeError(f"Failed/overlong AV global decode: {g['row_id']}")
            return {"kind": "global", "format_type": g["format_type"], "prepared": prep}

        fam = spec["data"]
        views_prep: dict[str, Any] = {}
        for vname in ("local_positive", "displaced_window", "positive", "muted_audio_full_video"):
            v = fam["views"][vname]
            prep = _build_train_inputs(
                proc,
                v["video"],
                v["audio"],
                fam["question"],
                v["target"],
                video_fps=float(fam["video_fps"]),
                video_max_pixels=int(fam["video_max_pixels"]),
            )
            if prep is None:
                raise RuntimeError(f"Failed/overlong AV view decode: {fam['family_id']}/{vname}")
            views_prep[vname] = prep
        return {
            "kind": "family",
            "family_id": fam["family_id"],
            "format_type": fam["format_type"],
            "views": views_prep,
        }
