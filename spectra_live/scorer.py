"""Spectra option scorer (Qwen3-Omni Thinker).

Same prompt, media encoding and option-letter scoring as the training/evaluation code of
OmniDecisionBench: a system prompt, the clip (video frames + 16 kHz audio), the question
with lettered options, and a softmax over the option-letter logits at the first assistant
position. One forward pass per decision; no text is generated.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
SYSTEM = (
    "You are an audiovisual decision model. You observe the provided media and choose "
    "the single best option for the question."
)


@dataclass(frozen=True)
class Presentation:
    fps: float = 4.0
    max_frames: int = 64
    max_pixels: int = 448 * 252


@dataclass
class DecisionInput:
    question: str
    context: str | None
    candidates: list[str]


@dataclass
class ClipMedia:
    frames: np.ndarray | None
    frame_times_ms: list[int]
    audio: np.ndarray | None


def prompt_text(inp: DecisionInput) -> str:
    if len(inp.candidates) > len(LETTERS):
        raise ValueError("too many options")
    lines = []
    if inp.context:
        lines.append(f"Context: {inp.context}")
    lines.append(f"Question: {inp.question}")
    lines.append("Options:")
    lines += [f"{LETTERS[i]}. {c}" for i, c in enumerate(inp.candidates)]
    lines.append("Answer with the letter of the correct option.")
    return "\n".join(lines)


def resolve(model: str, ignore: list[str] | None = None) -> Path:
    """Local directory as is; otherwise a Hugging Face Hub repo id (downloaded once, cached)."""
    p = Path(model).expanduser()
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, ignore_patterns=ignore, token=os.environ.get("HF_TOKEN")))


class QwenScorer:
    def __init__(self, path: Path, *, device_map="cuda:0", dtype="bfloat16"):
        import torch
        import transformers as tf

        self.path = Path(path)
        self.processor = tf.Qwen3OmniMoeProcessor.from_pretrained(self.path)
        self.tokenizer = self.processor.tokenizer
        self.model = tf.Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
            self.path, dtype=getattr(torch, dtype), device_map=device_map, attn_implementation="sdpa"
        ).eval()
        self.device = next(self.model.parameters()).device
        self.letter_ids = []
        for letter in LETTERS:
            ids = self.tokenizer.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"option marker {letter} is not a single token")
            self.letter_ids.append(ids[0])
        self.revision = self._revision()

    def _revision(self) -> str:
        config = json.loads((self.path / "config.json").read_text())
        index = self.path / "model.safetensors.index.json"
        digest = hashlib.sha256(index.read_bytes()).hexdigest()[:12] if index.exists() else "na"
        return f"qwen3-omni:{config.get('_name_or_path') or self.path.name}:{digest}"

    def encode(self, inp: DecisionInput, media: list[ClipMedia], presentation: Presentation):
        content, videos, audios = [], [], []
        multi = len(media) > 1
        for i, m in enumerate(media):
            if multi:
                content.append({"type": "text", "text": f"Clip {i + 1}:"})
            if m.frames is not None:
                content.append({"type": "video"})
                frames = m.frames
                if len(frames) % 2:  # temporal patch size 2: repeat the last frame
                    frames = np.concatenate([frames, frames[-1:]])
                videos.append(frames)
            if m.audio is not None:
                content.append({"type": "audio"})
                audios.append(m.audio)
        content.append({"type": "text", "text": prompt_text(inp)})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
        ]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        kwargs = {"text": [text], "return_tensors": "pt", "padding": True}
        if videos:
            kwargs["videos"] = videos
            kwargs["videos_kwargs"] = {"fps": float(presentation.fps), "do_sample_frames": False}
        if audios:
            kwargs["audio"] = audios
        return self.processor(**kwargs)

    def option_logits(self, batch, k: int):
        out = self.model(**batch.to(self.device))
        return out.logits[:, -1, self.letter_ids[:k]].float()
