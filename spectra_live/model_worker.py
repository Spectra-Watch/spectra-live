"""Persistent Spectra gate worker.

Loads Spectra-30B-A3B once (merged weights from the Hugging Face Hub by default, or the
LoRA adapter on the Qwen3-Omni base when SPECTRA_ADAPTER is set). Scoring uses the
training-time prompt and encoder (``scorer.py``): lettered options, restricted
option-letter logits, FP32 softmax. No text is generated. With an adapter, the ``qwen``
variant scores the same batch inside ``disable_adapter()`` (the untuned base).

Environment:
  SPECTRA_MODEL    HF repo id or local dir of merged weights (default puneetUMD/Spectra-30B-A3B)
  SPECTRA_BASE_MODEL + SPECTRA_ADAPTER   optional: load the base and apply the LoRA adapter
                   (e.g. Qwen/Qwen3-Omni-30B-A3B-Instruct and puneetUMD/Spectra-30B-A3B:adapter)
"""

import os
import threading
import time
from pathlib import Path

import numpy as np

from .rolling_buffer import RATE, Window
from .schemas import DecisionResult, MonitorSpec
from .scorer import ClipMedia, DecisionInput, Presentation, QwenScorer, resolve

MODEL = os.environ.get("SPECTRA_MODEL", "puneetUMD/Spectra-30B-A3B")
BASE_MODEL = os.environ.get("SPECTRA_BASE_MODEL") or None
ADAPTER = os.environ.get("SPECTRA_ADAPTER") or None
PRESENTATION = Presentation(fps=4.0, max_frames=64, max_pixels=448 * 252)


def resolve_adapter(ref: str) -> Path:
    """``repo:subdir`` (adapter inside a Hub repo), a Hub repo id, or a local directory."""
    if Path(ref).expanduser().exists():
        return Path(ref).expanduser()
    repo, _, sub = ref.partition(":")
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(repo, allow_patterns=[f"{sub}/*"] if sub else None,
                                  token=os.environ.get("HF_TOKEN")))  # fmt: skip
    return root / sub if sub else root


def model_paths() -> tuple[Path, Path | None]:
    """Download (once) and return (weights dir, adapter dir or None)."""
    if BASE_MODEL and ADAPTER:
        return resolve(BASE_MODEL), resolve_adapter(ADAPTER)
    return resolve(MODEL, ignore=["adapter/*"]), None


def decision_input(spec: MonitorSpec) -> DecisionInput:
    return DecisionInput(
        question=spec.question,
        context=spec.context or None,
        candidates=[o.label for o in spec.options],
    )


class GateWorker:
    def __init__(self, device: str = "cuda:0", presentation: Presentation = PRESENTATION,
                 use_audio: bool = True, use_video: bool = True):  # fmt: skip
        import torch

        t0 = time.perf_counter()
        weights, adapter = model_paths()
        self.scorer = QwenScorer(weights, device_map=device)
        self.base_revision = self.scorer.revision
        self.adapter = adapter
        if adapter is not None:
            from peft import PeftModel

            self.scorer.model = PeftModel.from_pretrained(self.scorer.model, adapter).eval()
            self.revisions = {"spectra": f"{self.base_revision}+lora:{ADAPTER}", "qwen": self.base_revision}
        else:
            self.revisions = {"spectra": f"{MODEL}@{self.base_revision.rsplit(':', 1)[-1]}", "qwen": None}
        self.presentation = presentation
        self.use_audio = use_audio
        self.use_video = use_video
        self.lock = threading.Lock()
        self.torch = torch
        self.load_s = time.perf_counter() - t0
        self.device = device

    def media(self, w: Window) -> list[ClipMedia]:
        audio = None
        if self.use_audio:
            n = int(RATE * (w.end_ms - w.start_ms) / 1000)
            audio = w.audio if w.audio is not None and len(w.audio) else np.zeros(n, np.float32)
        frames = w.frames
        if not self.use_video and frames is not None:
            frames = np.zeros_like(frames)  # same token budget, no visual information
        return [ClipMedia(frames, w.grid_ms, audio)]

    def score(self, w: Window, spec: MonitorSpec, tick_id: int,
              variants=("spectra", "qwen")) -> dict[str, DecisionResult]:  # fmt: skip
        torch = self.torch
        ids = [o.id for o in spec.options]
        out = {}
        enq = time.perf_counter()
        with self.lock:
            t0 = time.perf_counter()
            batch = self.scorer.encode(decision_input(spec), self.media(w), self.presentation)
            pre_ms = (time.perf_counter() - t0) * 1000
            for v in variants:
                t1 = time.perf_counter()
                try:
                    with torch.inference_mode():
                        if v == "qwen" and self.adapter is None:
                            raise ValueError("the base-model variant needs SPECTRA_BASE_MODEL + SPECTRA_ADAPTER")
                        if v == "qwen":
                            with self.scorer.model.disable_adapter():
                                logits = self.scorer.option_logits(batch, len(ids))[0]
                        else:
                            logits = self.scorer.option_logits(batch, len(ids))[0]
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    probs = torch.softmax(logits.float(), 0).cpu().numpy().astype(np.float64)
                    if not np.isfinite(probs).all():
                        raise ValueError("non-finite probabilities")
                    probs = (probs / probs.sum()).tolist()
                    out[v] = DecisionResult(
                        tick_id=tick_id, media_end_ms=w.end_ms, option_ids=ids,
                        probabilities=probs, argmax_id=ids[int(np.argmax(probs))],
                        preprocessing_ms=pre_ms, queue_ms=(t0 - enq) * 1000,
                        inference_ms=(time.perf_counter() - t1) * 1000,
                        completed_wall_ms=time.time() * 1000,
                        model_revision=self.revisions[v],
                    )  # fmt: skip
                except Exception as exc:  # noqa: BLE001 - recorded, never hidden
                    if "out of memory" in str(exc).lower():
                        torch.cuda.empty_cache()
                    out[v] = DecisionResult(
                        tick_id=tick_id, media_end_ms=w.end_ms, option_ids=ids,
                        probabilities=None, argmax_id=None, preprocessing_ms=pre_ms,
                        error=f"{type(exc).__name__}: {str(exc)[:200]}",
                        model_revision=self.revisions[v] or "none",
                    )  # fmt: skip
        return out
