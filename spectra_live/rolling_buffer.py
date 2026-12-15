"""Causal audio/video reader and rolling windows.

``CausalAVReader.window(t_ms)`` returns the observation for evidence cutoff t:
frames on the grid ``start + k/fps`` for grid times strictly before t (each grid time
takes the latest decoded frame with PTS <= grid time, the same rule as the
OmniDecisionBench training loader) and mono 16 kHz audio samples
in [start, t). ``start = max(origin, t - window)``. Decoding only moves forward;
frames/samples beyond the cutoff may be decoded into a private lookahead slot but are
never returned. Stream times are normalized to the container start time; leading
audio offsets are filled with silence. A seek (cutoff earlier than the last one, or a
jump) reopens the decoders.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RATE = 16000


@dataclass
class Window:
    start_ms: int
    end_ms: int
    frames: np.ndarray | None  # (n, h, w, 3) uint8, already resized
    frame_pts_ms: list[int]  # actual source PTS of each selected frame
    grid_ms: list[int]  # grid times the frames represent
    audio: np.ndarray | None  # float32 mono 16 kHz
    audio_start_ms: int = 0
    audio_end_ms: int = 0
    stats: dict = field(default_factory=dict)


def resize_shape(h: int, w: int, max_pixels: int, multiple: int = 28) -> tuple[int, int]:
    """Same arithmetic as the training-time resize (scorer.py)."""
    scale = min(1.0, (max_pixels / (h * w)) ** 0.5)
    nh = max(multiple, int(h * scale) // multiple * multiple)
    nw = max(multiple, int(w * scale) // multiple * multiple)
    return nh, nw


class _Video:
    def __init__(self, path: Path, fps: float, max_pixels: int, origin_s: float):
        import av

        self.c = av.open(str(path))
        self.s = self.c.streams.video[0]
        self.s.thread_type = "AUTO"
        self.it = self.c.decode(self.s)
        self.tb = float(self.s.time_base)
        self.origin = origin_s
        self.fps = fps
        h, w = self.s.codec_context.height, self.s.codec_context.width
        self.shape = resize_shape(h, w, max_pixels)
        self.prev = None  # (pts_ms, frame) latest decoded frame with pts <= last grid
        self.ahead = None  # one decoded frame beyond the last requested grid time
        self.eof = False
        self.next_grid = 0  # grid index
        self.buf = deque()  # (grid_ms, pts_ms, rgb)

    def _rgb(self, frame):
        from PIL import Image

        img = frame.to_image()
        nh, nw = self.shape
        if img.size != (nw, nh):
            img = img.resize((nw, nh), Image.BICUBIC)
        return np.asarray(img)

    def _pts_ms(self, frame) -> float:
        t = frame.pts if frame.pts is not None else frame.dts
        return (float(t) * self.tb - self.origin) * 1000.0

    def advance(self, cutoff_ms: int, keep_ms: int):
        step = 1000.0 / self.fps
        while True:
            g = self.next_grid * step
            if g >= cutoff_ms:
                break
            # decode until we hold the latest frame with pts <= g
            while not self.eof:
                if self.ahead is None:
                    try:
                        f = next(self.it)
                    except StopIteration:
                        self.eof = True
                        break
                    self.ahead = (self._pts_ms(f), f)
                if self.ahead[0] <= g + 1e-6:
                    self.prev, self.ahead = self.ahead, None
                else:
                    break
            if self.prev is not None:
                self.buf.append((int(round(g)), int(round(self.prev[0])), self._rgb(self.prev[1])))
            self.next_grid += 1
        while self.buf and self.buf[0][0] < cutoff_ms - keep_ms:
            self.buf.popleft()

    def close(self):
        self.c.close()


class _Audio:
    """Native-rate mono buffer; each window is cut at the cutoff and only then
    resampled to 16 kHz with a fresh, flushed resampler, so interpolation filters
    never see samples after the cutoff."""

    def __init__(self, path: Path, origin_s: float):
        import av

        self.c = av.open(str(path))
        self.s = self.c.streams.audio[0]
        self.it = self.c.decode(self.s)
        self.rate = self.s.codec_context.sample_rate
        # channel downmix only (no rate change => no look-ahead filter)
        self.mix = av.AudioResampler(format="flt", layout="mono", rate=self.rate)
        self.origin = origin_s
        self.chunks: deque = deque()
        self.base = 0  # absolute native sample index of chunks[0][0]
        self.total = 0
        self.started = False
        self.eof = False

    def _push(self, arr):
        self.chunks.append(arr.astype(np.float32, copy=False))
        self.total += len(arr)

    def advance(self, cutoff_ms: int, keep_ms: int):
        need = int(self.rate * cutoff_ms / 1000)
        while self.total < need and not self.eof:
            try:
                f = next(self.it)
            except StopIteration:
                self.eof = True
                for out in self.mix.resample(None):
                    self._push(out.to_ndarray().reshape(-1))
                break
            if not self.started:
                self.started = True
                off = 0.0 if f.pts is None else float(f.pts * f.time_base) - self.origin
                pad = max(0, int(round(off * self.rate)))
                if pad:
                    self._push(np.zeros(pad, np.float32))
            for out in self.mix.resample(f):
                self._push(out.to_ndarray().reshape(-1))
        drop_before = int(self.rate * max(0, cutoff_ms - keep_ms) / 1000)
        while self.chunks and self.base + len(self.chunks[0]) <= drop_before:
            self.base += len(self.chunks.popleft())

    def window(self, start_ms: int, end_ms: int) -> np.ndarray:
        import av

        a = int(self.rate * start_ms / 1000)
        b = int(self.rate * end_ms / 1000)
        native = np.zeros(max(0, b - a), np.float32)  # silence where nothing decoded
        if self.chunks:
            buf = np.concatenate(self.chunks)
            lo, hi = max(a, self.base), min(b, self.total)
            if hi > lo:
                native[lo - a : hi - a] = buf[lo - self.base : hi - self.base]
        want = int(RATE * end_ms / 1000) - int(RATE * start_ms / 1000)
        if self.rate == RATE or not len(native):
            out = native
        else:
            frame = av.AudioFrame.from_ndarray(native[None, :], format="flt", layout="mono")
            frame.sample_rate = self.rate
            rs = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            parts = [o.to_ndarray().reshape(-1) for o in rs.resample(frame)]
            parts += [o.to_ndarray().reshape(-1) for o in rs.resample(None)]
            out = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        if len(out) < want:
            out = np.concatenate([out, np.zeros(want - len(out), np.float32)])
        return out[:want].astype(np.float32)

    def close(self):
        self.c.close()


class CausalAVReader:
    def __init__(self, path: Path, *, window_ms: int = 8000, fps: float = 4.0,
                 max_pixels: int = 448 * 252, audio: bool = True, video: bool = True,
                 audio_path: Path | None = None):  # fmt: skip
        import av

        self.path = Path(path)
        self.audio_path = Path(audio_path) if audio_path else self.path
        self.window_ms, self.fps, self.max_pixels = window_ms, fps, max_pixels
        self.use_audio, self.use_video = audio, video
        with av.open(str(self.path)) as c:
            self.origin_s = (c.start_time or 0) / 1e6
            self.duration_ms = int(c.duration / 1000) if c.duration else None
            self.has_video = bool(c.streams.video)
        with av.open(str(self.audio_path)) as c:
            self.has_audio = bool(c.streams.audio)
            self.audio_origin_s = (c.start_time or 0) / 1e6
        self.last_cutoff = -1
        self._open()

    def _open(self):
        self.v = (_Video(self.path, self.fps, self.max_pixels, self.origin_s)
                  if self.use_video and self.has_video else None)  # fmt: skip
        self.a = (_Audio(self.audio_path, self.audio_origin_s)
                  if self.use_audio and self.has_audio else None)  # fmt: skip
        self.last_cutoff = -1

    def reset(self):
        self.close()
        self._open()

    def window(self, cutoff_ms: int) -> Window:
        if cutoff_ms < self.last_cutoff:
            self.reset()  # seek backwards: never reuse state decoded past the cutoff
        self.last_cutoff = cutoff_ms
        start = max(0, cutoff_ms - self.window_ms)
        keep = self.window_ms + 1000
        frames, pts, grid = None, [], []
        if self.v is not None:
            self.v.advance(cutoff_ms, keep)
            sel = [b for b in self.v.buf if start <= b[0] < cutoff_ms]
            if sel:
                grid = [b[0] for b in sel]
                pts = [b[1] for b in sel]
                frames = np.stack([b[2] for b in sel])
        audio = None
        if self.a is not None:
            self.a.advance(cutoff_ms, keep)
            audio = self.a.window(start, cutoff_ms)
        assert all(p <= g for p, g in zip(pts, grid)) and all(g < cutoff_ms for g in grid)
        return Window(
            start_ms=start, end_ms=cutoff_ms, frames=frames, frame_pts_ms=pts,
            grid_ms=grid, audio=audio, audio_start_ms=start,
            audio_end_ms=start + (0 if audio is None else int(len(audio) * 1000 / RATE)),
            stats={"frames": 0 if frames is None else len(frames),
                   "audio_s": 0.0 if audio is None else len(audio) / RATE},
        )  # fmt: skip

    def close(self):
        for x in (getattr(self, "v", None), getattr(self, "a", None)):
            if x is not None:
                x.close()


def tick_times(duration_ms: int, start_ms: int = 0, stride_ms: int = 2000) -> list[int]:
    """Evidence cutoffs: start+stride, start+2*stride, ..., plus a final partial tick."""
    ticks = list(range(start_ms + stride_ms, duration_ms + 1, stride_ms))
    if not ticks or ticks[-1] < duration_ms:
        ticks.append(duration_ms)
    return ticks
