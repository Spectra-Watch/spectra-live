"""Spectra-Live API: upload a video, compile an instruction, run the Spectra gate live.

    spectra-live serve            # or: uvicorn spectra_live.api:app --port 8000

Every probability, notification and cost shown in the UI comes from events emitted here.
Spectra (the local gate) runs on this machine's GPU. Gemini is called only to compile the
instruction into a monitor spec and, when the user enables it with consent, to verify
evidence clips. The Gemini key is read from GEMINI_API_KEY.

Environment (see .env.example):
  SPECTRA_HOME          data dir for uploads, run state, caches, usage ledger (default ~/.cache/spectra-live)
  SW_GATE_DEVICE        device map for the gate: cuda:0 (default), auto (spread over all GPUs), ...
  SW_GATE_PRELOAD       1 to load the gate at startup (the CLI sets this unless --no-preload)
  SW_APP_MAX_SPEND_USD  hard cap for Gemini compiler/verifier calls per data dir (default 5)
  SW_MAX_UPLOAD_MB / SW_MAX_DURATION_S / SW_UPLOAD_TTL_H  (500 / 1200 / 24)
  SW_DEMOS              optional JSON manifest of preset clips (advanced; paths relative to it)
"""

import asyncio
import csv
import io
import json
import os
import re
import secrets
import shutil
import statistics
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
)
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, ValidationError
from starlette.websockets import WebSocketDisconnect

from .schemas import DecisionResult, MonitorSpec
from .trigger_policy import PolicyConfig

APP_DIR = Path(os.environ.get("SPECTRA_HOME", Path.home() / ".cache/spectra-live")).expanduser()
PKG = Path(__file__).resolve().parent
DEMOS = Path(os.environ["SW_DEMOS"]).expanduser() if os.environ.get("SW_DEMOS") else None
GATE_MODE = os.environ.get("SW_GATE_MODE", "auto")
GATE_DEVICE = os.environ.get("SW_GATE_DEVICE", "cuda:0")
MAX_UPLOAD = int(float(os.environ.get("SW_MAX_UPLOAD_MB", 500)) * 2**20)
MAX_DURATION_S = float(os.environ.get("SW_MAX_DURATION_S", 1200))
UPLOAD_TTL_S = float(os.environ.get("SW_UPLOAD_TTL_H", 24)) * 3600
APP_SPEND = float(os.environ.get("SW_APP_MAX_SPEND_USD", 5))
ALLOWED_EXT = {".mp4": "mp4", ".m4v": "mp4", ".mov": "mov", ".webm": "webm"}
ALLOWED_FORMATS = {"mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"}
SESSION_COOKIE = "sw_session"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


# ------------------------------------------------------------------ shared services
class Services:
    def __init__(self):
        self.lock = threading.Lock()
        self.worker = None
        self.worker_error: str | None = None
        self.worker_loading = False
        self._tracker = self._reasoner = self._compiler = None
        self.executor = ThreadPoolExecutor(4, thread_name_prefix="reasoner")

    def tracker(self):
        from .usage_tracker import UsageTracker

        with self.lock:
            if self._tracker is None:
                self._tracker = UsageTracker(APP_DIR / "usage", APP_SPEND)
            return self._tracker

    def reasoner(self):
        from .delegate import Reasoner

        tr = self.tracker()
        with self.lock:
            if self._reasoner is None:
                self._reasoner = Reasoner(tr, APP_DIR / "cache/reasoner")
            return self._reasoner

    def compiler(self):
        from .compiler import Compiler

        tr = self.tracker()
        with self.lock:
            if self._compiler is None:
                self._compiler = Compiler(tr, APP_DIR / "cache/compiler")
            return self._compiler

    def load_worker(self):
        with self.lock:
            if self.worker is not None or self.worker_loading or GATE_MODE == "recorded":
                return
            self.worker_loading = True
        try:
            from .model_worker import GateWorker

            w = GateWorker(GATE_DEVICE)
            with self.lock:
                self.worker = w
        except Exception as exc:  # noqa: BLE001 - surfaced by /health
            self.worker_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            self.worker_loading = False

    def gate_status(self) -> dict:
        return {"mode": GATE_MODE, "live_loaded": self.worker is not None, "loading": self.worker_loading,
                "error": self.worker_error, "device": GATE_DEVICE,
                "revision": self.worker.revisions["spectra"] if self.worker else None}  # fmt: skip


SVC = Services()


def demos() -> list[dict]:
    return json.loads(DEMOS.read_text()) if DEMOS and DEMOS.exists() else []


def demo(demo_id: str) -> dict:
    for d in demos():
        if d["id"] == demo_id:
            return d
    raise HTTPException(404, "unknown demo")


def demo_media(d: dict) -> Path:
    return DEMOS.parent / d["media"]


# ------------------------------------------------------------------ sessions & uploads
def session(request: Request) -> str:
    sid = request.cookies.get(SESSION_COOKIE)
    if not sid or not re.fullmatch(r"[A-Za-z0-9_\-]{20,64}", sid):
        raise HTTPException(401, "no session; call POST /session first")
    return sid


def upload_dir(sid: str) -> Path:
    return APP_DIR / "uploads" / sid


def upload_meta(sid: str, upload_id: str) -> dict:
    if not re.fullmatch(r"[a-f0-9]{32}", upload_id):
        raise HTTPException(404, "unknown upload")
    p = upload_dir(sid) / f"{upload_id}.json"
    if not p.exists():
        raise HTTPException(404, "unknown upload")
    return json.loads(p.read_text())


def probe(path: Path) -> dict:
    import av

    try:
        with av.open(str(path)) as c:
            fmt = c.format.name
            if not c.streams.video:
                raise ValueError("no video stream")
            dur = (c.duration or 0) / 1e6
            v = c.streams.video[0]
            return {"format": fmt, "duration_s": dur, "has_audio": bool(c.streams.audio),
                    "video_codec": v.codec_context.name, "width": v.codec_context.width,
                    "height": v.codec_context.height}  # fmt: skip
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(415, f"file could not be decoded as a supported video: {str(exc)[:160]}") from exc


def sweep_uploads():
    root = APP_DIR / "uploads"
    if not root.exists():
        return
    now = time.time()
    for meta in root.glob("*/*.json"):
        try:
            m = json.loads(meta.read_text())
        except Exception:  # noqa: BLE001
            continue
        if now > m.get("expires_at", 0):
            delete_upload(meta.parent.name, m["upload_id"])


def delete_upload(sid: str, upload_id: str):
    for r in list(RUNS.values()):
        if r.session == sid and r.source.get("kind") == "upload" and r.source.get("id") == upload_id:
            r.control({"action": "stop"})
    for p in upload_dir(sid).glob(f"{upload_id}*"):
        p.unlink(missing_ok=True)


# ------------------------------------------------------------------ runs
class RecordedGate:
    """Cached Spectra decisions from the benchmark trace of the same (demo, spec)."""

    def __init__(self, path: Path, spec: MonitorSpec):
        lines = path.read_text().splitlines()
        self.header = json.loads(lines[0])
        if self.header["spec_hash"] != spec.spec_hash():
            raise ValueError("recorded trace was produced for a different spec")
        self.rows = {r["t"]: r for r in map(json.loads, lines[1:])}
        self.revision = self.header["revisions"]["spectra"]

    def score(self, t_ms: int, tick: int, ids: list[str]) -> DecisionResult:
        r = self.rows.get(t_ms)
        if r is None or "spectra" not in r:
            return DecisionResult(tick_id=tick, media_end_ms=t_ms, option_ids=ids, probabilities=None,
                                  argmax_id=None, error=(r or {}).get("error", "no recorded decision"),
                                  model_revision=self.revision)  # fmt: skip
        return DecisionResult.model_validate(r["spectra"])


class Run:
    def __init__(self, run_id, sid, spec: MonitorSpec, media: Path, source: dict, gate: str,
                 recorded: RecordedGate | None, threshold: float, delegate: bool, speed: float,
                 start_ms: int, duration_ms: int, loop: asyncio.AbstractEventLoop):  # fmt: skip
        self.id, self.session, self.spec, self.media, self.source = run_id, sid, spec, media, source
        self.gate, self.recorded = gate, recorded
        self.threshold, self.delegate, self.speed = threshold, delegate, speed
        self.start_ms, self.duration_ms = start_ms, duration_ms
        self.loop = loop
        self.events: list[dict] = []
        self.subscribers: set[asyncio.Queue] = set()
        self.ctl: list[dict] = []
        self.ctl_lock = threading.Lock()
        self.status = "ready"
        self.position_ms = start_ms
        self.seq = 0
        self.created = time.time()
        self.engine = None
        self.epoch = 0
        self.gpu_ms = 0.0
        self.local_decisions = 0
        self.thread = threading.Thread(target=self._loop, daemon=True, name=f"run-{run_id}")

    # events ----------------------------------------------------------------------
    def publish(self, env: dict):
        self.seq += 1
        env = {**env, "run_id": self.id, "seq": self.seq}
        self.events.append(env)
        for q in list(self.subscribers):
            self.loop.call_soon_threadsafe(q.put_nowait, env)

    def emit(self, kind: str, ts_ms: int, **payload):
        self.publish({"kind": kind, "media_ts_ms": int(ts_ms), "wall_ts_ms": time.time() * 1000,
                      "payload": payload})  # fmt: skip

    def control(self, c: dict):
        with self.ctl_lock:
            self.ctl.append(c)

    # engine ------------------------------------------------------------------------
    def new_engine(self):
        from .replay import LiveEngine

        if self.engine is not None:
            self.engine.cancel()
        self.epoch += 1
        cfg = PolicyConfig(self.threshold, min(self.spec.release_threshold, self.threshold),
                           int(self.spec.cooldown_seconds * 1000))  # fmt: skip
        reasoner = SVC.reasoner() if self.delegate else None
        self.engine = LiveEngine(self.id, self.spec, "spectra_gate" if self.delegate else "local_only",
                                 self.publish, reasoner=reasoner, media_path=self.media, policy_cfg=cfg,
                                 delegate=self.delegate, max_inflight=2, purpose="app",
                                 executor=SVC.executor)  # fmt: skip
        self.engine.emit_fn = self.publish

    def budget(self) -> dict:
        s = self.engine.stats if self.engine else None
        tr = SVC.tracker().snapshot()
        lat = [x for x in (s.gate_ms if s else [])]
        return {
            "local_decisions": self.local_decisions,
            "frontier_invocations": s.delegations if s else 0,
            "delegation_rate": (s.delegations / self.local_decisions) if s and self.local_decisions else 0.0,
            "media_s_processed": self.local_decisions * self.spec.window_seconds,
            "media_s_transmitted": s.media_s_sent if s else 0.0,
            "gpu_s": self.gpu_ms / 1000 if self.gate == "live" else None,
            "recorded_gate_s": self.gpu_ms / 1000 if self.gate == "recorded" else None,
            "gate_latency_ms_p50": statistics.median(lat) if lat else None,
            "reasoner_latency_ms_p50": statistics.median(s.reasoner_ms) if s and s.reasoner_ms else None,
            "api_cost_usd": s.api_cost_usd if s else 0.0,
            "api_cost_basis": "spectra_live/prices.yaml",
            "confirmed": s.confirmed if s else 0, "rejected": s.rejected if s else 0,
            "uncertain": s.uncertain if s else 0, "errors": (s.delegation_errors + s.decision_errors) if s else 0,
            "app_spent_usd": tr["spent_usd"], "app_cap_usd": tr["cap_usd"],
        }  # fmt: skip

    def summary(self) -> dict:
        return {"run_id": self.id, "status": self.status, "position_ms": self.position_ms,
                "start_ms": self.start_ms, "duration_ms": self.duration_ms, "source": self.source,
                "gate": self.gate, "gate_revision": self._revision(), "threshold": self.threshold,
                "delegate": self.delegate, "speed": self.speed, "spec": self.spec.model_dump(),
                "last_seq": self.seq, "budget": self.budget() if self.engine else None}  # fmt: skip

    def _revision(self):
        if self.gate == "recorded":
            return self.recorded.revision
        return SVC.worker.revisions["spectra"] if SVC.worker else None

    # main loop -----------------------------------------------------------------------
    def _loop(self):
        from .rolling_buffer import CausalAVReader, tick_times

        stride = int(self.spec.stride_seconds * 1000)
        ticks = tick_times(self.duration_ms, self.start_ms, stride)
        ids = [o.id for o in self.spec.options]
        reader = None
        if self.gate == "live":
            reader = CausalAVReader(self.media, window_ms=int(self.spec.window_seconds * 1000))
        self.new_engine()
        self.emit("run_started", self.start_ms, gate=self.gate, gate_revision=self._revision(),
                  recorded=self.gate == "recorded", spec_hash=self.spec.spec_hash(),
                  threshold=self.threshold, delegate=self.delegate, speed=self.speed,
                  window_s=self.spec.window_seconds, stride_s=self.spec.stride_seconds, fps=4)  # fmt: skip
        playing, base_media, base_wall = False, self.start_ms, time.monotonic()
        idx, tick_no = 0, 0

        def media_now():
            if not playing:
                return base_media
            return base_media + (time.monotonic() - base_wall) * 1000 * self.speed

        try:
            while True:
                with self.ctl_lock:
                    ctl, self.ctl = self.ctl, []
                stop = False
                for c in ctl:
                    a = c["action"]
                    if a == "play" and self.status != "finished":
                        pos = c.get("position_ms")
                        base_media = media_now() if pos is None else max(self.start_ms, int(pos))
                        base_wall, playing, self.status = time.monotonic(), True, "playing"
                    elif a == "pause":
                        base_media, playing, self.status = media_now(), False, "paused"
                    elif a in ("seek", "reset"):
                        pos = self.start_ms if a == "reset" else max(self.start_ms, int(c.get("position_ms", 0)))
                        base_media, base_wall = pos, time.monotonic()
                        idx = next((i for i, t in enumerate(ticks) if t > pos), len(ticks))
                        if a == "reset":
                            playing, self.status = False, "ready"
                            self.gpu_ms, self.local_decisions = 0.0, 0
                        elif self.status == "finished":
                            self.status = "paused"
                        self.new_engine()
                        self.emit("config_changed", pos, action=a, position_ms=pos,
                                  note="policy, pending delegations and monitor state reset")  # fmt: skip
                    elif a == "threshold":
                        self.threshold = float(c["value"])
                        self.engine.policy.set_threshold(self.threshold)
                        self.emit("config_changed", int(media_now()), action="threshold", value=self.threshold,
                                  note="applies to subsequent ticks only")  # fmt: skip
                    elif a == "delegation":
                        self.delegate = bool(c["value"])
                        self.engine.delegate = self.delegate and self.engine.reasoner is not None
                        if self.delegate and self.engine.reasoner is None:
                            self.engine.reasoner = SVC.reasoner()
                            self.engine.delegate = True
                        self.engine.system = "spectra_gate" if self.delegate else "local_only"
                        self.emit("config_changed", int(media_now()), action="delegation", value=self.delegate)
                    elif a == "speed":
                        base_media, base_wall = media_now(), time.monotonic()
                        self.speed = float(c["value"])
                        self.emit("config_changed", int(media_now()), action="speed", value=self.speed)
                    elif a == "stop":
                        stop = True
                if stop:
                    self.status = "stopped"
                    break
                now = media_now()
                self.position_ms = int(min(now, self.duration_ms))
                if playing and idx < len(ticks) and ticks[idx] <= now:
                    # real-time deadline: if we are more than one stride behind, skip stale ticks
                    while idx + 1 < len(ticks) and ticks[idx + 1] <= now:
                        self.emit("skipped_tick", ticks[idx], reason="deadline", lag_ms=now - ticks[idx])
                        idx += 1
                    t = ticks[idx]
                    idx += 1
                    tick_no += 1
                    self.emit("tick_started", t, tick=tick_no, evidence_start_ms=max(0, t - int(
                        self.spec.window_seconds * 1000)), evidence_end_ms=t)  # fmt: skip
                    if self.gate == "live":
                        try:
                            w = reader.window(t)
                            d = SVC.worker.score(w, self.spec, tick_no, variants=("spectra",))["spectra"]
                        except Exception as exc:  # noqa: BLE001
                            d = DecisionResult(tick_id=tick_no, media_end_ms=t, option_ids=ids,
                                               probabilities=None, argmax_id=None,
                                               error=f"{type(exc).__name__}: {str(exc)[:200]}",
                                               model_revision=self._revision() or "none")  # fmt: skip
                    else:
                        d = self.recorded.score(t, tick_no, ids)
                    self.gpu_ms += d.preprocessing_ms + d.inference_ms
                    if d.error is None:
                        self.local_decisions += 1
                    self.engine.on_decision(d)
                    self.emit("budget_update", t, **self.budget())
                self.engine.poll(media_now())
                if playing and idx >= len(ticks) and not self.engine.futs and now >= self.duration_ms:
                    self.engine.flush()
                    self.status, playing = "finished", False
                    base_media = self.duration_ms
                    self.emit("budget_update", self.duration_ms, **self.budget())
                    self.emit("run_finished", self.duration_ms, stats={k: v for k, v in vars(self.engine.stats).items()
                                                                     if not isinstance(v, list)})  # fmt: skip
                time.sleep(0.02)
        except Exception as exc:  # noqa: BLE001
            self.status = "error"
            self.emit("error", self.position_ms, where="run_loop", error=f"{type(exc).__name__}: {exc}")
        finally:
            if self.engine:
                self.engine.cancel()
            if reader:
                reader.close()
            if self.status == "stopped":
                self.emit("run_finished", self.position_ms, stopped=True)


RUNS: dict[str, Run] = {}


def get_run(run_id: str, sid: str) -> Run:
    r = RUNS.get(run_id)
    if r is None or r.session != sid:
        raise HTTPException(404, "unknown run")
    return r


# ------------------------------------------------------------------ API models
class CompileRequest(BaseModel):
    instruction: str = Field(min_length=3, max_length=1000)
    context: str | None = Field(None, max_length=2000)
    semantics: Literal["auto", "edge", "state", "sequential"] = "auto"
    demo_id: str | None = None


class SourceRef(BaseModel):
    kind: Literal["demo", "upload"]
    id: str


class RunRequest(BaseModel):
    source: SourceRef
    spec: dict[str, Any]
    threshold: float = Field(0.85, ge=0.5, le=0.99)
    delegate: bool = False
    consent_third_party: bool = False
    speed: float = Field(1.0, ge=1.0, le=4.0)
    gate: Literal["auto", "live", "recorded"] = "auto"


class ControlRequest(BaseModel):
    action: Literal["play", "pause", "seek", "reset", "stop", "threshold", "delegation", "speed"]
    position_ms: int | None = None
    value: float | bool | None = None
    consent_third_party: bool = False


# ------------------------------------------------------------------ app
@asynccontextmanager
async def lifespan(_app):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    if os.environ.get("SW_GATE_PRELOAD") == "1" and GATE_MODE != "recorded":
        threading.Thread(target=SVC.load_worker, daemon=True).start()

    async def sweeper():
        while True:
            await asyncio.to_thread(sweep_uploads)
            await asyncio.sleep(600)

    task = asyncio.create_task(sweeper())
    yield
    task.cancel()


app = FastAPI(title="Spectra-Live", version="1.0", lifespan=lifespan)


@app.post("/session")
def new_session(request: Request, response: Response):
    sid = request.cookies.get(SESSION_COOKIE)
    if not sid or not re.fullmatch(r"[A-Za-z0-9_\-]{20,64}", sid):
        sid = secrets.token_urlsafe(24)
    response.set_cookie(SESSION_COOKIE, sid, httponly=True, samesite="strict", max_age=86400)
    return {"ok": True}


@app.get("/health")
def health():
    tr = SVC.tracker().snapshot()
    return {"ok": True, "gate": SVC.gate_status(), "app_spent_usd": tr["spent_usd"],
            "app_cap_usd": tr["cap_usd"], "max_upload_mb": MAX_UPLOAD // 2**20,
            "max_duration_s": MAX_DURATION_S, "upload_ttl_h": UPLOAD_TTL_S / 3600}  # fmt: skip


@app.post("/gate/load")
def gate_load(sid: str = Depends(session)):
    if GATE_MODE == "recorded":
        raise HTTPException(409, "server runs in recorded-gate mode")
    threading.Thread(target=SVC.load_worker, daemon=True).start()
    return SVC.gate_status()


@app.get("/demos")
def list_demos():
    out = []
    for d in demos():
        out.append({k: d[k] for k in ("id", "title", "scenario", "instruction", "category", "duration_ms",
                                       "start_ms", "source", "spec", "context", "recorded", "comparison")
                    if k in d})  # fmt: skip
    return out


@app.get("/media/{kind}/{media_id}")
def media(kind: Literal["demo", "upload"], media_id: str, request: Request):
    if kind == "demo":
        return FileResponse(demo_media(demo(media_id)), media_type="video/mp4")
    sid = session(request)
    m = upload_meta(sid, media_id)
    return FileResponse(upload_dir(sid) / m["file"], media_type=m["mime"])


@app.post("/uploads")
async def upload(file: UploadFile = File(...), sid: str = Depends(session)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, "only MP4, WebM and MOV files are accepted")
    uid = uuid.uuid4().hex
    d = upload_dir(sid)
    d.mkdir(parents=True, exist_ok=True)
    raw = d / f"{uid}.upload{ext}"
    size = 0
    with raw.open("wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                f.close()
                raw.unlink(missing_ok=True)
                raise HTTPException(413, f"file exceeds {MAX_UPLOAD // 2**20} MB")
            f.write(chunk)
    try:
        info = probe(raw)
        if info["format"] not in ALLOWED_FORMATS:
            raise HTTPException(415, f"unsupported container {info['format']}")
        if info["duration_s"] <= 0 or info["duration_s"] > MAX_DURATION_S:
            raise HTTPException(413, f"duration must be between 0 and {MAX_DURATION_S / 60:.0f} minutes")
        out_ext = ".webm" if info["format"] == "matroska,webm" else ".mp4"
        clean = d / f"{uid}{out_ext}"
        # remux without container metadata (no re-encode); first video + first audio only
        cmd = [FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-i", str(raw), "-map", "0:v:0", "-map", "0:a:0?",
               "-c", "copy", "-map_metadata", "-1", "-map_chapters", "-1"]  # fmt: skip
        if out_ext == ".mp4":
            cmd += ["-movflags", "+faststart"]
        r = await asyncio.to_thread(subprocess.run, cmd + [str(clean)], capture_output=True, text=True)
        if r.returncode != 0:
            raise HTTPException(415, f"could not remux video: {r.stderr[-200:]}")
    finally:
        raw.unlink(missing_ok=True)
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(file.filename).name)[:80]
    meta = {"upload_id": uid, "file": clean.name, "mime": "video/webm" if out_ext == ".webm" else "video/mp4",
            "filename": name, "size_bytes": size, "duration_ms": int(info["duration_s"] * 1000),
            "has_audio": info["has_audio"], "width": info["width"], "height": info["height"],
            "created_at": time.time(), "expires_at": time.time() + UPLOAD_TTL_S}  # fmt: skip
    (d / f"{uid}.json").write_text(json.dumps(meta))
    return meta


@app.delete("/uploads/{upload_id}")
def remove_upload(upload_id: str, sid: str = Depends(session)):
    upload_meta(sid, upload_id)
    delete_upload(sid, upload_id)
    return {"deleted": upload_id}


@app.post("/compile")
def compile_spec(req: CompileRequest, sid: str = Depends(session)):
    from .compiler import CompileError
    from .usage_tracker import BudgetExceeded

    if req.demo_id:
        d = demo(req.demo_id)
        if req.instruction.strip() == d["instruction"].strip() and req.semantics in ("auto", d["spec"]["event_semantics"]):
            return {"spec": d["spec"], "cached": True, "source": "benchmark compile (recorded)",
                    "usage": d.get("compile_usage"), "cost_usd": d.get("compile_cost_usd")}  # fmt: skip
    context = {"user_context": req.context} if req.context else {}
    if req.demo_id:
        context = {**demo(req.demo_id).get("context", {}), **context}
    sem = None if req.semantics == "auto" else req.semantics
    before = SVC.tracker().snapshot()["spent_usd"]
    try:
        r = SVC.compiler().compile(req.instruction, context, sem,
                                   {"window_seconds": 8, "stride_seconds": 2, "threshold": 0.85,
                                    "release_threshold": 0.6, "cooldown_seconds": 4})  # fmt: skip
    except CompileError as exc:
        raise HTTPException(422, str(exc)) from exc
    except BudgetExceeded as exc:
        raise HTTPException(402, f"app API budget exhausted: {exc}") from exc
    return {"spec": r["spec"], "cached": r["cached"], "attempts": len(r.get("attempts", [])),
            "errors": r.get("errors", []), "usage": [a.get("usage") for a in r.get("attempts", [])],
            "cost_usd": SVC.tracker().snapshot()["spent_usd"] - before, "model": r.get("model")}  # fmt: skip


@app.post("/runs")
async def create_run(req: RunRequest, sid: str = Depends(session)):
    try:
        spec = MonitorSpec.model_validate(req.spec)
    except ValidationError as exc:
        raise HTTPException(422, json.loads(exc.json())) from exc
    if req.delegate and not req.consent_third_party:
        raise HTTPException(403, "frontier delegation sends evidence clips to Google; consent is required")
    recorded, start_ms = None, 0
    if req.source.kind == "demo":
        d = demo(req.source.id)
        path, duration, start_ms = demo_media(d), d["duration_ms"], d.get("start_ms", 0)
        if req.gate != "live" and d.get("recorded"):
            try:
                recorded = RecordedGate(DEMOS.parent / d["recorded"]["trace"], spec)
            except ValueError:
                recorded = None
    else:
        m = upload_meta(sid, req.source.id)
        path, duration = upload_dir(sid) / m["file"], m["duration_ms"]
    live_ok = SVC.worker is not None
    if req.gate == "recorded" and recorded is None:
        raise HTTPException(409, "no recorded trace for this clip and monitor spec; use the live gate")
    if req.gate == "live" or recorded is None or (req.gate == "auto" and live_ok and GATE_MODE != "recorded"):
        if not live_ok:
            raise HTTPException(409, "the live Spectra gate is not loaded (GPU)")  # fmt: skip
        gate = "live"
    else:
        gate = "recorded"
    if gate == "recorded" and GATE_MODE == "live":
        raise HTTPException(409, "server is configured for live gate only")
    rid = uuid.uuid4().hex[:12]
    run = Run(rid, sid, spec, path, req.source.model_dump(), gate, recorded if gate == "recorded" else None,
              req.threshold, req.delegate, req.speed, start_ms, duration, asyncio.get_running_loop())  # fmt: skip
    RUNS[rid] = run
    for old in [r for r in RUNS.values() if r.session == sid and r.id != rid and r.status not in ("stopped",)]:
        old.control({"action": "stop"})
    run.thread.start()
    return run.summary()


@app.post("/runs/{run_id}/control")
def control(run_id: str, req: ControlRequest, sid: str = Depends(session)):
    r = get_run(run_id, sid)
    if r.status in ("stopped", "error"):
        raise HTTPException(409, f"run is {r.status}")
    if req.action == "threshold" and not (isinstance(req.value, (int, float)) and 0.5 <= float(req.value) <= 0.99):
        raise HTTPException(422, "threshold must be in [0.50, 0.99]")
    if req.action == "speed" and req.value not in (1, 2, 4):
        raise HTTPException(422, "speed must be 1, 2 or 4")
    if req.action == "delegation" and req.value and not req.consent_third_party:
        raise HTTPException(403, "consent is required to enable frontier delegation")
    if req.action == "seek" and req.position_ms is None:
        raise HTTPException(422, "seek needs position_ms")
    r.control(req.model_dump())
    return {"accepted": req.action}


@app.get("/runs/{run_id}")
def run_summary(run_id: str, sid: str = Depends(session)):
    return get_run(run_id, sid).summary()


@app.get("/runs/{run_id}/trace")
def trace(run_id: str, format: Literal["json", "csv"] = "json", sid: str = Depends(session)):
    r = get_run(run_id, sid)
    if format == "json":
        body = json.dumps({"run": r.summary(), "events": r.events}, indent=1)
        return Response(body, media_type="application/json",
                        headers={"Content-Disposition": f"attachment; filename=spectra-watch-{run_id}.json"})  # fmt: skip
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["seq", "kind", "media_ts_ms", "wall_ts_ms", "payload"])
    for e in r.events:
        w.writerow([e["seq"], e["kind"], e["media_ts_ms"], f"{e['wall_ts_ms']:.0f}", json.dumps(e["payload"])])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=spectra-watch-{run_id}.csv"})  # fmt: skip


@app.websocket("/runs/{run_id}/events")
async def events(ws: WebSocket, run_id: str, after_seq: int = 0):
    sid = ws.cookies.get(SESSION_COOKIE)
    r = RUNS.get(run_id)
    if r is None or r.session != sid:
        await ws.close(code=4404)
        return
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue()
    r.subscribers.add(q)
    try:
        last = after_seq
        for e in list(r.events):
            if e["seq"] > last:
                await ws.send_json(e)
                last = e["seq"]
        while True:
            e = await q.get()
            if e["seq"] > last:
                await ws.send_json(e)
                last = e["seq"]
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        r.subscribers.discard(q)


@app.exception_handler(HTTPException)
async def _http_error(request, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


STATIC = PKG / "static"
if STATIC.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
