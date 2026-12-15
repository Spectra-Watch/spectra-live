"""Run engine shared by the app and the benchmark.

Systems
  spectra_gate / qwen_gate : local decision -> TriggerPolicy -> (optional) reasoner
  continuous_frontier      : reasoner on every tick, same windows/prompt/contract
  local_only               : gate candidates become notifications without delegation
                             (UI privacy mode / "no reasoner" ablation)

Delegation results become visible to the policy, state and prompt history only at
``ready_ms = evidence cutoff + gate latency + reasoner latency`` on the media clock,
exactly as they would during real-time playback, even when the benchmark replays
faster than real time. At most ``max_inflight`` gated delegations may be pending;
further candidates are dropped and logged. Every event goes through ``emit``.
"""

import time
from dataclasses import dataclass, field
from typing import Callable

from .schemas import DecisionResult, MonitorSpec
from .trigger_policy import PolicyConfig, TriggerPolicy


@dataclass
class Pending:
    ready_ms: float
    tick_ms: int
    event_type: str | None
    result: dict
    seq: int


@dataclass
class EngineStats:
    ticks: int = 0
    decisions: int = 0
    decision_errors: int = 0
    candidates: int = 0
    suppressions: int = 0
    delegations: int = 0
    delegation_errors: int = 0
    dropped: int = 0
    confirmed: int = 0
    rejected: int = 0
    uncertain: int = 0
    media_s_sent: float = 0.0
    api_cost_usd: float = 0.0
    api_cost_equiv_usd: float = 0.0  # cache hits counted at their original (uncached) cost
    gate_ms: list = field(default_factory=list)
    reasoner_ms: list = field(default_factory=list)


class Engine:
    def __init__(self, run_id: str, spec: MonitorSpec, system: str, emit: Callable,
                 reasoner=None, media_path=None, policy_cfg: PolicyConfig | None = None,
                 delegate: bool = True, max_inflight: int = 2, purpose: str = "system"):  # fmt: skip
        self.run_id, self.spec, self.system = run_id, spec, system
        self.emit_fn, self.reasoner, self.media = emit, reasoner, media_path
        self.policy = TriggerPolicy(spec, policy_cfg)
        self.delegate = delegate and reasoner is not None and system != "local_only"
        self.max_inflight, self.purpose = max_inflight, purpose
        self.pending: list[Pending] = []
        self.history: list[dict] = []  # confirmed notifications
        self.state: dict = {"state": None, "announced_steps": []}
        self.stats = EngineStats()
        self.notifications: list[dict] = []
        self._seq = 0

    # -- events -----------------------------------------------------------------
    def emit(self, kind: str, ts_ms: int, /, **payload):
        self._seq += 1
        self.emit_fn({"run_id": self.run_id, "seq": self._seq, "kind": kind,
                      "media_ts_ms": int(ts_ms), "wall_ts_ms": time.time() * 1000,
                      "payload": payload})  # fmt: skip

    def window(self, t_ms: int) -> tuple[int, int]:
        return max(0, t_ms - int(self.spec.window_seconds * 1000)), t_ms

    # -- delegation ---------------------------------------------------------------
    def apply_ready(self, now_ms: float):
        ready = sorted((p for p in self.pending if p.ready_ms <= now_ms), key=lambda p: (p.ready_ms, p.seq))
        for p in ready:
            self.pending.remove(p)
            self._resolve(p)

    def flush(self):
        self.apply_ready(float("inf"))

    def _resolve(self, p: Pending):
        r = p.result
        out = r.get("output")
        etype = p.event_type
        if out is None:
            self.stats.delegation_errors += 1
            self.emit("error", p.tick_ms, where="reasoner", error=r.get("error"), event_type=etype)
            if etype:
                self.policy.resolve(etype, False)
            return
        status = out.event_status
        confirmed = status == "confirmed"
        raw = None
        if confirmed:
            if self.spec.event_semantics == "state":
                new = out.state_patch.get("state")
                if not new or new == self.state["state"]:
                    confirmed, status = False, "rejected"
                else:
                    raw = new
                    etype = next((k for k, v in self.spec.state_schema["option_states"].items()
                                  if v == new), etype)  # fmt: skip
            else:
                raw = out.user_message
        setattr(self.stats, status, getattr(self.stats, status) + 1)
        cand = p.event_type
        if cand and cand in self.policy.triggers:
            self.policy.resolve(cand, confirmed and etype == cand)
        if confirmed:
            self._notify(p.tick_ms, p.ready_ms, raw, out.user_message, etype, out.state_patch,
                         out.evidence_summary)  # fmt: skip
        else:
            self.emit("suppression", p.tick_ms, by="reasoner", status=status, event_type=etype,
                      reason=out.suppression_reason, evidence=out.evidence_summary)  # fmt: skip

    def _notify(self, tick_ms, ready_ms, raw, message, etype, patch, evidence):
        if self.spec.event_semantics == "state" and patch.get("state"):
            self.state["state"] = patch["state"]
            self.policy.state = patch["state"]
        if self.spec.event_semantics == "sequential" and patch.get("announced_step"):
            self.state["announced_steps"].append(patch["announced_step"])
        n = {"media_ts_ms": tick_ms, "delivery_ms": ready_ms, "raw": raw,
             "message": message or raw, "event_type": etype, "evidence": evidence}  # fmt: skip
        self.history.append(n)
        self.notifications.append(n)
        self.emit("notification", tick_ms, **n)

    def _start_delegation(self, t_ms: int, candidate: str | None, label: str | None) -> tuple:
        start, end = self.window(t_ms)
        self.stats.delegations += 1
        self.emit("delegation_started", t_ms, event_type=candidate, evidence_start_ms=start,
                  evidence_end_ms=end)  # fmt: skip
        return (self.spec, self.media, start, end, list(self.history), dict(self.state), label, self.purpose)

    def _inflight(self, t_ms: int) -> int:
        return sum(1 for p in self.pending if p.ready_ms > t_ms)

    def _delegate(self, t_ms: int, avail_ms: float, candidate: str | None, label: str | None):
        args = self._start_delegation(t_ms, candidate, label)
        self._complete_delegation(t_ms, avail_ms, candidate, self.reasoner.verify(*args))

    def _complete_delegation(self, t_ms: int, avail_ms: float, candidate: str | None, r: dict):
        lat = r.get("latency_ms", 0.0)
        self.stats.reasoner_ms.append(lat)
        self.stats.media_s_sent += r.get("media_s", 0.0)
        self.stats.api_cost_usd += r.get("cost_usd") or 0.0
        self.stats.api_cost_equiv_usd += (r.get("original_cost_usd") if r.get("cached") else r.get("cost_usd")) or 0.0
        out = r.get("output")
        self.emit("delegation_completed", t_ms, event_type=candidate, latency_ms=lat,
                  cached=r.get("cached", False), cost_usd=r.get("cost_usd"),
                  status=out.event_status if out else "error", error=r.get("error"),
                  message=out.user_message if out else None,
                  evidence=out.evidence_summary if out else None)  # fmt: skip
        self._seq_p = getattr(self, "_seq_p", 0) + 1
        self.pending.append(Pending(avail_ms + lat, t_ms, candidate, r, self._seq_p))

    # -- per-tick entry points ------------------------------------------------------
    def on_decision(self, d: DecisionResult):
        """Gated systems: one local decision for evidence cutoff d.media_end_ms."""
        t = d.media_end_ms
        self.stats.ticks += 1
        gate_ms = d.preprocessing_ms + d.inference_ms + d.queue_ms
        self.apply_ready(t)
        if d.error:
            self.stats.decision_errors += 1
            self.emit("error", t, where="gate", error=d.error)
            return
        self.stats.decisions += 1
        self.stats.gate_ms.append(gate_ms)
        self.emit("decision", t, option_ids=d.option_ids, probabilities=d.probabilities,
                  argmax_id=d.argmax_id, trigger_mass=sum(p for o, p in zip(d.option_ids, d.probabilities)
                                                          if o in self.policy.triggers),
                  threshold=self.policy.cfg.threshold, latency_ms=gate_ms)  # fmt: skip
        for ev in self.policy.step(d):
            kind = ev.pop("kind")
            if kind == "state_initialized":
                self.state["state"] = ev["state"]
                self.emit("suppression", t, by="policy", reason="initial_state", **ev)
                continue
            if kind == "suppression":
                self.stats.suppressions += 1
                self.emit("suppression", t, by="policy", **ev)
                continue
            self.stats.candidates += 1
            self.emit("trigger", t, **ev)
            label = next(o.label for o in self.spec.options if o.id == ev["event_type"])
            if not self.delegate:
                patch = {}
                if self.spec.event_semantics == "state":
                    patch = {"state": ev["state"]}
                raw = ev.get("state") or label
                self.policy.resolve(ev["event_type"], True)
                self._notify(t, t + gate_ms, raw, label, ev["event_type"], patch, "local gate only")
                continue
            if self._inflight(t) >= self.max_inflight:
                self.stats.dropped += 1
                self.policy.resolve(ev["event_type"], False)
                self.emit("skipped_tick", t, reason="delegation_backlog", event_type=ev["event_type"])
                continue
            self._delegate(t, t + gate_ms, ev["event_type"], label)

    def on_tick_continuous(self, t_ms: int, overhead_ms: float = 0.0):
        self.stats.ticks += 1
        self.apply_ready(t_ms)
        self._delegate(t_ms, t_ms + overhead_ms, None, None)


class LiveEngine(Engine):
    """Interactive variant: reasoner calls run on an executor while ticks continue; a
    result becomes visible on the first poll after it arrives (wall-clock real time)."""

    def __init__(self, *args, executor, **kwargs):
        super().__init__(*args, **kwargs)
        self.executor = executor
        self.futs: list[tuple] = []

    def _inflight(self, t_ms: int) -> int:
        return len(self.futs) + super()._inflight(t_ms)

    def _delegate(self, t_ms: int, avail_ms: float, candidate: str | None, label: str | None):
        args = self._start_delegation(t_ms, candidate, label)
        self.futs.append((self.executor.submit(self.reasoner.verify, *args), t_ms, candidate))

    def poll(self, now_ms: float):
        for item in list(self.futs):
            fut, t_ms, cand = item
            if not fut.done():
                continue
            self.futs.remove(item)
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001 - surfaced as an error event
                r = {"output": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}", "latency_ms": 0.0}
            self._complete_delegation(t_ms, now_ms - r.get("latency_ms", 0.0), cand, r)
        self.apply_ready(now_ms)

    def cancel(self):
        for fut, _, _ in self.futs:
            fut.cancel()
        self.futs.clear()
        self.pending.clear()
