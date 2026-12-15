"""Stateful local trigger policy.

* trigger mass = summed probability of the trigger options; eligibility requires the
  argmax option to be a trigger option and its type's mass >= threshold
  (non-trigger / unknown winners are never positives).
* edge / sequential: fire on crossing; the event type re-arms after its probability
  drops below ``release_threshold`` on one tick; per-type cooldown.
* state: options map to states; a candidate is raised when a confident state differs
  from the last confirmed state. The first confident state is either a silent
  initialization or a candidate (``emit_initial_state``; chosen on dev).
Every eligible-but-suppressed tick is reported as a suppression with a reason.
"""

from dataclasses import dataclass

from .schemas import DecisionResult, MonitorSpec


@dataclass
class PolicyConfig:
    threshold: float
    release_threshold: float
    cooldown_ms: int
    emit_initial_state: bool = False


class TriggerPolicy:
    def __init__(self, spec: MonitorSpec, cfg: PolicyConfig | None = None):
        self.spec = spec
        self.cfg = cfg or PolicyConfig(
            spec.threshold, spec.release_threshold, int(spec.cooldown_seconds * 1000)
        )
        self.triggers = list(spec.trigger_options)
        self.armed = {k: True for k in self.triggers}
        self.last_fire: dict[str, int] = {}
        self.pending: set[str] = set()
        self.state: str | None = None
        self.option_states = (spec.state_schema or {}).get("option_states", {})

    def set_threshold(self, threshold: float):
        self.cfg.threshold = threshold
        self.cfg.release_threshold = min(self.cfg.release_threshold, threshold)

    def step(self, r: DecisionResult) -> list[dict]:
        if r.error is not None or r.probabilities is None:
            return []
        p = dict(zip(r.option_ids, r.probabilities))
        t = r.media_end_ms
        mass = sum(p[k] for k in self.triggers)
        win = r.argmax_id
        out = []
        if self.spec.event_semantics == "state":
            for k in self.triggers:
                if p[k] < self.cfg.release_threshold:
                    self.armed[k] = True
            if win in self.triggers and p[win] >= self.cfg.threshold:
                target = self.option_states[win]
                base = {"event_type": win, "state": target, "mass": p[win], "trigger_mass": mass}
                if target == self.state:
                    return out
                if self.state is None and not self.cfg.emit_initial_state:
                    self.state = target
                    return [{"kind": "state_initialized", **base}]
                reason = self._blocked(win, t)
                if reason:
                    return [{"kind": "suppression", "reason": reason, **base}]
                out.append({"kind": "trigger", "from_state": self.state, **base})
                self._fire(win, t)
            return out
        for k in self.triggers:
            if p[k] < self.cfg.release_threshold:
                self.armed[k] = True
        if win in self.triggers and mass >= self.cfg.threshold:
            base = {"event_type": win, "mass": p[win], "trigger_mass": mass}
            reason = self._blocked(win, t)
            if reason:
                return [{"kind": "suppression", "reason": reason, **base}]
            out.append({"kind": "trigger", **base})
            self._fire(win, t)
        return out

    def _blocked(self, k: str, t: int) -> str | None:
        if k in self.pending:
            return "delegation_pending"
        if not self.armed[k]:
            return "not_rearmed"
        if k in self.last_fire and t - self.last_fire[k] < self.cfg.cooldown_ms:
            return "cooldown"
        return None

    def _fire(self, k: str, t: int):
        self.armed[k] = False
        self.last_fire[k] = t
        self.pending.add(k)

    def resolve(self, event_type: str, confirmed: bool):
        """Delegation finished (or local-only confirmation)."""
        self.pending.discard(event_type)
        if confirmed and self.spec.event_semantics == "state":
            self.state = self.option_states[event_type]
        elif not confirmed and self.spec.event_semantics == "state":
            # a rejected state change may be raised again once re-armed
            self.armed[event_type] = True
