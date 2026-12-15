"""Typed contracts shared by the runtime, API and benchmark."""

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ID = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,47}$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OptionSpec(Strict):
    id: str
    label: str = Field(min_length=1, max_length=160)

    @field_validator("id")
    @classmethod
    def _id(cls, v):
        if not ID.match(v):
            raise ValueError(f"invalid option id {v!r}")
        return v


class MonitorSpec(Strict):
    schema_version: Literal["1.0"] = "1.0"
    monitor_id: str = "monitor-001"
    instruction: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=400)
    options: list[OptionSpec] = Field(min_length=2, max_length=9)
    trigger_options: list[str] = Field(min_length=1)
    context: str | None = None
    event_semantics: Literal["edge", "state", "sequential"] = "edge"
    window_seconds: float = 8
    stride_seconds: float = 2
    threshold: float = Field(0.85, ge=0.0, le=1.0)
    release_threshold: float = Field(0.60, ge=0.0, le=1.0)
    cooldown_seconds: float = Field(4, ge=0)
    reasoning_instruction: str = Field(min_length=1, max_length=600)
    # state semantics: {"states": [...], "option_states": {option_id: state}}
    state_schema: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check(self):
        ids = [o.id for o in self.options]
        if len(set(ids)) != len(ids):
            raise ValueError("option ids must be unique")
        if not set(self.trigger_options) <= set(ids):
            raise ValueError("trigger options must be option ids")
        if len(set(self.trigger_options)) == len(ids):
            raise ValueError("at least one option must be a non-trigger option")
        if self.release_threshold > self.threshold:
            raise ValueError("release threshold must not exceed threshold")
        if self.event_semantics == "state":
            st = self.state_schema or {}
            states, mapping = st.get("states"), st.get("option_states")
            if not states or not isinstance(mapping, dict):
                raise ValueError("state semantics need state_schema.states/option_states")
            if set(mapping) != set(self.trigger_options):
                raise ValueError("every trigger option must map to a state")
            if not set(mapping.values()) <= set(states):
                raise ValueError("option_states must map to declared states")
        return self

    def spec_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(), sort_keys=True).encode()
        ).hexdigest()


class DecisionRequest(Strict):
    run_id: str
    episode_id: str
    tick_id: int
    media_start_ms: int
    media_end_ms: int
    frame_pts_ms: list[int]
    audio_start_ms: int
    audio_end_ms: int
    monitor_spec_hash: str
    state_snapshot: dict[str, Any] = {}
    question: str
    ordered_options: list[str]
    model_revision: str


class DecisionResult(Strict):
    tick_id: int
    media_end_ms: int
    option_ids: list[str]
    probabilities: list[float] | None
    argmax_id: str | None
    preprocessing_ms: float = 0
    queue_ms: float = 0
    inference_ms: float = 0
    completed_wall_ms: float = 0
    error: str | None = None
    model_revision: str

    @model_validator(mode="after")
    def _probs(self):
        if self.error is None:
            p = self.probabilities
            if p is None or len(p) != len(self.option_ids):
                raise ValueError("probability vector dimension mismatch")
            if any(not (0.0 <= x <= 1.0) for x in p):
                raise ValueError("probabilities must be finite and in [0, 1]")
            if abs(sum(p) - 1.0) > 1e-5:
                raise ValueError("probabilities must sum to 1")
        return self


class ReasonerOutput(Strict):
    event_status: Literal["confirmed", "rejected", "uncertain"]
    event_type: str | None = None
    user_message: str | None = Field(None, max_length=600)
    evidence_summary: str | None = Field(None, max_length=600)
    state_patch: dict[str, Any] = {}
    suppression_reason: str | None = Field(None, max_length=400)

    @model_validator(mode="after")
    def _msg(self):
        if self.event_status == "confirmed" and not (self.user_message or "").strip():
            raise ValueError("confirmed events need a user message")
        return self


EVENT_KINDS = (
    "run_started", "tick_started", "decision", "trigger", "delegation_started",
    "delegation_completed", "notification", "suppression", "budget_update",
    "skipped_tick", "error", "run_finished", "config_changed",
)  # fmt: skip


class EventEnvelope(Strict):
    run_id: str
    seq: int
    kind: Literal[EVENT_KINDS]  # type: ignore[valid-type]
    media_ts_ms: int
    wall_ts_ms: float
    payload: dict[str, Any] = {}
