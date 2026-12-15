import { useState } from "react";
import { fmt } from "./api";
import type { Envelope } from "./types";

const SHOWN = new Set(["trigger", "notification", "suppression", "error", "skipped_tick", "config_changed", "delegation_completed"]);
const LABEL: Record<string, string> = {
  trigger: "local candidate", notification: "notification", suppression: "suppressed", error: "error",
  skipped_tick: "skipped tick", config_changed: "config change", delegation_completed: "reasoner result",
};

function cls(e: Envelope) {
  if (e.kind === "suppression" && e.payload.by === "policy") return "suppression policy";
  return e.kind;
}

export function EventTimeline({ events, durationMs, positionMs, onOpen }: {
  events: Envelope[]; durationMs: number; positionMs: number; onOpen: (e: Envelope) => void;
}) {
  const [sel, setSel] = useState<Envelope | null>(null);
  const shown = events.filter((e) => SHOWN.has(e.kind) && !(e.kind === "suppression" && e.payload.reason === "initial_state"));
  const markers = shown.filter((e) => e.kind !== "delegation_completed");
  const open = (e: Envelope) => { setSel(e); onOpen(e); };
  return (
    <section className="card timeline" aria-label="Event timeline" data-testid="timeline">
      <div className="row between">
        <h3>Event timeline</h3>
        <div className="legend small">
          <span className="dot trigger" />candidate <span className="dot notification" />notification
          <span className="dot suppression" />suppressed <span className="dot error" />error <span className="dot skipped_tick" />skipped
        </div>
      </div>
      <div className="track" role="list">
        <div className="playhead" style={{ left: `${(positionMs / Math.max(durationMs, 1)) * 100}%` }} />
        {markers.map((e) => (
          <button key={e.seq} role="listitem" className={`marker ${cls(e)}`} data-testid={`marker-${e.kind}`}
            style={{ left: `${(e.media_ts_ms / Math.max(durationMs, 1)) * 100}%` }}
            title={`${LABEL[e.kind]} @ ${fmt(e.media_ts_ms)}`} aria-label={`${LABEL[e.kind]} at ${fmt(e.media_ts_ms)}`}
            onClick={() => open(e)} />
        ))}
      </div>
      <div className="row top gap">
        <ul className="evlist" data-testid="event-list">
          {shown.length === 0 && <li className="muted small">No events yet.</li>}
          {[...shown].reverse().map((e) => (
            <li key={e.seq} className={`ev ${cls(e)} ${sel?.seq === e.seq ? "sel" : ""}`} onClick={() => open(e)}>
              <span className="mono small">{fmt(e.media_ts_ms)}</span> <b>{LABEL[e.kind]}</b>{" "}
              <span className="small">{summary(e)}</span>
            </li>
          ))}
        </ul>
        {sel && (
          <div className="details" data-testid="event-details">
            <div className="row between"><b>{LABEL[sel.kind]} · seq {sel.seq}</b><button className="link" onClick={() => setSel(null)}>close</button></div>
            <div className="small mono">source time {fmt(sel.media_ts_ms)} · wall {new Date(sel.wall_ts_ms).toLocaleTimeString()}</div>
            <pre className="small">{JSON.stringify(sel.payload, null, 1)}</pre>
          </div>
        )}
      </div>
    </section>
  );
}

function summary(e: Envelope): string {
  const p = e.payload;
  switch (e.kind) {
    case "trigger": return `${p.event_type}${p.state ? ` → ${p.state}` : ""} (p=${(p.mass ?? 0).toFixed(2)})`;
    case "notification": return p.message ?? "";
    case "suppression": return `${p.by}: ${p.reason ?? p.status ?? ""}`;
    case "error": return `${p.where}: ${p.error}`;
    case "skipped_tick": return p.reason;
    case "config_changed": return `${p.action}${p.value !== undefined ? ` = ${p.value}` : ""}`;
    case "delegation_completed": return `${p.status} in ${(p.latency_ms / 1000).toFixed(1)} s${p.cached ? " (cached)" : ""}`;
    default: return "";
  }
}
