import { fmt } from "./api";
import type { Envelope } from "./types";

export interface ReasonItem {
  key: string; ts: number; status: "pending" | "confirmed" | "rejected" | "uncertain" | "error" | "local";
  message: string | null; evidence: string | null; latency: number | null; eventType: string | null; cached?: boolean;
}

export function reasonItems(events: Envelope[]): ReasonItem[] {
  const items = new Map<string, ReasonItem>();
  let epoch = 0;
  for (const e of events) {
    const k = `${epoch}:${e.media_ts_ms}:${e.payload.event_type ?? ""}`;
    if (e.kind === "config_changed" && (e.payload.action === "seek" || e.payload.action === "reset")) epoch++;
    if (e.kind === "delegation_started") items.set(k, { key: k, ts: e.media_ts_ms, status: "pending", message: null, evidence: null, latency: null, eventType: e.payload.event_type });
    if (e.kind === "delegation_completed") {
      const it = items.get(k);
      if (it) Object.assign(it, { latency: e.payload.latency_ms, cached: e.payload.cached, evidence: e.payload.evidence,
        message: e.payload.message, status: e.payload.status === "error" ? "error" : it.status });
    }
    if (e.kind === "notification") {
      const it = items.get(k);
      if (it) Object.assign(it, { status: "confirmed", message: e.payload.message, evidence: e.payload.evidence });
      else items.set(k, { key: k, ts: e.media_ts_ms, status: "local", message: e.payload.message, evidence: e.payload.evidence, latency: null, eventType: e.payload.event_type });
    }
    if (e.kind === "suppression" && e.payload.by === "reasoner") {
      const it = items.get(k);
      if (it) Object.assign(it, { status: e.payload.status === "uncertain" ? "uncertain" : "rejected", message: e.payload.reason, evidence: e.payload.evidence });
    }
    if (e.kind === "error" && e.payload.where === "reasoner") {
      const it = items.get(k);
      if (it) Object.assign(it, { status: "error", message: e.payload.error });
    }
  }
  return [...items.values()].reverse();
}

const ICON: Record<string, string> = { pending: "⏳", confirmed: "✔", rejected: "⦸", uncertain: "?", error: "⚠", local: "◆" };

export function ReasoningPanel({ items, delegate, consent, disabled, onDelegate, onConsent }: {
  items: ReasonItem[]; delegate: boolean; consent: boolean; disabled: boolean;
  onDelegate: (v: boolean) => void; onConsent: (v: boolean) => void;
}) {
  return (
    <section className="card" aria-label="Reasoning" data-testid="reasoning">
      <div className="row between">
        <h3>Frontier reasoning</h3>
        <label className="switch">
          <input type="checkbox" checked={delegate} disabled={disabled || (!consent && !delegate)} data-testid="delegate-toggle"
            onChange={(e) => onDelegate(e.target.checked)} />
          <span>{delegate ? "verify with Gemini" : "local-only"}</span>
        </label>
      </div>
      <label className="check small">
        <input type="checkbox" checked={consent} data-testid="consent" onChange={(e) => onConsent(e.target.checked)} />
        I consent to sending short evidence clips (8 s, 360p, around each candidate) to Google's Gemini API. Full videos are never uploaded.
      </label>
      {!delegate && <p className="small muted">Local-only: candidates from the Spectra gate are shown as notifications; no external calls are made.</p>}
      <ul className="reasons">
        {items.length === 0 && <li className="muted small">No candidates yet.</li>}
        {items.map((it) => (
          <li key={it.key} className={`reason ${it.status}`} data-testid={`reason-${it.status}`}>
            <span className="ricon" aria-label={it.status}>{ICON[it.status]}</span>
            <div>
              <div className="small mono">{fmt(it.ts)} · {it.status}{it.latency != null && ` · ${(it.latency / 1000).toFixed(1)} s`}{it.cached ? " · cached" : ""}</div>
              {it.message && <div>{it.message}</div>}
              {it.evidence && <div className="small muted">Evidence: {it.evidence}</div>}
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
