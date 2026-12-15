import { fmt } from "./api";
import type { Envelope, MonitorSpec } from "./types";

interface Props {
  spec: MonitorSpec | null; decision: Envelope | null; gateError: Envelope | null; waiting: boolean;
  threshold: number; disabled: boolean; onThreshold: (t: number) => void;
}

export function ProbabilityPanel({ spec, decision, gateError, waiting, threshold, disabled, onThreshold }: Props) {
  const p = decision?.payload;
  const probs: Record<string, number> = p ? Object.fromEntries(p.option_ids.map((id: string, i: number) => [id, p.probabilities[i]])) : {};
  const stale = gateError && (!decision || gateError.seq > decision.seq);
  return (
    <section className="card" aria-label="Live decision" data-testid="prob-panel">
      <div className="row between">
        <h3>Live decision</h3>
        <span className="small mono muted" data-testid="decision-ts">
          {p ? `t=${fmt(decision!.media_ts_ms)} · ${p.latency_ms.toFixed(0)} ms` : waiting ? "waiting for first window…" : "idle"}
        </span>
      </div>
      {stale && <div className="error" role="alert" data-testid="gate-error">Gate error at {fmt(gateError!.media_ts_ms)}: {gateError!.payload.error}</div>}
      {spec ? (
        <ul className="bars">
          {spec.options.map((o) => {
            const v = probs[o.id];
            const trig = spec.trigger_options.includes(o.id);
            const unknown = /unknown|unsure|cannot/i.test(o.id + o.label);
            return (
              <li key={o.id} className={`bar ${trig ? "trigger" : ""} ${unknown ? "unknown" : ""} ${p?.argmax_id === o.id ? "argmax" : ""}`}>
                <div className="bar-label"><span>{o.label}</span><span className="mono">{v == null ? "—" : v.toFixed(3)}</span></div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${(v ?? 0) * 100}%` }} />
                  {trig && <div className="bar-thr" style={{ left: `${threshold * 100}%` }} title={`threshold ${threshold}`} />}
                </div>
              </li>
            );
          })}
        </ul>
      ) : <p className="muted">Compile a monitor to see option probabilities.</p>}
      <div className="row between small">
        <span>Trigger mass <b className="mono" data-testid="trigger-mass">{p ? p.trigger_mass.toFixed(3) : "—"}</b></span>
        <label className="row gap">Threshold
          <input type="range" min={0.5} max={0.99} step={0.01} value={threshold} disabled={disabled} data-testid="threshold"
            onChange={(e) => onThreshold(Number(e.target.value))} aria-label="Trigger threshold" />
          <b className="mono">{threshold.toFixed(2)}</b>
        </label>
      </div>
      <p className="small muted">Threshold changes apply to subsequent ticks only and are logged in the run trace.</p>
    </section>
  );
}
