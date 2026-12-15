import { fmt } from "./api";
import type { Budget, Demo } from "./types";

const usd = (x: number | null | undefined) => (x == null ? "unavailable" : `$${x.toFixed(4)}`);

export function BudgetDashboard({ budget, runId, gate, revision, demo, compileCost, mediaS }: {
  budget: Budget | null; runId: string | null; gate: string | null; revision: string | null; demo: Demo | null;
  compileCost: number | null; mediaS: number;
}) {
  const b = budget;
  const perHour = (x: number | undefined) => (x != null && mediaS > 0 ? `${usd((x * 3600) / mediaS)}/h` : "—");
  return (
    <section className="card budget" aria-label="Budget" data-testid="budget">
      <div className="row between">
        <h3>Budget &amp; usage</h3>
        {runId && (
          <span className="row gap small">
            <a href={`/runs/${runId}/trace?format=json`} data-testid="export-json">Download JSON</a>
            <a href={`/runs/${runId}/trace?format=csv`} data-testid="export-csv">CSV</a>
          </span>
        )}
      </div>
      <div className="metrics">
        <Metric k="Local decisions" v={b?.local_decisions ?? 0} />
        <Metric k="Frontier calls" v={b?.frontier_invocations ?? 0} t="frontier-calls" />
        <Metric k="Delegation rate" v={b ? `${(b.delegation_rate * 100).toFixed(1)}%` : "—"} />
        <Metric k="Media processed" v={b ? `${b.media_s_processed.toFixed(0)} s` : "—"} />
        <Metric k="Media transmitted" v={b ? `${b.media_s_transmitted.toFixed(0)} s` : "—"} />
        <Metric k={gate === "recorded" ? "Gate compute (recorded)" : "Local GPU"} v={b ? `${(b.gpu_s ?? b.recorded_gate_s ?? 0).toFixed(1)} s` : "—"} />
        <Metric k="Gate latency p50" v={b?.gate_latency_ms_p50 != null ? `${b.gate_latency_ms_p50.toFixed(0)} ms` : "—"} />
        <Metric k="Reasoner latency p50" v={b?.reasoner_latency_ms_p50 != null ? `${(b.reasoner_latency_ms_p50 / 1000).toFixed(1)} s` : "—"} />
        <Metric k="API cost (run)" v={usd(b?.api_cost_usd)} sub={perHour(b?.api_cost_usd)} t="api-cost" />
        <Metric k="Compiler cost" v={compileCost == null ? "unavailable" : usd(compileCost)} />
      </div>
      <p className="small muted">
        Costs are estimates from published per-token rates ({b?.api_cost_basis ?? "spectra_live/prices.yaml"}); app spend {usd(b?.app_spent_usd)} of {usd(b?.app_cap_usd)} cap.
        {" "}Gate: {gate ?? "—"}{revision ? ` · ${revision}` : ""}.
      </p>
      {demo?.comparison && (
        <div className="compare" data-testid="comparison">
          <h4>Measured on this clip in the dev benchmark (runs: {demo.comparison.tags.join(", ")})</h4>
          <table>
            <thead><tr><th>System</th><th>Notifications (source time)</th><th>Calls</th><th>API $</th><th>Timestamp</th></tr></thead>
            <tbody>
              {demo.comparison.traces.map((t) => (
                <tr key={t.system}>
                  <td>{t.label}</td>
                  <td className="small">{t.notifications.length ? t.notifications.map((n) => `${fmt(n.t_sec * 1000)} ${n.message.slice(0, 60)}`).join(" · ") : "none"}</td>
                  <td className="mono">{t.delegations ?? "—"}</td>
                  <td className="mono">{usd(t.api_usd)}</td>
                  <td className="small muted">{t.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="small muted">Recorded runs with identical input and instruction; not live results of this session.</p>
        </div>
      )}
    </section>
  );
}

function Metric({ k, v, sub, t }: { k: string; v: string | number; sub?: string; t?: string }) {
  return <div className="metric"><div className="small muted">{k}</div><div className="mono big" data-testid={t}>{v}</div>{sub && <div className="small muted">{sub}</div>}</div>;
}
