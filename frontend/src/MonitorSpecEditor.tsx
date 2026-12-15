import type { MonitorSpec } from "./types";

interface Props {
  spec: MonitorSpec; errors: string | null; disabled: boolean;
  onChange: (s: MonitorSpec) => void;
}

export function validateSpec(s: MonitorSpec): string | null {
  if (!s.question.trim()) return "question is required";
  if (s.options.length < 2) return "need at least two options";
  if (s.options.some((o) => !o.label.trim())) return "every option needs a label";
  if (!s.trigger_options.length) return "select at least one trigger option";
  if (s.trigger_options.length === s.options.length) return "at least one option must be a non-trigger option";
  return null;
}

export function MonitorSpecEditor({ spec, errors, disabled, onChange }: Props) {
  const set = (patch: Partial<MonitorSpec>) => onChange({ ...spec, ...patch });
  const isState = spec.event_semantics === "state";
  return (
    <section className="card spec" aria-label="Monitor spec" data-testid="spec-editor">
      <div className="row between">
        <h3>Compiled monitor <span className="pill">{spec.event_semantics}</span></h3>
        <span className="small muted mono">{spec.window_seconds}s window · {spec.stride_seconds}s stride · cooldown {spec.cooldown_seconds}s</span>
      </div>
      <label className="lbl">Question asked every tick</label>
      <input data-testid="spec-question" value={spec.question} disabled={disabled} onChange={(e) => set({ question: e.target.value })} />
      <label className="lbl">Context</label>
      <input value={spec.context ?? ""} disabled={disabled} placeholder="(none)" onChange={(e) => set({ context: e.target.value || null })} />
      <label className="lbl">Options (check = trigger{isState ? " → state" : ""})</label>
      <ul className="options">
        {spec.options.map((o, i) => (
          <li key={o.id} className="row gap">
            <input type="checkbox" aria-label={`trigger ${o.id}`} disabled={disabled || isState}
              checked={spec.trigger_options.includes(o.id)}
              onChange={(e) => set({ trigger_options: e.target.checked ? [...spec.trigger_options, o.id] : spec.trigger_options.filter((x) => x !== o.id) })} />
            <span className="mono small optid">{o.id}</span>
            <input className="grow" value={o.label} disabled={disabled}
              onChange={(e) => set({ options: spec.options.map((x, j) => (j === i ? { ...x, label: e.target.value } : x)) })} />
            {isState && spec.state_schema?.option_states[o.id] && <span className="pill">{spec.state_schema.option_states[o.id]}</span>}
          </li>
        ))}
      </ul>
      {errors && <div className="error" role="alert" data-testid="spec-error">{errors}</div>}
    </section>
  );
}
