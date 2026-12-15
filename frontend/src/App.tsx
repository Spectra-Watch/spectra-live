import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, fmt, uploadFile } from "./api";
import { BudgetDashboard } from "./BudgetDashboard";
import { EventTimeline } from "./EventTimeline";
import { InstructionEditor } from "./InstructionEditor";
import { MonitorSpecEditor, validateSpec } from "./MonitorSpecEditor";
import { ProbabilityPanel } from "./ProbabilityPanel";
import { reasonItems, ReasoningPanel } from "./ReasoningPanel";
import type { Budget, Demo, Envelope, Health, MonitorSpec, RunSummary, Upload } from "./types";
import { useRunEvents } from "./useRunEvents";
import { type PlayerHandle, VideoPlayer } from "./VideoPlayer";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [online, setOnline] = useState(true);
  const [demos, setDemos] = useState<Demo[]>([]);
  const [demoId, setDemoId] = useState<string | null>(null);
  const [upload, setUpload] = useState<Upload | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [instruction, setInstruction] = useState("");
  const [semantics, setSemantics] = useState("auto");
  const [spec, setSpec] = useState<MonitorSpec | null>(null);
  const [compileInfo, setCompileInfo] = useState<string | null>(null);
  const [compileCost, setCompileCost] = useState<number | null>(null);
  const [compiling, setCompiling] = useState(false);
  const [run, setRun] = useState<RunSummary | null>(null);
  const [threshold, setThreshold] = useState(0.85);
  const [delegate, setDelegate] = useState(false);
  const [consent, setConsent] = useState(false);
  const [speed, setSpeed] = useState(1);
  const gatePref = "auto";
  const [error, setError] = useState<string | null>(null);
  const player = useRef<PlayerHandle>(null);
  const { events, conn } = useRunEvents(run?.run_id ?? null);

  const refreshHealth = useCallback(async () => {
    try { setHealth(await api<Health>("/health")); setOnline(true); } catch { setOnline(false); }
  }, []);
  useEffect(() => {
    api("/session", { method: "POST" }).catch(() => setOnline(false));
    api<Demo[]>("/demos").then(setDemos).catch((e) => setError(String(e.message)));
    refreshHealth();
    const h = window.setInterval(refreshHealth, 4000);
    return () => window.clearInterval(h);
  }, [refreshHealth]);

  const demo = demos.find((d) => d.id === demoId) ?? null;
  const mediaSrc = demo ? `/media/demo/${demo.id}` : upload ? `/media/upload/${upload.upload_id}` : null;
  const invalidate = () => {
    if (run) api(`/runs/${run.run_id}/control`, { method: "POST", json: { action: "stop" } }).catch(() => undefined);
    setRun(null);
  };

  const derived = useMemo(() => {
    let decision: Envelope | null = null, gateError: Envelope | null = null, budget: Budget | null = null;
    let lastTick: Envelope | null = null, lastNote: Envelope | null = null, finished = false;
    for (const e of events) {
      if (e.kind === "decision") decision = e;
      else if (e.kind === "error" && e.payload.where === "gate") gateError = e;
      else if (e.kind === "budget_update") budget = e.payload as Budget;
      else if (e.kind === "tick_started") lastTick = e;
      else if (e.kind === "notification") lastNote = e;
      else if (e.kind === "run_finished") finished = true;
      else if (e.kind === "config_changed" && (e.payload.action === "seek" || e.payload.action === "reset")) { decision = null; lastNote = null; }
    }
    return { decision, gateError, budget, lastTick, lastNote, finished, reasons: reasonItems(events) };
  }, [events]);

  const ctl = async (body: Record<string, unknown>) => {
    if (!run) return;
    try { await api(`/runs/${run.run_id}/control`, { method: "POST", json: body }); }
    catch (e) { setError((e as Error).message); }
  };

  const chooseDemo = (id: string) => {
    invalidate();
    const d = demos.find((x) => x.id === id)!;
    setDemoId(id); setUpload(null); setInstruction(d.instruction); setSpec(null); setCompileInfo(null); setCompileCost(null);
  };
  const doUpload = async (f: File) => {
    setError(null); setUploadProgress(0);
    try {
      const u = await uploadFile(f, setUploadProgress);
      invalidate(); setUpload(u); setDemoId(null); setSpec(null); setInstruction("");
    } catch (e) { setError(`Upload rejected: ${(e as Error).message}`); }
    finally { setUploadProgress(null); }
  };
  const deleteUpload = async () => {
    if (!upload) return;
    invalidate();
    await api(`/uploads/${upload.upload_id}`, { method: "DELETE" }).catch((e) => setError(e.message));
    setUpload(null); setSpec(null);
  };
  const compile = async () => {
    setCompiling(true); setError(null); invalidate();
    try {
      const r = await api<any>("/compile", { method: "POST", json: { instruction, semantics, demo_id: demoId } });
      setSpec(r.spec);
      setCompileCost(r.cost_usd ?? null);
      setCompileInfo(r.source ? `${r.source}` : `${r.model ?? "compiler"} · ${r.attempts} call(s) · ${r.cost_usd != null ? `$${r.cost_usd.toFixed(4)}` : "cost unavailable"}${r.cached ? " · cached" : ""}`);
    } catch (e) { setError(`Compile failed: ${(e as Error).message}`); }
    finally { setCompiling(false); }
  };
  const start = async () => {
    if (!spec) return;
    const v = validateSpec(spec);
    if (v) { setError(v); return; }
    setError(null);
    try {
      const r = await api<RunSummary>("/runs", { method: "POST", json: {
        source: demo ? { kind: "demo", id: demo.id } : { kind: "upload", id: upload!.upload_id },
        spec, threshold, delegate: delegate && consent, consent_third_party: consent, speed, gate: gatePref } });
      setRun(r);
    } catch (e) {
      const err = e as ApiError;
      setError(err.status === 409 ? `${err.message}. Click "load live gate" and wait until the badge shows "live gate ready".` : err.message);
    }
  };
  const editSpec = (s: MonitorSpec) => { if (run) invalidate(); setSpec(s); };
  const specErr = spec ? validateSpec(spec) : null;
  const canControl = online && !!run && conn === "open";
  const evidence = derived.lastTick ? { start: derived.lastTick.payload.evidence_start_ms, end: derived.lastTick.payload.evidence_end_ms } : null;

  const thrTimer = useRef<number>();
  const changeThreshold = (t: number) => {
    setThreshold(t);
    window.clearTimeout(thrTimer.current);
    thrTimer.current = window.setTimeout(() => ctl({ action: "threshold", value: t }), 250);
  };
  const changeDelegate = (v: boolean) => {
    setDelegate(v);
    if (run) ctl({ action: "delegation", value: v, consent_third_party: consent });
  };
  const changeConsent = (v: boolean) => {
    setConsent(v);
    if (!v && delegate) changeDelegate(false);
  };

  return (
    <div className="app">
      <header className="header">
        <div className="brand"><span className="logo">◉</span> Spectra-Live <a className="small" href="https://huggingface.co/spaces/puneetUMD/Spectra-Watch" target="_blank" rel="noreferrer" style={{ marginLeft: 10, fontWeight: 500 }}>recorded showcase ↗</a></div>
        <div className="row gap small">
          <span className="pill" data-testid="gate-badge" title={run?.gate_revision ?? health?.gate.revision ?? ""}>
            {run ? (run.gate === "recorded" ? "RECORDED Spectra decisions" : "LIVE Spectra gate") : health?.gate.live_loaded ? "live gate ready" : health?.gate.loading ? "loading Spectra (first run downloads ~64 GB)…" : health?.gate.error ? "gate failed to load" : "gate not loaded"}
          </span>
          <span className="mono muted">Spectra-30B-A3B</span>
          <span className={`conn ${online ? (run ? conn : "open") : "down"}`} data-testid="conn">
            {online ? (run ? (conn === "open" ? "connected" : conn) : "backend online") : "backend disconnected"}
          </span>
          {!online && <button className="btn small" onClick={refreshHealth}>retry</button>}
        </div>
      </header>
      {run?.gate === "recorded" && (
        <div className="banner" data-testid="recorded-banner">
          Probabilities are <b>recorded Spectra outputs</b> from the benchmark trace for exactly this clip and monitor
          ({run.gate_revision}); policy, reasoner and costs run live in this session.
        </div>
      )}
      {health?.gate.error && <div className="error banner" data-testid="gate-error">Spectra gate failed to load: {health.gate.error}</div>}
      {error && <div className="error banner" role="alert" data-testid="error">{error} <button className="link" onClick={() => setError(null)}>dismiss</button></div>}
      <main className="grid">
        <div className="col main">
          <div className="video-card card">
            <VideoPlayer ref={player} src={mediaSrc} speed={speed} canControl={canControl} causalMs={derived.decision?.media_ts_ms ?? null}
              evidence={evidence} window={spec?.window_seconds ?? 8} stride={spec?.stride_seconds ?? 2}
              onPlay={(ms) => ctl({ action: "play", position_ms: Math.round(ms) })}
              onPause={() => ctl({ action: "pause" })}
              onSeek={(ms) => ctl({ action: "seek", position_ms: Math.round(ms) })}
              onSpeed={(s) => { setSpeed(s); ctl({ action: "speed", value: s }); }} />
            {derived.lastNote && (
              <div className="toast" data-testid="toast">
                <b>Spectra</b> · {fmt(derived.lastNote.media_ts_ms)} — {derived.lastNote.payload.message}
              </div>
            )}
          </div>
          <InstructionEditor demos={demos} demoId={demoId} upload={upload} health={health} instruction={instruction}
            semantics={semantics} compileInfo={compileInfo} busy={compiling} disabled={!online} uploadProgress={uploadProgress}
            onDemo={chooseDemo} onUpload={doUpload} onDeleteUpload={deleteUpload}
            onInstruction={(s) => { setInstruction(s); if (spec) { setSpec(null); invalidate(); } }}
            onSemantics={setSemantics} onCompile={compile} />
          {spec && <MonitorSpecEditor spec={spec} errors={specErr} disabled={!online} onChange={editSpec} />}
          {spec && (
            <div className="row gap startbar">
              <button className="btn primary" data-testid="start" onClick={start} disabled={!online || !!specErr}>
                {run ? "Restart run" : "Start monitoring"}
              </button>
              <button className="btn" data-testid="reset" disabled={!canControl} onClick={() => { player.current?.pause(); ctl({ action: "reset" }); }}>Reset</button>
              {!health?.gate.live_loaded && <button className="btn small" onClick={() => api("/gate/load", { method: "POST" }).then(refreshHealth).catch((e) => setError(e.message))}>load live gate</button>}
              {run && <span className="small muted mono" data-testid="run-status">run {run.run_id} · {derived.finished ? "finished" : "active"}</span>}
            </div>
          )}
        </div>
        <div className="col side">
          <ProbabilityPanel spec={spec} decision={derived.decision} gateError={derived.gateError} waiting={!!run}
            threshold={threshold} disabled={!online} onThreshold={changeThreshold} />
          <ReasoningPanel items={derived.reasons} delegate={delegate} consent={consent} disabled={!online}
            onDelegate={changeDelegate} onConsent={changeConsent} />
        </div>
      </main>
      <EventTimeline events={events} durationMs={run?.duration_ms ?? demo?.duration_ms ?? upload?.duration_ms ?? 1}
        positionMs={derived.lastTick?.media_ts_ms ?? 0}
        onOpen={(e) => {
          const end = e.payload.evidence_end_ms ?? e.media_ts_ms;
          const startMs = e.payload.evidence_start_ms ?? Math.max(0, end - 8000);
          if (["trigger", "notification", "suppression", "delegation_completed"].includes(e.kind)) player.current?.playRange(startMs, end);
        }} />
      <BudgetDashboard budget={derived.budget} runId={run?.run_id ?? null} gate={run?.gate ?? null} revision={run?.gate_revision ?? null}
        demo={demo} compileCost={compileCost} mediaS={(derived.lastTick?.media_ts_ms ?? 0) / 1000 - (run?.start_ms ?? 0) / 1000} />
      <footer className="small muted footer">
        Spectra-Live research demo. Spectra runs on this machine's GPU; uploaded media stays on this machine and is deleted on request or after {health?.upload_ttl_h ?? 24} h.
        Only when you enable the verifier (with consent) are short evidence clips sent to the Gemini API with your own key.
      </footer>
    </div>
  );
}
