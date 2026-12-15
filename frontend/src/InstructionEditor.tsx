import { useState } from "react";
import { fmt } from "./api";
import type { Demo, Health, Upload } from "./types";

interface Props {
  demos: Demo[]; demoId: string | null; upload: Upload | null; health: Health | null;
  instruction: string; semantics: string; compileInfo: string | null; busy: boolean; disabled: boolean;
  uploadProgress: number | null;
  onDemo: (id: string) => void;
  onUpload: (f: File) => void;
  onDeleteUpload: () => void;
  onInstruction: (s: string) => void;
  onSemantics: (s: string) => void;
  onCompile: () => void;
}

export function InstructionEditor(p: Props) {
  const [ack, setAck] = useState(false);
  const demo = p.demos.find((d) => d.id === p.demoId);
  return (
    <section className="card" aria-label="Monitoring instruction">
      <div className="row gap">
        {p.demos.length > 0 && <label className="grow">
          <span className="lbl">Curated clip</span>
          <select data-testid="demo-select" value={p.demoId ?? ""} disabled={p.disabled}
            onChange={(e) => e.target.value && p.onDemo(e.target.value)}>
            <option value="">— select a curated benchmark clip —</option>
            {p.demos.map((d) => (
              <option key={d.id} value={d.id}>{d.title} · {fmt(d.duration_ms)}{d.curation?.kind === "failure" ? " · failure example" : ""}</option>
            ))}
          </select>
        </label>}
        <div className="upload">
          <span className="lbl">{p.demos.length > 0 ? "or upload" : "Upload a video"} (MP4/WebM/MOV ≤ {p.health?.max_upload_mb ?? 500} MB, ≤ {Math.round((p.health?.max_duration_s ?? 1200) / 60)} min)</span>
          <div className="row gap">
            <label className="check small">
              <input type="checkbox" checked={ack} onChange={(e) => setAck(e.target.checked)} data-testid="upload-ack" />
              I understand the file is stored on this machine for ≤ {p.health?.upload_ttl_h ?? 24} h and never used for training.
            </label>
            <input type="file" accept="video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov" disabled={!ack || p.disabled}
              data-testid="upload-input" onChange={(e) => { const f = e.target.files?.[0]; if (f) p.onUpload(f); e.target.value = ""; }} />
          </div>
          {p.uploadProgress != null && <progress value={p.uploadProgress} max={1} data-testid="upload-progress" />}
          {p.upload && (
            <div className="small">
              {p.upload.filename} · {fmt(p.upload.duration_ms)} {p.upload.has_audio ? "· audio" : "· no audio"} ·
              expires {new Date(p.upload.expires_at * 1000).toLocaleString()}{" "}
              <button className="link" onClick={p.onDeleteUpload} data-testid="delete-upload">delete now</button>
            </div>
          )}
        </div>
      </div>
      {demo && (
        <p className="attribution small" data-testid="attribution">
          {demo.scenario} · Source: <a href={demo.source.url} target="_blank" rel="noreferrer">{demo.source.video_id}</a> via {demo.source.dataset} ({demo.source.license}). {demo.curation?.kind === "failure" ? "Failure example (frozen Spectra configuration missed or mis-fired on this clip). " : "Curated for demonstration; "}not a representative evaluation sample.
        </p>
      )}
      <label className="lbl" htmlFor="instruction">What should Spectra watch for?</label>
      <textarea id="instruction" data-testid="instruction" rows={2} value={p.instruction} disabled={p.disabled}
        onChange={(e) => p.onInstruction(e.target.value)} placeholder="e.g. Let me know when the officer mentions his badge number." />
      <div className="row gap">
        <select value={p.semantics} onChange={(e) => p.onSemantics(e.target.value)} aria-label="Monitor type" disabled={p.disabled}>
          <option value="auto">auto (from instruction)</option>
          <option value="edge">alert on events</option>
          <option value="state">track a state</option>
          <option value="sequential">step-by-step guidance</option>
        </select>
        <button className="btn" data-testid="compile" onClick={p.onCompile} disabled={p.busy || p.disabled || !p.instruction.trim() || (!p.demoId && !p.upload)}>
          {p.busy ? "Compiling…" : "Compile monitor"}
        </button>
        {p.compileInfo && <span className="small muted" data-testid="compile-info">{p.compileInfo}</span>}
      </div>
    </section>
  );
}
