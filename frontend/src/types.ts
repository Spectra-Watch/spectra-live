export interface Option { id: string; label: string }
export interface MonitorSpec {
  schema_version: string; monitor_id: string; instruction: string; question: string;
  options: Option[]; trigger_options: string[]; context: string | null;
  event_semantics: "edge" | "state" | "sequential"; window_seconds: number; stride_seconds: number;
  threshold: number; release_threshold: number; cooldown_seconds: number;
  reasoning_instruction: string; state_schema: { states: string[]; option_states: Record<string, string> } | null;
}
export interface Source { dataset: string; video_id: string; url: string; license: string; attribution: string }
export interface ComparisonTrace {
  system: string; label: string; notifications: { t_sec: number; message: string }[];
  api_usd: number | null; delegations: number | null; note: string; run_tag?: string;
}
export interface Demo {
  id: string; title: string; scenario: string; instruction: string; category: string;
  duration_ms: number; start_ms: number; source: Source; spec: MonitorSpec;
  context?: Record<string, unknown>;
  recorded?: { trace: string; revision: string; note: string };
  curation?: { kind: "success" | "failure"; note: string };
  comparison?: { split: string; tags: string[]; traces: ComparisonTrace[] };
}
export interface Upload {
  upload_id: string; filename: string; duration_ms: number; has_audio: boolean; expires_at: number; size_bytes: number;
}
export interface Envelope {
  run_id: string; seq: number; kind: string; media_ts_ms: number; wall_ts_ms: number;
  payload: Record<string, any>;
}
export interface Budget {
  local_decisions: number; frontier_invocations: number; delegation_rate: number;
  media_s_processed: number; media_s_transmitted: number; gpu_s: number | null; recorded_gate_s: number | null;
  gate_latency_ms_p50: number | null; reasoner_latency_ms_p50: number | null; api_cost_usd: number;
  api_cost_basis: string; confirmed: number; rejected: number; uncertain: number; errors: number;
  app_spent_usd: number; app_cap_usd: number;
}
export interface RunSummary {
  run_id: string; status: string; position_ms: number; start_ms: number; duration_ms: number;
  gate: "live" | "recorded"; gate_revision: string | null; threshold: number; delegate: boolean; speed: number;
  spec: MonitorSpec; last_seq: number;
}
export interface Health {
  ok: boolean; gate: { mode: string; live_loaded: boolean; loading: boolean; error: string | null; revision: string | null };
  app_spent_usd: number; app_cap_usd: number; max_upload_mb: number; max_duration_s: number; upload_ttl_h: number;
}
