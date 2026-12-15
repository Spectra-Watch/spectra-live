export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

function describe(err: unknown): string {
  if (typeof err === "string") return err;
  if (Array.isArray(err)) return err.map((e) => `${(e.loc ?? []).join(".")}: ${e.msg}`).join("; ");
  return JSON.stringify(err);
}

export async function api<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const { json, ...rest } = init ?? {};
  const res = await fetch(path, {
    credentials: "same-origin",
    ...rest,
    headers: json !== undefined ? { "Content-Type": "application/json" } : rest.headers,
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { const b = await res.json(); msg = describe(b.error ?? b.detail ?? b); } catch { /* not json */ }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export function uploadFile(file: File, onProgress: (f: number) => void): Promise<any> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/uploads");
    xhr.withCredentials = true;
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body: any = {};
      try { body = JSON.parse(xhr.responseText); } catch { /* ignore */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new ApiError(xhr.status, describe(body.error ?? body.detail ?? xhr.statusText)));
    };
    xhr.onerror = () => reject(new ApiError(0, "network error during upload"));
    const fd = new FormData();
    fd.append("file", file);
    xhr.send(fd);
  });
}

export const fmt = (ms: number | null | undefined) => {
  if (ms == null || !isFinite(ms)) return "--:--";
  const s = Math.max(0, ms / 1000);
  return `${Math.floor(s / 60).toString().padStart(2, "0")}:${(s % 60).toFixed(1).padStart(4, "0")}`;
};
