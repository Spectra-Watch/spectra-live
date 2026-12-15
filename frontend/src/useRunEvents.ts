import { useEffect, useRef, useState } from "react";
import type { Envelope } from "./types";

export type Conn = "idle" | "connecting" | "open" | "retrying";

/** Subscribes to WS /runs/{id}/events; on reconnect replays from the last seq and never
 *  renders an event twice (events are keyed by their monotonic seq). */
export function useRunEvents(runId: string | null) {
  const [events, setEvents] = useState<Envelope[]>([]);
  const [conn, setConn] = useState<Conn>("idle");
  const lastSeq = useRef(0);

  useEffect(() => {
    setEvents([]);
    lastSeq.current = 0;
    if (!runId) { setConn("idle"); return; }
    let ws: WebSocket | null = null;
    let closed = false;
    let retry: number | undefined;
    let buffer: Envelope[] = [];
    let flush: number | undefined;

    const connect = () => {
      setConn((c) => (c === "open" ? "retrying" : c === "idle" ? "connecting" : c));
      const proto = location.protocol === "https:" ? "wss" : "ws";
      ws = new WebSocket(`${proto}://${location.host}/runs/${runId}/events?after_seq=${lastSeq.current}`);
      ws.onopen = () => setConn("open");
      ws.onmessage = (m) => {
        const e: Envelope = JSON.parse(m.data);
        if (e.seq <= lastSeq.current) return;
        lastSeq.current = e.seq;
        buffer.push(e);
        if (flush === undefined) {
          flush = window.setTimeout(() => {
            const batch = buffer;
            buffer = [];
            flush = undefined;
            setEvents((prev) => prev.concat(batch));
          }, 50);
        }
      };
      ws.onclose = () => {
        if (closed) return;
        setConn("retrying");
        retry = window.setTimeout(connect, 1000);
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(retry);
      window.clearTimeout(flush);
      ws?.close();
    };
  }, [runId]);

  return { events, conn };
}
