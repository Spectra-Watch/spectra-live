import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { fmt } from "./api";

export interface PlayerHandle { playRange: (startMs: number, endMs: number) => void; pause: () => void }

interface Props {
  src: string | null;
  speed: number;
  canControl: boolean;
  causalMs: number | null;
  evidence: { start: number; end: number } | null;
  stride: number; window: number;
  onPlay: (ms: number) => void;
  onPause: (ms: number) => void;
  onSeek: (ms: number) => void;
  onSpeed: (s: number) => void;
}

export const VideoPlayer = forwardRef<PlayerHandle, Props>(function VideoPlayer(p, ref) {
  const v = useRef<HTMLVideoElement>(null);
  const [t, setT] = useState(0);
  const [dur, setDur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [vol, setVol] = useState(0.8);
  const [review, setReview] = useState<{ start: number; end: number } | null>(null);

  useImperativeHandle(ref, () => ({
    playRange(start, end) {
      const el = v.current; if (!el) return;
      if (!el.paused) { el.pause(); p.onPause(el.currentTime * 1000); }
      setReview({ start, end });
      el.currentTime = start / 1000;
      el.play();
    },
    pause() { v.current?.pause(); },
  }));

  useEffect(() => { if (v.current) v.current.playbackRate = p.speed; }, [p.speed, p.src]);
  useEffect(() => { if (v.current) v.current.volume = vol; }, [vol]);
  useEffect(() => { setT(0); setPlaying(false); setReview(null); }, [p.src]);

  const toggle = () => {
    const el = v.current; if (!el || !p.canControl) return;
    if (el.paused) { setReview(null); el.play(); p.onPlay(el.currentTime * 1000); }
    else { el.pause(); p.onPause(el.currentTime * 1000); }
  };
  const seek = (ms: number) => {
    const el = v.current; if (!el) return;
    el.currentTime = ms / 1000;
    setReview(null);
    p.onSeek(ms);
  };

  return (
    <div className="player" data-testid="player">
      <div className="video-wrap">
        {p.src ? (
          <video
            ref={v} src={p.src} preload="auto" playsInline data-testid="video"
            onTimeUpdate={(e) => {
              const el = e.currentTarget; setT(el.currentTime * 1000);
              if (review && el.currentTime * 1000 >= review.end) { el.pause(); }
            }}
            onLoadedMetadata={(e) => setDur(e.currentTarget.duration * 1000)}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => { setPlaying(false); p.onPause(dur); }}
          />
        ) : <div className="video-empty">Upload a video to start</div>}
        {review && <div className="review-badge">Evidence clip {fmt(review.start)}–{fmt(review.end)} (monitoring paused)</div>}
      </div>
      <div className="controls">
        <button className="btn icon" onClick={toggle} disabled={!p.canControl || !p.src} aria-label={playing ? "Pause" : "Play"} data-testid="play">
          {playing ? "❚❚" : "▶"}
        </button>
        <span className="mono time" data-testid="time">{fmt(t)} / {fmt(dur)}</span>
        <input
          className="seek" type="range" min={0} max={dur || 1} step={100} value={t} aria-label="Seek"
          disabled={!p.canControl || !p.src} data-testid="seek"
          onChange={(e) => seek(Number(e.target.value))}
        />
        <label className="vol">🔊<input type="range" min={0} max={1} step={0.05} value={vol} aria-label="Volume"
          onChange={(e) => setVol(Number(e.target.value))} /></label>
        <select value={p.speed} aria-label="Playback speed" disabled={!p.canControl} data-testid="speed"
          onChange={(e) => p.onSpeed(Number(e.target.value))}>
          <option value={1}>1× real time</option>
          <option value={2}>2× accelerated</option>
          <option value={4}>4× accelerated</option>
        </select>
      </div>
      <div className="causal mono">
        <span>{p.window}s context · {p.stride}s stride · 4 FPS</span>
        <span>causal inference @ <b data-testid="causal-ts">{fmt(p.causalMs)}</b></span>
        <span>evidence [{fmt(p.evidence?.start)} – {fmt(p.evidence?.end)}]</span>
        {p.speed > 1 && <span className="warn">accelerated replay</span>}
      </div>
    </div>
  );
});
