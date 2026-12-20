# Spectra-Live

**Spectra-Live** is a proactive audio-visual assistant that you run on your own GPU.
Upload a video, say what you care about in plain language (for example *"Let me know if the
girls ask any hotel staff about where One Direction is staying"*), and Spectra-Live watches and
listens to the video and notifies you the moment it happens. Every notification is grounded in an
evidence clip.

This repository is the installable demo of the paper
*Spectra-Live: Audiovisual Decision Modeling for Efficient Proactive Omnimodal Assistance*.

| | |
|---|---|
| Project page | https://spectra-watch.github.io |
| Demo Video | https://youtu.be/GhABTu6O_cA |
| Demo Page (no install needed) | https://huggingface.co/spaces/puneetUMD/Spectra-Watch |
| Model | [`puneetUMD/Spectra-30B-A3B`](https://huggingface.co/puneetUMD/Spectra-30B-A3B) |
| Benchmark | [`puneetUMD/OmniDecisionBench`](https://huggingface.co/datasets/puneetUMD/OmniDecisionBench) |

![Spectra-Live: live option probabilities, verified notification, event timeline and cost budget](docs/screenshot.jpg)

## How it works

```
 instruction ──► Gemini (once) ──► monitor spec: question + options, e.g.
                                   "asking staff about 1D" | "unrelated" | "none" | "unknown"
 video ──► 8 s rolling audio+video window every 2 s ──► Spectra-30B-A3B (local GPU, System 1)
           one forward pass ──► calibrated option probabilities
                                   │  trigger probability ≥ threshold
                                   ▼
             Gemini verifier on the evidence clip only (optional, System 2)
                                   │  confirmed
                                   ▼
                         notification + timeline event
```

* **Spectra-30B-A3B** (Qwen3-Omni-30B-A3B Thinker, fine-tuned) runs locally. It scores the
  current audio-visual window against the options in a single forward pass. No text is
  generated, and a decision takes about 0.6 s on an A100.
* **Gemini** is called once to compile your instruction into a monitor spec. Only if you enable
  the verifier, and consent, it is also called with the short evidence clip of each candidate
  event. Continuous perception never leaves your machine, which is where the large API-cost
  reduction comes from.
* The web UI shows the video and the live option probabilities. It also shows the trigger
  threshold, verifier decisions and their reasoning, the event timeline and a running
  cost/latency budget. Every run can be exported as a JSON or CSV trace.

## Requirements

| | |
|---|---|
| OS | Linux (tested on Ubuntu 22.04) |
| GPU | NVIDIA, **≥ 66 GB of GPU memory in total** for the bf16 weights: one 80 GB GPU (A100/H100), or two 48 GB GPUs with `--device auto` |
| CUDA driver | one supported by your PyTorch build (tested: torch 2.15.0 + CUDA 13.2) |
| Disk | ~70 GB for the model weights (Hugging Face cache) plus space for uploads |
| Python | 3.10–3.12 (tested: 3.11) |
| ffmpeg | on `PATH` (`sudo apt install ffmpeg`, or `conda install -c conda-forge ffmpeg`) |
| Gemini API key | from [Google AI Studio](https://aistudio.google.com/apikey); a run costs fractions of a cent |
| Hugging Face account | the model is gated: accept its terms once at [huggingface.co/puneetUMD/Spectra-30B-A3B](https://huggingface.co/puneetUMD/Spectra-30B-A3B) |

There is no quantized or CPU mode. If you do not have the GPU, the
[recorded showcase](https://huggingface.co/spaces/puneetUMD/Spectra-Watch) shows the same
interface on curated clips.

## Quick start

```bash
# 1. Get the code and install it into a fresh virtual environment
git clone https://github.com/Spectra-Watch/spectra-live.git
cd spectra-live
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e .
#    If your driver needs a specific CUDA build of PyTorch, install torch first, e.g.
#    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Add your Gemini API key
cp .env.example .env
#    then edit .env and set GEMINI_API_KEY=...

# 3. Log in to Hugging Face (after accepting the model terms on the model page)
hf auth login            # or: export HF_TOKEN=hf_...

# 4. Check the setup: GPU, ffmpeg, Gemini key and model access
spectra-live doctor

# 5. Download the weights once (~64 GB; set HF_HOME to put them on a large disk)
spectra-live download

# 6. Start the app, then open http://localhost:8000
spectra-live serve                    # one 80 GB GPU
spectra-live serve --device auto      # spread over all visible GPUs (e.g. 2x48 GB)
```

On a remote GPU server, forward the port first: `ssh -L 8000:localhost:8000 user@server`.
Then open http://localhost:8000 in your local browser.

Loading the model takes about 1–2 minutes after the download. The badge in the top bar
changes from *loading Spectra…* to **live gate ready**.

## Using the app

1. **Upload a video** (MP4, WebM or MOV; up to 500 MB and 20 minutes by default). Tick the
   storage notice first. Videos with an audio track use both audio and video.
2. **Type an instruction** and press **Compile monitor**. Gemini turns it into a monitor spec: a
   question, the options, and which options trigger a notification. You can edit the spec
   (options, window/stride, threshold, cooldown) before starting.
3. **Start monitoring** and press play. Decisions are causal: each one uses only the last 8 s
   of audio and video before its timestamp. The panel on the right shows the option
   probabilities. When the trigger probability crosses the threshold, a candidate event is
   raised.
4. **Optional verifier.** Tick the consent box (evidence clips are sent to Google), then
   switch the verifier from *local-only* to *verify with Gemini*. Each candidate event is then checked by Gemini on its evidence
   clip before you are notified, which removes most false alarms. Without it, Spectra notifies
   on its own (local only, $0).
5. Adjust the **threshold** or **speed** (1×/2×/4×) live, click timeline events to replay
   their evidence, and **export** the trace (JSON/CSV).

At 2× and 4× the gate may skip ticks it cannot finish in real time. These are marked as
`skipped_tick` in the trace.

## Configuration

Set these in `.env` (loaded automatically from the working directory, or pass
`--env-file path`) or as environment variables. Environment variables take precedence.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | — | Your Gemini API key (`GOOGLE_API_KEY` is also accepted) |
| `SPECTRA_GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model for the compiler and the verifier |
| `SW_APP_MAX_SPEND_USD` | `5` | Hard cap on Gemini spend, tracked in `SPECTRA_HOME`; calls beyond it are refused |
| `SPECTRA_MODEL` | `puneetUMD/Spectra-30B-A3B` | Hub repo id or local directory of the merged Spectra weights |
| `SPECTRA_BASE_MODEL`, `SPECTRA_ADAPTER` | unset | Exact-reproduction mode (see below) |
| `SW_GATE_DEVICE` | `cuda:0` | `cuda:N`, or `auto` to spread the model over all visible GPUs (same as `--device`) |
| `HF_HOME` | `~/.cache/huggingface` | Where the weights are cached |
| `HF_TOKEN` | — | Hugging Face token (alternative to `hf auth login`) |
| `SPECTRA_HOME` | `~/.cache/spectra-live` | Uploads, Gemini response cache and usage ledger |
| `SW_MAX_UPLOAD_MB` / `SW_MAX_DURATION_S` / `SW_UPLOAD_TTL_H` | `500` / `1200` / `24` | Upload limits and retention |

`spectra-live serve --help` lists the server options: `--host`, `--port`, `--device` and
`--no-preload`. With `--no-preload` the model is loaded only when you click *load live gate*.

### Exact-reproduction mode

By default the app loads the merged bf16 weights, a single download. The numbers reported in
the paper were produced with the LoRA adapter applied to the original base model. To use that
configuration, which also enables scoring with the untuned base, set:

```bash
SPECTRA_BASE_MODEL=Qwen/Qwen3-Omni-30B-A3B-Instruct
SPECTRA_ADAPTER=puneetUMD/Spectra-30B-A3B:adapter
```

The base model is about 66 GB. We checked both modes against the recorded benchmark traces
(24 decisions on 4 clips):

- **Adapter mode** reproduces them exactly.
- **Merged weights** agree on every predicted option; probabilities differ by a median of 0.02
  (bf16 rounding of the merge).

## Cost and privacy

* Spectra runs entirely on your machine. Uploaded videos stay in `SPECTRA_HOME`. They are
  deleted when you click *delete now*, or automatically after 24 h.
* Gemini receives the instruction text (to compile it). Only with the verifier enabled and
  consent given does it also receive the short evidence clips of candidate events: re-encoded
  at 360p and 4 fps, never including media after the decision time.
* Costs are estimated from published prices (`spectra_live/prices.yaml`) and shown live in the
  UI. In our tests, compiling an instruction cost about $0.001, and a one-minute video with
  verification cost under $0.01. Gemini responses are cached, so repeated runs on the same clip
  and spec are free.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `GatedRepoError` / `401` while downloading | Accept the terms on the [model page](https://huggingface.co/puneetUMD/Spectra-30B-A3B), then `hf auth login` or set `HF_TOKEN` |
| `CUDA out of memory` while loading | The bf16 weights need ~66 GB. Use `--device auto` with several GPUs, and make sure no other process holds GPU memory |
| Badge stays on *gate not loaded* / red banner | `spectra-live serve` prints the loading error; run `spectra-live doctor` |
| `Compile failed` with 401/403 | Check `GEMINI_API_KEY` |
| `Compile failed` with 402/429 | Your Gemini project is out of credits or rate limited (see AI Studio billing) |
| `Compile failed` with 404 model not found | Set `SPECTRA_GEMINI_MODEL` to a model available to your key |
| `app API budget exhausted` | Raise `SW_APP_MAX_SPEND_USD`, or use a new `SPECTRA_HOME` |
| Upload rejected | Needs ffmpeg on `PATH`, a supported container (MP4/MOV/WebM) and the size/duration limits above |
| Many `skipped_tick` events | The GPU cannot keep up at the chosen speed; use 1× |

## Development

```
spectra_live/
  api.py            FastAPI app: sessions, uploads, compile, runs (WebSocket event stream), static UI
  model_worker.py   loads Spectra once; scores one window -> option probabilities
  scorer.py         prompt and audio-visual encoding identical to training/evaluation
  rolling_buffer.py causal audio/video reader (8 s windows, 4 fps, 16 kHz)
  trigger_policy.py threshold / release / cooldown state machine
  replay.py         run engine: policy, verifier dispatch, notifications, budget
  compiler.py       Gemini instruction -> MonitorSpec
  delegate.py       Gemini verifier on causal evidence clips
  usage_tracker.py  spend ledger and hard cap
  static/           prebuilt web UI (source in frontend/)
```

To rebuild the UI after editing `frontend/` (Node 18+):

```bash
cd frontend && npm ci && npm run build      # writes to spectra_live/static
```

For UI development with hot reload, run `spectra-live serve` and `npm run dev` in `frontend/`.
Then open http://localhost:5173; API calls are proxied to port 8000.

## License and citation

The code is licensed under Apache-2.0 (see `LICENSE`). The model weights are covered by the
model card's license and notices. Please do not upload media you have no right to process.

```bibtex
@misc{mathur_spectralive,
  title        = {Spectra-Live: Audiovisual Decision Modeling for Efficient Proactive Omnimodal Assistance},
  author       = {Mathur, Puneet and Manocha, Dinesh},
  note         = {NAACL System Demonstrations},
  howpublished = {\url{https://github.com/Spectra-Watch/spectra-live}}
}
```
