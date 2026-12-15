"""spectra-live command line: download | doctor | serve."""

import argparse
import os
import shutil
import sys
from pathlib import Path


def load_env(path: str | None):
    """Minimal .env loader (KEY=VALUE lines); existing environment variables win."""
    p = Path(path) if path else Path.cwd() / ".env"
    if not p.exists():
        if path:
            sys.exit(f"env file not found: {p}")
        return
    for line in p.read_text().splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if v and k not in os.environ:
            os.environ[k] = v


def cmd_download(_args):
    from .model_worker import model_paths

    weights, adapter = model_paths()
    print(f"model weights: {weights}")
    if adapter:
        print(f"adapter:       {adapter}")


def cmd_doctor(_args):
    ok = True

    def line(good, name, detail):
        nonlocal ok
        ok &= bool(good)
        print(f"[{'ok' if good else '!!'}] {name}: {detail}")

    line(sys.version_info >= (3, 10), "python", sys.version.split()[0])
    line(shutil.which("ffmpeg"), "ffmpeg", shutil.which("ffmpeg") or "not found on PATH (needed for uploads)")
    try:
        import torch

        if torch.cuda.is_available():
            gpus = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
            total = sum(g.total_memory for g in gpus) / 2**30
            desc = ", ".join(f"{g.name} {g.total_memory / 2**30:.0f} GiB" for g in gpus)
            line(total >= 70, "gpu", f"{desc} (Spectra needs ~66 GiB of GPU memory in bf16)")
        else:
            line(False, "gpu", "CUDA not available")
        line(True, "torch", torch.__version__)
    except ImportError:
        line(False, "torch", "not installed")
    import transformers

    line(hasattr(transformers, "Qwen3OmniMoeThinkerForConditionalGeneration"), "transformers",
         f"{transformers.__version__} (needs Qwen3-Omni support)")  # fmt: skip
    from .credentials import api_key

    key = api_key("gemini")
    line(key, "GEMINI_API_KEY", "set" if key else "missing (needed to compile instructions)")
    if key and not _args.offline:
        try:
            from google import genai

            from .compiler import MODEL

            client = genai.Client(api_key=key)
            r = client.models.generate_content(model=MODEL, contents="Reply with OK.")
            line(True, "gemini", f"{MODEL} answered: {(r.text or '').strip()[:20]!r}")
        except Exception as exc:  # noqa: BLE001
            line(False, "gemini", f"{type(exc).__name__}: {str(exc)[:200]}")
    from .model_worker import ADAPTER, BASE_MODEL, MODEL as SPECTRA

    line(True, "spectra", f"{BASE_MODEL} + {ADAPTER}" if BASE_MODEL and ADAPTER else SPECTRA)
    for ref in ([BASE_MODEL, ADAPTER.split(":")[0]] if BASE_MODEL and ADAPTER else [SPECTRA]):
        if Path(ref).expanduser().exists():
            continue
        try:
            from huggingface_hub import auth_check

            auth_check(ref, token=os.environ.get("HF_TOKEN"))
            line(True, "hf access", f"{ref} is accessible")
        except Exception as exc:  # noqa: BLE001
            line(False, "hf access", f"{ref}: {type(exc).__name__}. Accept the model terms at "
                 f"https://huggingface.co/{ref} and run `hf auth login` (or set HF_TOKEN)")  # fmt: skip
    from .api import APP_DIR

    line(True, "data dir", APP_DIR)
    sys.exit(0 if ok else 1)


def cmd_serve(args):
    os.environ["SW_GATE_DEVICE"] = args.device or os.environ.get("SW_GATE_DEVICE", "cuda:0")
    os.environ.setdefault("SW_GATE_PRELOAD", "0" if args.no_preload else "1")
    import uvicorn

    from .credentials import api_key

    if not api_key("gemini"):
        print("warning: GEMINI_API_KEY is not set; instructions cannot be compiled", file=sys.stderr)
    print(f"Spectra-Live: open http://{'localhost' if args.host in ('0.0.0.0', '127.0.0.1') else args.host}:{args.port}")
    uvicorn.run("spectra_live.api:app", host=args.host, port=args.port, log_level="info")


def main(argv=None):
    ap = argparse.ArgumentParser("spectra-live", description=__doc__)
    ap.add_argument("--env-file", help="KEY=VALUE file to load (default: ./.env if present)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download Spectra weights from the Hugging Face Hub (~64 GB)")
    d = sub.add_parser("doctor", help="check GPU, ffmpeg, Gemini key and model settings")
    d.add_argument("--offline", action="store_true", help="skip the Gemini test call")
    s = sub.add_parser("serve", help="start the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--device", help="cuda:0 (default) or auto to spread the model over all visible GPUs")
    s.add_argument("--no-preload", action="store_true", help="load the model only when requested from the UI")
    args = ap.parse_args(argv)
    load_env(args.env_file)
    {"download": cmd_download, "doctor": cmd_doctor, "serve": cmd_serve}[args.cmd](args)


if __name__ == "__main__":
    main()
