"""API usage ledger and concurrency-safe hard budget.

Every paid call reserves a conservative estimate before it is made; the call is
refused (BudgetExceeded) when spent + outstanding reservations + estimate would
exceed ``max_api_spend_usd``. After the call the reservation is settled with the
cost computed from the provider-reported usage. State lives in a JSON file guarded
by a file lock, so threads and processes share one budget. Reservations left by a
dead process are charged in full on recovery (conservative), never dropped.
"""

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import yaml
from filelock import FileLock

PRICES = Path(__file__).resolve().parent / "prices.yaml"


class BudgetExceeded(RuntimeError):
    pass


def load_prices(path: Path = PRICES) -> dict:
    return yaml.safe_load(path.read_text())


def cost_usd(prices: dict, model: str, usage: dict) -> float | None:
    """usage = {"input": {modality: tokens}, "cached_input": {...}, "output": {...}}."""
    table = prices["models"].get(model)
    if table is None:
        return None
    total = 0.0
    for kind in ("input", "cached_input", "output"):
        for modality, n in (usage.get(kind) or {}).items():
            if not n:
                continue
            rate = table.get(kind, {}).get(modality)
            if rate is None:
                return None
            total += n * rate / 1e6
    return total


@dataclass
class Reservation:
    id: str
    model: str
    estimate_usd: float
    purpose: str


class UsageTracker:
    def __init__(self, root: Path, max_api_spend_usd: float, prices: dict | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cap = float(max_api_spend_usd)
        self.prices = prices or load_prices()
        self.state_path = self.root / "budget_state.json"
        self.ledger_path = self.root / "usage.jsonl"
        self.lock = FileLock(str(self.root / "budget.lock"))
        with self.lock:
            self._recover()

    def _read(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"spent_usd": 0.0, "unknown_cost_calls": 0, "reservations": {}}

    def _write(self, state: dict):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, self.state_path)

    def _append(self, record: dict):
        with self.ledger_path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def _recover(self):
        state = self._read()
        for rid, r in list(state["reservations"].items()):
            if not _alive(r["pid"]):
                state["spent_usd"] += r["estimate_usd"]
                del state["reservations"][rid]
                self._append({**r, "id": rid, "event": "orphan_charged",
                              "cost_usd": r["estimate_usd"], "ts": time.time()})  # fmt: skip
        self._write(state)

    def snapshot(self) -> dict:
        with self.lock:
            s = self._read()
        reserved = sum(r["estimate_usd"] for r in s["reservations"].values())
        return {"cap_usd": self.cap, "spent_usd": round(s["spent_usd"], 6),
                "reserved_usd": round(reserved, 6),
                "remaining_usd": round(self.cap - s["spent_usd"] - reserved, 6),
                "unknown_cost_calls": s["unknown_cost_calls"]}  # fmt: skip

    def reserve(self, model: str, estimate_usd: float, purpose: str) -> Reservation:
        if estimate_usd < 0:
            raise ValueError("negative estimate")
        with self.lock:
            s = self._read()
            reserved = sum(r["estimate_usd"] for r in s["reservations"].values())
            if s["spent_usd"] + reserved + estimate_usd > self.cap + 1e-12:
                raise BudgetExceeded(
                    f"cap ${self.cap:.2f}: spent ${s['spent_usd']:.4f}, reserved "
                    f"${reserved:.4f}, requested ${estimate_usd:.4f} ({purpose})"
                )
            rid = uuid.uuid4().hex
            s["reservations"][rid] = {"model": model, "estimate_usd": estimate_usd,
                                      "purpose": purpose, "pid": os.getpid(),
                                      "ts": time.time()}  # fmt: skip
            self._write(s)
        return Reservation(rid, model, estimate_usd, purpose)

    def settle(self, res: Reservation, usage: dict | None, meta: dict | None = None) -> float:
        """Charge actual cost from usage; unknown usage charges the full estimate."""
        cost = cost_usd(self.prices, res.model, usage) if usage is not None else None
        with self.lock:
            s = self._read()
            s["reservations"].pop(res.id, None)
            charged = cost if cost is not None else res.estimate_usd
            s["spent_usd"] += charged
            if cost is None:
                s["unknown_cost_calls"] += 1
            self._write(s)
            self._append({"id": res.id, "event": "settled", "model": res.model,
                          "purpose": res.purpose, "estimate_usd": res.estimate_usd,
                          "cost_usd": cost, "charged_usd": charged, "usage": usage,
                          "pricing_version": self.prices["pricing_version"],
                          "meta": meta or {}, "ts": time.time()})  # fmt: skip
        return charged


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
