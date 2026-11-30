# TypeSafe cost budget
import contextlib
import fcntl
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config as C

# Budget files
BUDGET = Path(os.getenv("VA_BUDGET_FILE", C.DATA / "budget.json"))
LOCK = Path(str(BUDGET) + ".lock")


# Current time
def _now():
    return datetime.now(timezone.utc)


# Budget lock
@contextlib.contextmanager
def _locked():
    with open(LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# Load the budget
def _load():
    if not BUDGET.exists():
        return {"limit": float(os.getenv("VA_BUDGET_LIMIT", 18)), "spent": 0, "reserved": {}, "history": []}
    with open(BUDGET, encoding="utf-8") as f:
        return json.load(f)


# Save the budget
def _save(d):
    t = BUDGET.with_name(f"{BUDGET.name}.{os.getpid()}.tmp")
    with open(t, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(t, BUDGET)


# Reservation amount
def _amount(v):
    return float(v["amount"]) if isinstance(v, dict) else float(v)


# Remaining balance
def remaining(d=None):
    if d is None:
        d = _load()
    return round(d["limit"] - d["spent"] - sum(_amount(v) for v in d["reserved"].values()), 6)


# Reserve the cost
def reserve(amount, note=""):
    with _locked():
        d = _load()
        if amount > remaining(d):
            return None
        x = _now()
        rid = x.strftime("%Y%m%dT%H%M%S%f")
        d["reserved"][rid] = {"amount": amount, "note": note, "ts": x.isoformat(timespec="seconds")}
        _save(d)
    return rid


# Settle a reservation
def settle(rid, actual, note=""):
    with _locked():
        d = _load()
        v = d["reserved"].pop(rid, 0.0)
        d["spent"] += actual
        d["history"].append({"id": rid, "reserved": _amount(v), "actual": actual,
                             "note": note or (v.get("note", "") if isinstance(v, dict) else ""),
                             "ts": _now().isoformat(timespec="seconds")})
        _save(d)
    return remaining(d)


# Release stale reservations
def release_stale(hours=6):
    n = 0
    with _locked():
        d = _load()
        x = _now()
        for rid, v in list(d["reserved"].items()):
            try:
                if isinstance(v, dict) and v.get("ts"):
                    t = datetime.fromisoformat(v["ts"])
                else:
                    t = datetime.strptime(rid, "%Y%m%dT%H%M%S%f")
                if t.tzinfo is None:
                    t = t.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if x - t > timedelta(hours=hours):
                d["reserved"].pop(rid)
                r = v.get("note", "") if isinstance(v, dict) else ""
                d["history"].append({"id": rid, "reserved": _amount(v), "actual": 0,
                                     "note": f"stale: {(x - t).total_seconds() / 3600:.1f}h" + (f" · {r}" if r else ""),
                                     "ts": x.isoformat(timespec="seconds")})
                n += 1
        if n:
            _save(d)
    return n


# Budget status
def status():
    d = _load()
    return {"limit": d["limit"], "spent": round(d["spent"], 6),
            "reserved": round(sum(_amount(v) for v in d["reserved"].values()), 6),
            "remaining": remaining(d), "n_reserved": len(d["reserved"])}
