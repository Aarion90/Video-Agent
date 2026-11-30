# Event log
import json
from datetime import datetime, timezone

from . import config as C


# Log an event
def log_event(kind, **k):
    d = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind, **k}
    C.LOGS.mkdir(parents=True, exist_ok=True)
    with open(C.LOGS / "decisions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return d
