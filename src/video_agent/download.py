# Download audio
import contextlib
import fcntl
import json
import os
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from . import config as C
from .events import log_event


# Catalog paths
def _paths():
    CATALOG = C.DATA / "videos.jsonl"
    RAW = C.DATA / "raw"
    LOCK = Path(str(CATALOG) + ".lock")
    return CATALOG, RAW, LOCK


# Catalog lock
@contextlib.contextmanager
def _locked():
    LOCK = _paths()[2]
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# Load the catalog
def load_catalog():
    CATALOG = _paths()[0]
    m = {}
    if CATALOG.exists():
        for x in CATALOG.read_text(encoding="utf-8").splitlines():
            if x.strip():
                d = json.loads(x)
                m[d["id"]] = d
    return m


# Add to the catalog
def add_to_catalog(row):
    CATALOG = _paths()[0]
    with _locked():
        if row["id"] in load_catalog():
            return False
        with open(CATALOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return True


# Collect videos
def collect(topic, start_url=None, max_minutes=45, n=5, use_agents=True, deep=False, urls=None):
    from . import finder
    CATALOG, RAW, LOCK = _paths()
    t = time.time()
    if urls:
        r = {"path": "urls", "videos": [{"title": "", "url": u, "why": "user", "source": "user"} for u in urls]}
    else:
        r = finder.find_videos(topic, start_url, n=n, use_agents=use_agents, deep=deep)
    have = set(load_catalog())
    used, got, skipped = 0, [], []
    q = {"quiet": True, "no_warnings": True, "logger": finder.QuietLogger()}
    for v in r["videos"]:
        x = urlparse(v["url"]).hostname or ""
        if not any(x == d or x.endswith("." + d) for d in finder.ALLOWED):
            skipped.append({"url": v["url"], "reason": "domain"})
            continue
        try:
            with YoutubeDL(q) as y:
                i = y.extract_info(v["url"], download=False, process=False)
        except DownloadError:
            skipped.append({"url": v["url"], "reason": "unsupported"})
            continue
        dur = i.get("duration") or 0
        ratio = round(SequenceMatcher(None, (v.get("title") or "").lower(), (i.get("title") or "").lower()).ratio(), 2)
        if i["id"] in have:
            skipped.append({"url": v["url"], "id": i["id"], "reason": "exists"})
            continue
        if not dur or used + dur > max_minutes * 60:
            skipped.append({"url": v["url"], "id": i["id"], "reason": "duration", "minutes": round(dur / 60, 1)})
            continue
        try:
            with YoutubeDL({**q, "format": "bestaudio[ext=m4a]/bestaudio", "outtmpl": str(RAW / "%(id)s.%(ext)s"),
                            "writeinfojson": True}) as y:
                info = y.extract_info(v["url"], download=True)
        except DownloadError:
            skipped.append({"url": v["url"], "id": i["id"], "reason": "download"})
            continue
        p = RAW / f"{info['id']}.{info['ext']}"
        if not p.is_file() or p.stat().st_size == 0:
            skipped.append({"url": v["url"], "id": info["id"], "reason": "missing_file"})
            continue
        row = {"id": info["id"], "title": info["title"], "duration": info.get("duration"),
               "channel": info.get("channel") or info.get("uploader"), "url": info["webpage_url"],
               "extractor": info["extractor_key"], "audio": p.relative_to(C.ROOT).as_posix(),
               "chapters": len(info.get("chapters") or []),
               "added": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if not add_to_catalog(row):
            skipped.append({"url": v["url"], "id": info["id"], "reason": "exists"})
            continue
        used += dur
        have.add(info["id"])
        got.append({"id": info["id"], "title": info["title"], "minutes": round(dur / 60, 1), "source": v["source"],
                    "title_ratio": ratio, "audio": row["audio"]})
    out = {"topic": topic, "start_url": start_url, "path": r["path"], "got": got, "skipped": skipped,
           "minutes": round(used / 60, 1), "seconds": round(time.time() - t, 1)}
    log_event("collect", topic=topic, start_url=start_url, path=r["path"], ids=[x["id"] for x in got],
              minutes=out["minutes"], skipped=[x["reason"] for x in skipped], ratios=[x["title_ratio"] for x in got],
              seconds=out["seconds"])
    return out
