# Browser agents
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

from . import budget, llm
from . import config as C
from .events import log_event

# Agent paths
JEV_PY = C.ROOT / "vendor/typesafe-computer-use/.venv/bin/python"
BU_PY = C.ROOT / "vendor/bu-venv/bin/python"
JEV_RUN = C.ROOT / "src/jev_browser_run.py"
BU_RUN = C.ROOT / "src/bu_run.py"

# Cost limits
PRICE_IN = 0.042 / 1_000_000
MAX_TOKENS_PER_CALL = 20_000
CALLS_PER_STEP = 2

# Local agent goal
LOCAL_GOAL = ("Use extract to read the titles and links of all talks or videos on this page "
              "(e.g. links that contain /talks/, /videos/ or youtube.com). Return the ones about {topic}.")

# Hidden variables
_NO_ENV = ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")
_SECRET = re.compile(r"(_API_KEY|_TOKEN|_SECRET)$")


# Clean environment
def _clean_env(keep=()):
    return {k: v for k, v in os.environ.items() if k not in _NO_ENV and (k in keep or not _SECRET.search(k))}


# Jev environment
def jev_env():
    x = _clean_env(keep=("TYPESAFE_API_KEY",))
    x.update(CLICKER_WRITER_API="openai", CLICKER_WRITER_BASE_URL=C.LLM_BASE, CLICKER_WRITER_API_KEY="",
             CLICKER_WRITER_MODEL=llm._local(), CLICKER_ANSWER_MODEL=llm._local(),
             CLICKER_WRITER_VISION="false", ANTHROPIC_API_KEY="")
    return x


# browser-use environment
def bu_env():
    return _clean_env()


# Cost estimate
def estimate_run(steps):
    return round(steps * CALLS_PER_STEP * MAX_TOKENS_PER_CALL * PRICE_IN, 6)


# Run jev
def run_jev(url, goal, steps=8, min_conf=0.3):
    e = estimate_run(steps)
    rid = budget.reserve(e, f"jev: {goal[:40]}")
    if rid is None:
        log_event("jev_run", backend="jev", goal=goal, url=url, outcome="skipped_budget", estimate=e)
        return {"outcome": "skipped_budget", "url_after": url, "error": "budget", "cost": 0.0}
    t = time.time()
    out, cost = {"outcome": "crashed", "url_after": url, "error": "interrupted", "usage": None}, e
    try:
        r = subprocess.run([str(JEV_PY), str(JEV_RUN), "--url", url, "--goal", goal, "--steps", str(steps),
                            "--min-confidence", str(min_conf), "--max-tokens", str(MAX_TOKENS_PER_CALL),
                            "--runs", str(C.DATA / "jev_runs")],
                           cwd=C.ROOT, env=jev_env(), capture_output=True, text=True, timeout=60 + 20 * steps)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        cost = round(sum(u.get("input_tokens", 0) + u.get("cached_input_tokens", 0)
                         for u in (out.get("usage") or {}).values()) * PRICE_IN, 6)
    except Exception as x:
        out = {"outcome": "crashed", "url_after": url, "error": f"{type(x).__name__}: {x}"[:300], "usage": None}
        cost = e
    finally:
        budget.settle(rid, cost, f"jev: {out['outcome']}")
    out.update(cost=cost, seconds=round(time.time() - t, 1))
    log_event("jev_run", backend="jev", goal=goal, url=url, outcome=out["outcome"], url_after=out.get("url_after"),
              steps=out.get("steps"), cost=cost, seconds=out["seconds"], error=out.get("error"),
              run_folder=out.get("run_folder"))
    return out


# URLs from a run
def urls_from_run(out):
    from . import finder
    s = [out["url_after"]] if out.get("url_after") else []
    for f in sorted(Path(C.ROOT, out["run_folder"]).glob("step-*-elements.json"), reverse=True):
        s += [x["href"] for x in json.loads(f.read_text()).get("items", []) if x.get("href")]
    d, r = set(), []
    for u in s:
        if u.startswith("http"):
            u = finder.clean_url(u)
            if u not in d:
                d.add(u)
                r.append(u)
    return r


# Jev satisfaction score
def jev_satisfied(jev_out):
    f = sorted(Path(C.ROOT, jev_out["run_folder"]).glob("step-*-answers.json"))
    if not f:
        return 0.0
    a = json.loads(f[-1].read_text(encoding="utf-8"))
    return (a.get("satisfied") or {}).get("noul") or 0.0


# Jev candidates
def jev_candidates(jev_out, n=8):
    from . import finder
    c = finder.rank_candidates(urls_from_run(jev_out))[:n]
    return finder.check_videos([{"title": "", "url": u, "why": "found by jev", "source": "jev"} for u in c],
                               backend="jev")


# Run the local agent
def run_local(url, goal, steps=10, max_videos=5):
    t = time.time()
    C.LOGS.mkdir(parents=True, exist_ok=True)
    log = C.LOGS / f"bu_{datetime.now():%Y%m%d-%H%M%S}.log"
    try:
        r = subprocess.run([str(BU_PY), str(BU_RUN), "--url", url, "--goal", goal, "--steps", str(steps),
                            "--max-videos", str(max_videos), "--model", llm._local(), "--base-url", C.LLM_BASE],
                           cwd=C.ROOT, env=bu_env(), capture_output=True, text=True, timeout=60 + 180 * steps)
        log.write_text(r.stderr, encoding="utf-8")
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as x:
        out = {"backend": "local", "outcome": "crashed", "url_after": url, "videos": [],
               "error": f"{type(x).__name__}: {x}"[:300]}
    out.update(seconds=round(time.time() - t, 1), log=str(log))
    log_event("local_run", backend="local", goal=goal, url=url, outcome=out["outcome"],
              url_after=out.get("url_after"), steps=out.get("steps"), n_videos=len(out.get("videos", [])),
              seconds=out["seconds"], error=out.get("error"), log=str(log))
    return out


# Local agent candidates
def local_candidates(out):
    from . import finder
    c = [{"title": x.get("title", ""), "url": urljoin(out.get("url") or out.get("url_after") or "", x.get("url", "")),
          "why": x.get("why", ""), "source": "llm"} for x in out.get("videos", [])]
    c += [{"title": "", "url": u, "why": "loaded by the browser", "source": "browser"} for u in out.get("urls", [])]
    good, bad = finder.check_videos(c)
    d = {}
    for x in good:
        d.setdefault(x["url"], x)
    return list(d.values()), bad


# Find with agents
def find(topic, start_url, n=5, steps=8, use_local=True):
    from . import finder
    good, bad, path = [], [], ""
    try:
        llm.ensure_server()
        j = run_jev(start_url, f"Open the page of one talk about {topic}.", steps=steps, min_conf=0.3)
        g1, b1 = jev_candidates(j) if j.get("run_folder") else ([], [])
        ok = j["outcome"] == "done" and jev_satisfied(j) >= 0.6 and len(g1) >= 1
        good, bad, path = g1, b1, ("skipped_budget" if j["outcome"] == "skipped_budget" else "jev")
        if not ok and use_local:
            u = j.get("url_after") or start_url
            if finder.rank(finder.to_video_url(u)) == 0:
                u = start_url
            s = run_local(u, LOCAL_GOAL.format(topic=topic), steps=6)
            c, a = local_candidates(s)
            log_event("fallback", from_backend="jev", to_backend="local", jev_outcome=j["outcome"], url=u,
                      outcome=s["outcome"], n_ok=len(c))
            good, bad, path = good + c, bad + a, path + "→local"
    except Exception as x:
        path = (path + "→" if path else "") + f"error: {type(x).__name__}: {x}"[:200]
    d = {}
    for x in good:
        d.setdefault(x["url"], x)
    return list(d.values())[:n], bad, path
