# Command line (va)
import argparse
import contextlib
import json
import sys
import time

from . import config as C
from .events import log_event


# Print to stderr
def _err(*x):
    print(*x, file=sys.stderr, flush=True)


# Quiet library output
def _quiet():
    return contextlib.redirect_stdout(sys.stderr)


# Print JSON
def _json(x):
    print(json.dumps(x, ensure_ascii=False, indent=1, default=str))


# Server info
def _server():
    from . import llm
    x = llm.find_server()
    return {"pids": [p.pid for p in x], "model": llm.server_model(x[0]) if x else None,
            "llm_ok": llm.llm_ok(timeout=10) if x else False}


# Ensure the server
def _ensure_server():
    from . import llm
    try:
        with _quiet():
            return llm.ensure_server()
    except Exception as e:
        _err(f"⚠️ the LLM server is not available ({type(e).__name__}: {e})"[:300])
        log_event("cli_warning", step="server", error=f"{type(e).__name__}: {e}"[:300])
        return None


# Subcommands
# va status
def cmd_status(a):
    import sqlite3

    import numpy as np

    from . import budget, download, library, search
    for k, v in C.summary().items():
        print(f"{k:18} {v}")
    print(f"{'budget':18} {budget.status()}")
    x = {"videos": len(download.load_catalog()),
         "transcripts": len(list((C.DATA / "transcripts").glob("*.json"))),
         "summaries": len(list((C.DATA / "summaries").glob("*.json"))),
         "chunks": len(library.load_chunks()), "vectors": 0, "db": None,
         "translations": len(search.load_translations())}
    if (C.DATA / "chunk_index.npz").exists():
        with np.load(C.DATA / "chunk_index.npz", allow_pickle=False) as r:
            x["vectors"] = int(r["X"].shape[0])
    if (C.DATA / "library.db").exists():
        with contextlib.closing(sqlite3.connect(f"file:{C.DATA / 'library.db'}?mode=ro", uri=True)) as r:
            x["db"] = tuple(r.execute(f"SELECT COUNT(*) FROM {s}").fetchone()[0] for s in ("videos", "chunks"))
    print(f"{'counts':18} {x}")
    print(f"{'server':18} {_server()}")
    return 0


# va server
def cmd_server(a):
    from . import llm
    if a.action == "start":
        r = _ensure_server()
        if r is None:
            return 1
        print(f"server PID {r} · {llm._local()}")
    elif a.action == "stop":
        print(f"stopped: {llm.stop_server()}")
    else:
        print(_server())
    return 0


# va collect
def cmd_collect(a):
    from . import download
    k = " ".join(a.topic)
    _ensure_server()
    with _quiet():
        out = download.collect(k, start_url=a.site, max_minutes=a.max_minutes, n=a.n, use_agents=not a.no_agents,
                               deep=a.deep, urls=a.url)
    print(f"collect \"{k}\" · path {out['path']} · got {len(out['got'])} · skipped {len(out['skipped'])}"
          f" · {out['minutes']}′ · {out['seconds']}″")
    for x in out["got"]:
        print(f"  got      {x['id']:12} {x['minutes']:5}′  {x['title'][:60]}")
    for x in out["skipped"]:
        print(f"  skipped  {x.get('id') or x['url']:12} {x['reason']}" + (f" ({x['minutes']}′)" if "minutes" in x else ""))
    return 0


# va ingest
def cmd_ingest(a):
    from collections import Counter

    from . import download, index, library, transcribe
    t = time.time()
    r = {"errors": []}
    _ensure_server()
    with _quiet():
        _err("1/6 transcripts…")
        try:
            x = transcribe.transcribe_all(force=a.force)
        except Exception as e:
            x = []
            r["errors"].append(("transcribe", None, f"{type(e).__name__}: {e}"[:200]))
        r["transcripts"] = dict(Counter(y["status"] for y in x))
        _err("2/6 chunks…")
        r["chunks"] = len(library.build_chunks())
        _err("3/6 summaries (per video)…")
        s = {"cache": 0, "new": 0, "failed": 0}
        v = download.load_catalog()
        for k, x in library.load_transcripts().items():
            if k not in v:
                continue
            cached = (C.DATA / "summaries" / f"{k}.json").exists() and not a.force
            try:
                out = library.summarize_video(k, x, v[k], library.chapters_of(k), force=a.force)
                if out.get("error"):
                    s["failed"] += 1
                    r["errors"].append(("summary", k, out["error"][:200]))
                else:
                    s["cache" if cached else "new"] += 1
            except Exception as e:
                s["failed"] += 1
                r["errors"].append(("summary", k, f"{type(e).__name__}: {e}"[:200]))
                log_event("ingest_error", step="summary", id=k, error=f"{type(e).__name__}: {e}"[:200])
        r["summaries"] = s
        _err("4/6 LoRA pairs…")
        try:
            r["pairs"] = len(library.write_summary_pairs())
        except Exception as e:
            r["pairs"] = None
            r["errors"].append(("pairs", None, f"{type(e).__name__}: {e}"[:200]))
        _err("5/6 database…")
        r["library"] = library.build_library()
        _err("6/6 vectors…")
        r["index"] = index.encode_chunks()
    r["seconds"] = round(time.time() - t, 1)
    log_event("ingest", transcripts=r["transcripts"], chunks=r["chunks"], summaries=s, pairs=r["pairs"],
              library=list(r["library"]), index=r["index"], n_errors=len(r["errors"]), seconds=r["seconds"])
    print(f"ingest · {r['seconds']}″")
    print(f"  transcripts : {r['transcripts']}")
    print(f"  chunks      : {r['chunks']}")
    print(f"  summaries   : cache {s['cache']} · new {s['new']} · errors {s['failed']}")
    print(f"  LoRA pairs  : {r['pairs']} → data/lora/summaries.jsonl")
    print(f"  database    : (videos, chunks) = {r['library']}")
    print(f"  vectors     : n {r['index']['n']} · reused {r['index']['reused']} · encoded {r['index']['encoded']}")
    for x in r["errors"]:
        print(f"  ⚠️ {x[0]}{' ' + x[1] if x[1] else ''}: {x[2]}")
    return 0


# va search
def cmd_search(a):
    from . import search
    k = " ".join(a.query)
    if search.GREEK.search(k):
        if a.json:
            _json({"query": k, "message": search.NOT_ENGLISH})
        else:
            print(search.NOT_ENGLISH)
        return 0
    with _quiet():
        hits, info = search.search(k, a.k)
    if a.json:
        _json({"query": k, "info": info, "hits": hits, **({"message": search.EMPTY_MSG} if info.get("empty") else {})})
        return 0
    if info.get("empty"):
        print(search.EMPTY_MSG)
        return 0
    print(f"\"{k}\"")
    print(f"top1 {info['top1']} (floor {C.FLOOR}) · ranking {info['ranking']} · floored {info['floored']}")
    for v, x in enumerate(hits, 1):
        print(f"{v:2}. {x['score']:.3f}  {x['chunk_id']:16} {x['at']}  {x['title'][:60]}\n    {x['link']}")
    return 0


# va ask
def cmd_ask(a):
    from . import ask, search
    k = " ".join(a.question)
    if not search.GREEK.search(k):
        _ensure_server()
    with _quiet():
        out = ask.ask(k, a.k)
    _err(f"reason {out['reason']} · ranking {out['search'].get('ranking')}"
         f" · retried {out['retried']} · {out['seconds']}″")
    if a.json:
        _json({x: v for x, v in out.items() if x != "messages"})
        return 0
    print(out["answer"])
    if out["sources"]:
        print("\nSources:")
        for s in out["sources"]:
            print(f"  {s['label']} · {s['title']} · {s['link']}")
    return 0


# Main
def main(argv=None):
    p = argparse.ArgumentParser(prog="va", description="video-agent: videos → transcripts → answers with citations "
                                                       "(questions and answers in English).")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    x = sub.add_parser("status", help="settings (without keys), budget, counts, server")
    x.set_defaults(func=cmd_status)

    x = sub.add_parser("server", help="the local LLM server")
    x.add_argument("action", choices=["start", "stop", "status"])
    x.set_defaults(func=cmd_server)

    x = sub.add_parser("collect", help="finds and downloads (audio only) videos on a topic")
    x.add_argument("topic", nargs="+", help="the topic (one or more words)")
    x.add_argument("--site", metavar="URL", help="page where the search starts")
    x.add_argument("--url", metavar="URL", nargs="+", action="extend", help="specific videos (no search)")
    x.add_argument("-n", type=int, default=5, help="at most this many videos (default 5)")
    x.add_argument("--max-minutes", type=float, default=45, help="total duration at most (default 45′)")
    x.add_argument("--no-agents", action="store_true", help="without browser agents (0 TypeSafe cost)")
    x.add_argument("--deep", action="store_true", help="also the local agent (slow)")
    x.set_defaults(func=cmd_collect)

    x = sub.add_parser("ingest", help="transcripts → chunks → summaries → database → vectors")
    x.add_argument("--force", action="store_true", help="rebuilds transcripts and summaries")
    x.set_defaults(func=cmd_ingest)

    x = sub.add_parser("search", help="search the library in English (does not start the server)")
    x.add_argument("query", nargs="+")
    x.add_argument("-k", type=int, default=None, help=f"how many results (default {C.K})")
    x.add_argument("--json", action="store_true")
    x.set_defaults(func=cmd_search)

    x = sub.add_parser("ask", help="question in English, answered from the library with sources")
    x.add_argument("question", nargs="+")
    x.add_argument("-k", type=int, default=None, help=f"how many excerpts (default {C.K})")
    x.add_argument("--json", action="store_true", help="the whole result as JSON (without messages)")
    x.set_defaults(func=cmd_ask)

    a = p.parse_args(argv)
    try:
        return a.func(a) or 0
    except KeyboardInterrupt:
        _err("va: interrupted")
        return 130
    except Exception as e:
        _err(f"va {a.cmd}: error: {type(e).__name__}: {e}"[:300])
        with contextlib.suppress(Exception):
            log_event("cli_error", cmd=a.cmd, error=f"{type(e).__name__}: {e}"[:300])
        return 1


# Run as a script
if __name__ == "__main__":
    sys.exit(main())
