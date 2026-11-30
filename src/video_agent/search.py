# Library search
import contextlib
import fcntl
import hashlib
import json
import os
import re
import time

import numpy as np

from . import config as C
from . import index, llm
from .events import log_event

# English-only check
GREEK = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
NOT_ENGLISH = "Please ask your question in English."
EMPTY_MSG = "the library is empty — run va ingest"


# Seconds to mm:ss
def mmss(x):
    return f"{int(x // 60):02d}:{int(x % 60):02d}"


# Translation (unused since v1.2)
TR_SYSTEM = ("Translate the user's question into English for a search engine. Keep product and proper names. "
             "Reply with ONLY the English question.")
# Cache version
TR_VERSION = hashlib.sha1(TR_SYSTEM.encode()).hexdigest()[:8]


# Translation cache (unused)
# Cache file
def _tr_file():
    return C.DATA / "translations.json"


# Cache lock
@contextlib.contextmanager
def _locked():
    LOCK = _tr_file().with_name("translations.json.lock")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


# Load the translations
def load_translations():
    f = _tr_file()
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


# Save a translation
def _save_translation(q, en):
    with _locked():
        d = load_translations()
        d[q] = en
        f = _tr_file()
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, f)


# Translate a query
def translate_query(q):
    if not GREEK.search(q):
        return q, "none"
    d = load_translations()
    if f"{TR_VERSION}|{q}" in d:
        return d[f"{TR_VERSION}|{q}"], "cache"
    try:
        x, _ = llm.chat([{"role": "system", "content": TR_SYSTEM}, {"role": "user", "content": q}], max_tokens=60)
        en = (x or "").strip().strip('"“”«»\'').strip()
    except Exception:
        return q, "failed"
    if not en:
        return q, "failed"
    _save_translation(f"{TR_VERSION}|{q}", en)
    return en, "llm"


# Search
def search(query, k=None):
    k = k or C.K
    t = time.time()
    s = index.query_scores(query)
    if not len(s):
        log_event("search", query=query, k=k, empty=True)
        return [], {"empty": True}
    top = float(s.max())
    info = {"rewrite": "off", "en": None, "top1": round(top, 3), "top1_el": round(top, 3), "top1_tr": None,
            "floored": top < C.FLOOR, "ranking": "original"}
    ix = index.load_index()
    lib = ix["lib"]
    hits = []
    for i in np.argsort(-s)[:k]:
        x = ix["ids"][i]
        r = lib.loc[x]
        hits.append({"score": round(float(s[i]), 3), "chunk_id": x, "title": r["title"], "at": mmss(r["start"]),
                     "link": f"{r['url']}&t={int(r['start'])}s", "text": r["text"][:160]})
    info["seconds"] = round(time.time() - t, 2)
    log_event("search", query=query, k=k, rewrite=info["rewrite"], en=info["en"], top1=info["top1"],
              top1_el=info["top1_el"], top1_tr=info["top1_tr"], floored=info["floored"], ranking=info["ranking"],
              top=[[h["chunk_id"], h["score"]] for h in hits],
              seconds=info["seconds"])
    return hits, info


# Build the context
def build_context(query, k=None):
    from . import library
    hits, info = search(query, k)
    if info.get("empty") or info["floored"]:
        log_event("context", query=query, top1=info.get("top1"), floored=bool(info.get("floored")),
                  empty=bool(info.get("empty")), n_refs=0)
        return None, {}, hits, info
    lib = index.load_index()["lib"]
    ch = {f"{c['id']}:{c['i']}": c for c in library.load_chunks()}
    vnum, parts, refs = {}, [], {}
    for h in hits:
        vid = h["chunk_id"].split(":")[0]
        vnum.setdefault(vid, len(vnum) + 1)
        label = f"[V{vnum[vid]} @ {h['at']}]"
        r = lib.loc[h["chunk_id"]]
        head = " / ".join([r["title"]] + ch[h["chunk_id"]]["chapters"])
        parts.append(f"{label} {head}\n{r['text']}")
        refs[label] = {"title": r["title"], "link": h["link"], "chunk_id": h["chunk_id"], "score": h["score"]}
    ctx = "\n\n".join(parts)
    log_event("context", query=query, top1=info["top1"], floored=False, n_refs=len(refs))
    return ctx, refs, hits, info
