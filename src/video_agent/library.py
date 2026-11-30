# Chunks, summaries, database
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from . import config as C
from . import llm
from .events import log_event


# Atomic write
def _write_atomic(f, text):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, f)
    return f


# Transcripts
# Clean the segments
def clean_segments(x):
    dur = x["duration"]
    r = []
    for s in x["segments"]:
        if s["start"] >= dur:
            continue
        r.append({**s, "end": min(s["end"], dur), "suspect": s["end"] > dur + 1})
    return r


# Load the transcripts
def load_transcripts():
    out = {}
    for f in sorted((C.DATA / "transcripts").glob("*.json")):
        x = json.loads(f.read_text(encoding="utf-8"))
        x["segments"] = clean_segments(x)
        out[x["id"]] = x
    return out


# Video chapters
def chapters_of(vid):
    f = C.DATA / "raw" / f"{vid}.info.json"
    return (json.loads(f.read_text(encoding="utf-8")).get("chapters") or []) if f.exists() else []


# Chunks
# Word count
def nw(x):
    return sum(len(s["text"].split()) for s in x)


# Chapter at a time
def chapter_of(t, chapters):
    return max((i for i, ch in enumerate(chapters) if ch["start_time"] <= t + 0.5), default=None)


# Make the chunks
def make_chunks(x, chapters):
    groups, cur = [], []
    for s in x["segments"]:
        s = {**s, "ch": chapter_of(s["start"], chapters)}
        new_ch = bool(cur) and s["ch"] != cur[-1]["ch"]
        if cur and ((new_ch and nw(cur) >= C.MIN) or nw(cur) + nw([s]) > C.MAX or nw(cur) >= C.TARGET):
            groups.append(cur)
            cur = [] if new_ch else [cur[-1]]
        cur.append(s)
    if cur:
        if groups and nw(cur) < C.MIN and nw(groups[-1]) + nw(cur) <= C.MAX:
            groups[-1] += [s for s in cur if s not in groups[-1]]
        else:
            groups.append(cur)
    return [{"id": x["id"], "i": i, "start": g[0]["start"], "end": g[-1]["end"], "text": " ".join(s["text"] for s in g),
             "words": nw(g), "chapters": list(dict.fromkeys(chapters[s["ch"]]["title"] for s in g if s["ch"] is not None))}
            for i, g in enumerate(groups)]


# Build all chunks
def build_chunks():
    rows = []
    for vid, x in load_transcripts().items():
        rows += make_chunks(x, chapters_of(vid))
    _write_atomic(C.DATA / "chunks.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    log_event("chunks", n=len(rows), words_min=min((r["words"] for r in rows), default=0),
              words_max=max((r["words"] for r in rows), default=0), target=C.TARGET, max=C.MAX, min=C.MIN)
    return rows


# Load the chunks
def load_chunks():
    f = C.DATA / "chunks.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


# Summaries
# Summary schema
class VideoSummary(BaseModel):
    summary: str = Field(min_length=20)
    key_points: list[str] = Field(min_length=3)
    topics: list[str] = Field(min_length=3)


# Video text
def video_text(x, chapters):
    r, d = [], None
    for s in x["segments"]:
        i = chapter_of(s["start"], chapters)
        if i is not None and i != d:
            r.append(f"\n## {chapters[i]['title']}\n")
            d = i
        r.append(s["text"])
    return " ".join(r).strip()


# Summary prompt
def summary_messages(x, m, chapters):
    return [{"role": "system",
             "content": "You summarize video transcripts for a research library. Reply with ONLY one JSON object "
                        "that matches this JSON Schema, no prose: " + json.dumps(VideoSummary.model_json_schema())},
            {"role": "user",
             "content": f"Title: {m['title']}\n\nTranscript:\n{video_text(x, chapters)}\n\nWrite in English: "
                        "summary = 3-5 sentences; key_points = 3-7 short sentences; topics = 3-8 short keywords."}]


# Parse a summary
def _parse(text):
    try:
        r = re.search(r"\{.*\}", text, re.S)
        return VideoSummary.model_validate_json(r.group() if r else text).model_dump(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"[:500]


# Summarize a video
def summarize_video(vid, x, m, chapters, max_tokens=700, force=False):
    f = C.DATA / "summaries" / f"{vid}.json"
    if f.exists() and not force:
        return json.loads(f.read_text(encoding="utf-8"))
    t = time.time()
    msgs = summary_messages(x, m, chapters)
    text, backend = llm.chat(msgs, max_tokens=max_tokens)
    out = {"id": vid, "title": m["title"], "backend": backend,
           "model": llm._local() if backend == "local" else C.LLM_MODEL,
           "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "words_in": len(video_text(x, chapters).split()), "error": None, "repaired": False, "summary": None}
    out["summary"], e = _parse(text)
    if e:
        msgs = msgs + [{"role": "assistant", "content": text},
                       {"role": "user",
                        "content": f"Your reply was not valid: {e}. Reply again with ONLY the corrected JSON object."}]
        text, backend = llm.chat(msgs, max_tokens=max_tokens)
        out["summary"], e = _parse(text)
        out["repaired"] = e is None
    if e:
        out["error"], out["raw"] = e, text[:1000]
    out["seconds"] = round(time.time() - t, 1)
    _write_atomic(f, json.dumps(out, ensure_ascii=False))
    log_event("summary", id=vid, backend=backend, ok=e is None, repaired=out["repaired"], seconds=out["seconds"],
              words_in=out["words_in"])
    return out


# LoRA summary pairs
def write_summary_pairs():
    from . import download
    d = download.load_catalog()
    rows, backend = [], []
    for vid, x in load_transcripts().items():
        if vid not in d:
            continue
        ch = chapters_of(vid)
        s = summarize_video(vid, x, d[vid], ch)
        if s.get("error") or not s.get("summary"):
            continue
        rows.append({"messages": summary_messages(x, d[vid], ch)
                     + [{"role": "assistant", "content": json.dumps(s["summary"], ensure_ascii=False)}]})
        backend.append(s["backend"])
    f = _write_atomic(C.DATA / "lora" / "summaries.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    log_event("lora_pairs", task="summary", path=f.relative_to(C.ROOT).as_posix(), n=len(rows),
              backends=dict(Counter(backend)))
    return rows


# Database
# Build the SQLite library
def build_library():
    import pandas as pd
    from sqlalchemy import create_engine
    from sqlalchemy import text as sql

    from . import download
    engine = create_engine(f"sqlite:///{C.DATA / 'library.db'}")
    videos_df = []
    for vid, m in download.load_catalog().items():
        f = C.DATA / "summaries" / f"{vid}.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        d = s.get("summary") or {}
        videos_df.append({**m, "n_chapters": m["chapters"], "summary": d.get("summary"),
                          "key_points": json.dumps(d.get("key_points", []), ensure_ascii=False),
                          "topics": json.dumps(sorted({t.strip().lower() for t in d.get("topics", [])}), ensure_ascii=False),
                          "summary_backend": s.get("backend"), "summary_model": s.get("model")})
        videos_df[-1].pop("chapters")
    videos_df = pd.DataFrame(videos_df)
    chunks_df = pd.DataFrame([{**x, "chunk_id": f"{x['id']}:{x['i']}", "chapters": json.dumps(x["chapters"], ensure_ascii=False)}
                              for x in load_chunks()])
    with engine.begin() as con:
        videos_df.to_sql("videos", con, if_exists="replace", index=False)
        chunks_df.to_sql("chunks", con, if_exists="replace", index=False)
        con.execute(sql("CREATE INDEX IF NOT EXISTS ix_chunks_id ON chunks(id)"))
    engine.dispose()
    log_event("library", db=(C.DATA / "library.db").relative_to(C.ROOT).as_posix(), videos=len(videos_df),
              chunks=len(chunks_df))
    return len(videos_df), len(chunks_df)
