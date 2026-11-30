# Transcription (Whisper)
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config as C
from .events import log_event

# Whisper model
MODEL = "large-v3-turbo"
_MODELS = {}


# Load Whisper
def get_whisper(device="mps"):
    if device not in _MODELS:
        from faster_whisper import WhisperModel
        _MODELS[device] = WhisperModel(MODEL, device=device, compute_type="float16" if device == "mps" else "int8",
                                       cpu_threads=max(1, os.cpu_count() - 2), local_files_only=True)
    return _MODELS[device]


# Segment rows
def _rows(segs):
    return [{"start": round(x.start, 2), "end": round(x.end, 2), "text": x.text.strip(),
             "avg_logprob": round(x.avg_logprob, 3), "no_speech_prob": round(x.no_speech_prob, 3),
             "compression_ratio": round(x.compression_ratio, 2)} for x in segs]


# Transcribe a file
def transcribe_file(path, language=None, initial_prompt=None):
    t = time.time()
    backend, err = "mps", None
    kw = dict(language=language, vad_filter=True, initial_prompt=initial_prompt)
    try:
        segs, info = get_whisper("mps").transcribe(str(path), **kw)
        rows = _rows(segs)
    except Exception as x:
        backend, err = "cpu", f"{type(x).__name__}: {x}"[:200]
        segs, info = get_whisper("cpu").transcribe(str(path), **kw)
        rows = _rows(segs)
    t = round(time.time() - t, 1)
    out = {"backend": backend, "error": err, "language": info.language,
           "language_probability": round(info.language_probability, 3), "duration": round(info.duration, 1),
           "duration_after_vad": round(info.duration_after_vad, 1), "seconds": t,
           "rtf": round(t / info.duration, 3) if info.duration else None,
           "prompt": "initial" if initial_prompt else None, "segments": rows}
    log_event("transcribe", path=str(path), backend=backend, error=err, language=out["language"],
              duration=out["duration"], seconds=t, rtf=out["rtf"], n_segments=len(rows), prompt=out["prompt"])
    return out


# Save a transcript
def save_transcript(vid, tr, m):
    d = C.DATA / "transcripts"
    d.mkdir(parents=True, exist_ok=True)
    x = {"id": vid, "title": m["title"], "url": m["url"], "duration": tr["duration"], "language": tr["language"],
         "backend": tr["backend"], "prompt": tr.get("prompt"), "model": MODEL,
         "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "segments": tr["segments"]}
    path = d / f"{vid}.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


# Transcribe all
def transcribe_all(force=False, ids=None):
    from . import download
    meta = download.load_catalog()
    rows, t = [], time.time()
    for vid, m in meta.items():
        if ids is not None and vid not in ids:
            continue
        if not force and (C.DATA / "transcripts" / f"{vid}.json").exists():
            rows.append({"id": vid, "status": "exists"})
            continue
        audio = C.ROOT / m["audio"]
        if not audio.is_file():
            rows.append({"id": vid, "status": "no_audio"})
            continue
        tr = transcribe_file(audio, initial_prompt=m["title"])
        save_transcript(vid, tr, m)
        rows.append({"id": vid, "status": "ok", "minutes": round(tr["duration"] / 60, 1), "seconds": tr["seconds"],
                     "rtf": tr["rtf"], "n_segments": len(tr["segments"]), "backend": tr["backend"],
                     "language": tr["language"], "error": tr["error"]})
    log_event("transcribe_all", n=len(rows), ok=sum(x["status"] == "ok" for x in rows), seconds=round(time.time() - t, 1))
    return rows
