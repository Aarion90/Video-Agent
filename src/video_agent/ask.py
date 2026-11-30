# Answers with citations
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from . import config as C
from . import index, llm, search
from .events import log_event

# Fixed replies
REFUSAL = {"en": "This is not in the library."}
NOT_ENGLISH = search.NOT_ENGLISH


# Answer schema
class AnswerC(BaseModel):
    answer: str
    citations: list[str]


# System prompt
def system_for(lang="en"):
    return ("You answer questions about a video library using ONLY the excerpts provided. "
            "Each excerpt starts with a label like [V# @ mm:ss]. "
            "Rules: (1) Use only information found in the excerpts, never your own knowledge. "
            "(2) After each claim, cite the label(s) exactly as written, e.g. [V# @ mm:ss]. "
            f"(3) If the excerpts do not answer the question, the answer must be exactly: {REFUSAL[lang]}, with no citations"
            ". (4) Keep the answer short: at most 5 sentences"
            ". Reply with ONLY one JSON object that matches this JSON Schema, no prose: "
            + json.dumps(AnswerC.model_json_schema()))


# Label patterns
LABEL_RE = re.compile(r"V\s*\d+\s*@\s*\d{1,2}:\d{2}")
ANSWER_RE = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"')
QUOTE_RE = re.compile(r"[«\"“]([^»\"”]{10,})[»\"”]")


# Normalize a label
def norm_label(c):
    m = re.search(r"V\s*(\d+)\s*@\s*(\d{1,2}):(\d{2})", c, re.I)
    return f"[V{int(m.group(1))} @ {int(m.group(2)):02d}:{m.group(3)}]" if m else c.strip()


# Normalize text
def norm_txt(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


# Parse the answer
def parse_answer(text):
    text = text or ""
    x = {"answer": None, "citations": [], "reason": None, "error": None}
    try:
        a = AnswerC.model_validate_json(re.search(r"\{.*\}", text, re.S).group())
        x.update(answer=a.answer, reason="llm")
    except Exception as e:
        x.update(reason="truncated" if text.count("{") > text.count("}") else "parse_error",
                 error=f"{type(e).__name__}: {e}"[:200], raw=text[:800])
        m = ANSWER_RE.search(text)
        if m:
            x.update(answer=json.loads('"' + m.group(1) + '"', strict=False), reason="repaired")
    if x["reason"] in ("llm", "repaired"):
        x["citations"] = list(dict.fromkeys(norm_label(c) for c in LABEL_RE.findall(text)))
    return x


# One LLM attempt
def _attempt(msgs, max_tokens):
    try:
        text, backend = llm.chat(msgs, max_tokens=max_tokens)
    except Exception as e:
        return {"answer": None, "citations": [], "reason": "llm_error", "error": f"{type(e).__name__}: {e}"[:200],
                "backend": None}
    return {**parse_answer(text), "backend": backend}


# Ask the library
def ask(query, k=None, max_tokens=900):
    t = time.time()
    q_lang = "el" if search.GREEK.search(str(query)) else "en"
    a_lang = "en"
    out = {"query": query, "q_lang": q_lang, "a_lang": a_lang, "in_library": False, "answer": REFUSAL[a_lang],
           "citations": [], "sources": [], "backend": None, "reason": None, "error": None, "retried": False}
    info = {}
    if q_lang != "en":
        out.update(answer=NOT_ENGLISH, reason="non_english")
    else:
        try:
            ctx, refs, hits, info = search.build_context(query, k)
        except Exception as e:
            ctx, refs, info = None, {}, {}
            out.update(reason="search_error", error=f"{type(e).__name__}: {e}"[:200])
        if out["reason"] == "search_error":
            pass
        elif info.get("empty"):
            out["reason"] = "empty"
        elif ctx is None:
            out["reason"] = "floor"
        else:
            msgs = [{"role": "system", "content": system_for(a_lang)},
                    {"role": "user", "content": f"Excerpts:\n{ctx}\n\nQuestion: {query}\nAnswer language: English"}]
            out["messages"] = msgs
            out.update(_attempt(msgs, max_tokens))
            if out["reason"] == "truncated":
                out.pop("raw", None)
                out.update(_attempt(msgs, 2 * max_tokens), retried=True)
            out["answer"] = out["answer"] or REFUSAL[a_lang]
            out["sources"] = [{"label": c, **refs[c]} for c in out["citations"] if c in refs]
            out["in_library"] = out["answer"].strip() != REFUSAL[a_lang] and len(out["sources"]) > 0
    out["search"] = info
    out["seconds"] = round(time.time() - t, 1)
    log_event("ask", query=query, q_lang=q_lang, a_lang=a_lang, in_library=out["in_library"],
              n_citations=len(out["citations"]), n_sources=len(out["sources"]), reason=out["reason"],
              retried=out["retried"], rewrite=info.get("rewrite"), ranking=info.get("ranking"), backend=out["backend"],
              seconds=out["seconds"])
    return out


# Check the citations
def check_answer(out):
    ix = index.load_index() if out["sources"] else None
    valid = {s["label"] for s in out["sources"]}
    cited = [ix["lib"].loc[s["chunk_id"]]["text"] for s in out["sources"]]
    invalid = [c for c in out["citations"] if norm_label(c) not in valid]
    quotes = [x for x in QUOTE_RE.findall(out["answer"]) if len(x.split()) >= 4]
    missing = [x for x in quotes if not any(norm_txt(x) in norm_txt(c) for c in cited)]
    if cited:
        a = index.get_emb().encode([f"query: {out['answer']}"], normalize_embeddings=True)[0]
        x = [ix["ids"].index(s["chunk_id"]) for s in out["sources"]]
        support = round(float((ix["X"][x] @ a).max()), 3)
    else:
        support = None
    return {"invalid": invalid, "n_quotes": len(quotes), "quotes_missing": missing, "support": support}


# LoRA QA pairs
def write_qa_pairs(questions, path=None):
    path = Path(path or C.DATA / "lora" / "qa_en.jsonl")
    rows, skipped = [], Counter()
    for e, x in questions:
        out = ask(x)
        why = None
        if out["reason"] not in ("llm", "repaired"):
            why = out["reason"]
        elif e == "on" and not out["in_library"]:
            why = "false_refusal" if out["answer"].strip() == REFUSAL[out["a_lang"]] else "check"
        elif e == "on":
            chk = check_answer(out)
            if chk["invalid"] or chk["quotes_missing"]:
                why = "check"
        elif out["in_library"]:
            why = "false_answer"
        print(f"{e:3} · {out['reason']:9} · {why or ('answer' if e == 'on' else 'refusal'):13} · {out['seconds']:5}″ · {x}")
        if why:
            skipped[why] += 1
            continue
        if e == "on":
            labels = [c for c in out["citations"] if c in {s["label"] for s in out["sources"]}]
            content = json.dumps({"answer": out["answer"], "citations": labels}, ensure_ascii=False)
        else:
            content = json.dumps({"answer": REFUSAL[out["a_lang"]], "citations": []}, ensure_ascii=False)
        rows.append({"messages": out["messages"] + [{"role": "assistant", "content": content}]})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    os.replace(tmp, path)
    log_event("lora_pairs", task="qa", path=str(path), n=len(rows), skipped=dict(skipped))
    return rows, skipped
