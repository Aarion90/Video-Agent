# Embeddings index
import hashlib
import os
import time

import numpy as np

from . import config as C
from .events import log_event

# Model files
EMB_FILES = ["config.json", "modules.json", "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
             "tokenizer_config.json", "sentencepiece.bpe.model", "model.safetensors", "1_Pooling/config.json"]
# Caches
_EMB = {}
_INDEX = {}


# Load the e5 model
def get_emb():
    if "e5" not in _EMB:
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        p = snapshot_download(C.EMB_REPO, allow_patterns=EMB_FILES, local_files_only=True)
        _EMB["e5"] = SentenceTransformer(p, device="mps" if torch.backends.mps.is_available() else "cpu")
    return _EMB["e5"]


# Passage text
def passage_text(c, title):
    return "passage: " + " / ".join([title] + c["chapters"]) + "\n" + c["text"]


# Text hash
def _hash(t):
    return hashlib.sha1(t.encode()).hexdigest()


# Encode the chunks
def encode_chunks(batch_size=16):
    from . import download, library
    t = time.time()
    ch = library.load_chunks()
    cat = download.load_catalog()
    texts = [passage_text(c, cat[c["id"]]["title"]) for c in ch]
    ids = [f"{c['id']}:{c['i']}" for c in ch]
    hashes = [_hash(x) for x in texts]
    f = C.DATA / "chunk_index.npz"
    old = {}
    if f.exists():
        with np.load(f, allow_pickle=False) as d:
            old = dict(zip(d["hashes"].tolist(), d["X"]))
    missing = [i for i, x in enumerate(hashes) if x not in old]
    if missing:
        V = get_emb().encode([texts[i] for i in missing], batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False).astype("float32")
        old.update(zip([hashes[i] for i in missing], V))
    X = np.stack([old[x] for x in hashes]).astype("float32") if hashes else np.zeros((0, 768), "float32")
    tmp = f.with_name(f.name + ".tmp")
    with open(tmp, "wb") as d:
        np.savez(d, X=X, ids=np.array(ids), hashes=np.array(hashes))
    os.replace(tmp, f)
    x = {"n": len(ids), "reused": len(ids) - len(missing), "encoded": len(missing)}
    log_event("index", **x, seconds=round(time.time() - t, 1))
    return x


# Load the index
def load_index():
    f = C.DATA / "chunk_index.npz"
    mt = (os.path.getmtime(f), os.path.getmtime(C.DATA / "library.db"))
    if _INDEX.get("mtime") != mt:
        import pandas as pd
        from sqlalchemy import create_engine
        with np.load(f, allow_pickle=False) as d:
            X, ids = d["X"], d["ids"].tolist()
        x = create_engine(f"sqlite:///{C.DATA / 'library.db'}")
        d = {"X": X, "ids": ids,
             "lib": pd.read_sql("SELECT c.chunk_id, c.start, c.text, v.title, v.url FROM chunks c "
                                "JOIN videos v ON v.id = c.id", x).set_index("chunk_id")}
        x.dispose()
        _INDEX.update(mtime=mt, d=d)
    return _INDEX["d"]


# Query scores
def query_scores(q):
    if not ((C.DATA / "chunk_index.npz").exists() and (C.DATA / "library.db").exists()):
        return np.zeros(0, "float32")
    x = load_index()["X"]
    if not len(x):
        return np.zeros(0, "float32")
    return x @ get_emb().encode([f"query: {q}"], normalize_embeddings=True)[0]
