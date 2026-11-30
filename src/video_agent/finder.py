# Find videos
import http.client
import re
import ssl
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import certifi
from pydantic import BaseModel
from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from . import llm
from .events import log_event

# 1. URLs
ALLOWED = ("youtube.com", "youtu.be", "vimeo.com", "ai.engineer")
VIDEO_HOSTS = ("youtube.com", "youtu.be", "vimeo.com")
YT_ID = re.compile(r"(?:v=|youtu\.be/|/shorts/)([\w-]{11})")
TALK_ID = re.compile(r"ai\.engineer/talks/([\w-]{11})-")


# Clean a URL
def clean_url(u):
    p = urlparse(u)
    q = [(k, v) for k, v in parse_qsl(p.query) if k not in ("t", "start")]
    return urlunparse(p._replace(query=urlencode(q), fragment=""))


# Video URL
def to_video_url(u):
    m = YT_ID.search(u) or TALK_ID.search(u)
    return f"https://www.youtube.com/watch?v={m.group(1)}" if m else clean_url(u)


# Rank a URL
def rank(u):
    p = urlparse(u)
    h = p.hostname or ""
    if any(h == d or h.endswith("." + d) for d in VIDEO_HOSTS):
        return 0
    if any(k in p.path for k in ("/talks/", "/watch", "/video")):
        return 1
    return 2


# Rank the candidates
def rank_candidates(urls):
    return sorted(dict.fromkeys(to_video_url(u) for u in urls), key=rank)


# 2. yt-dlp
# Quiet yt-dlp logger
class QuietLogger:
    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


# Resolve a video
def resolve_video(u, hops=1):
    h = urlparse(u).hostname or ""
    if not any(h == d or h.endswith("." + d) for d in ALLOWED):
        return None, "domain"
    try:
        with YoutubeDL({"quiet": True, "no_warnings": True, "logger": QuietLogger()}) as y:
            i = y.extract_info(u, download=False, process=False)
    except DownloadError as e:
        return None, ("ssl" if "CERTIFICATE" in str(e) else "unsupported")
    t = i.get("_type", "video")
    if t in ("url", "url_transparent") and hops > 0 and i.get("url"):
        return resolve_video(clean_url(i["url"]), hops - 1)
    if t != "video":
        return None, "playlist"
    if i.get("extractor_key") == "Generic":
        return None, "generic"
    return clean_url(i.get("webpage_url") or u), "ok"


# Check the videos
def check_videos(videos, backend="local"):
    good, bad, seen = [], [], set()
    for v in videos:
        u = to_video_url(v.get("url", ""))
        if u in seen:
            continue
        seen.add(u)
        w, why = resolve_video(u)
        (good if why == "ok" else bad).append({**v, "url": w or u, "llm_url": v.get("url"), "reason": why})
    log_event("check_videos", backend=backend, n_in=len(videos), n_ok=len(good),
              reasons=[x["reason"] for x in bad])
    return good, bad


# 3. Page links
# Page error
class PageError(Exception):

    def __init__(self, reason, detail=""):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


# Link parser
class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self._href = None
        self._text = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._text).split())))
            self._href = None


# Page video links
def page_links(url, timeout=15, max_bytes=3_000_000):
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (video-agent)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            html = r.read(max_bytes).decode("utf-8", errors="replace")
    except ssl.SSLError as e:
        raise PageError("ssl", str(e)) from e
    except urllib.error.URLError as e:
        raise PageError("ssl" if isinstance(e.reason, ssl.SSLError) else "network", str(e)) from e
    except (OSError, http.client.HTTPException) as e:
        raise PageError("network", f"{type(e).__name__}: {e}") from e
    p = LinkParser()
    p.feed(html)
    d = {}
    for h, t in p.links:
        u = to_video_url(urljoin(url, h))
        if rank(u) != 0:
            continue
        if u not in d:
            d[u] = {"title": t, "url": u, "why": "link on the page", "source": "page", "texts": []}
        elif len(t) > len(d[u]["title"]):
            d[u]["title"] = t
        if t and t not in d[u]["texts"]:
            d[u]["texts"].append(t)
    return list(d.values())


# 4. LLM pick
# Picked schema
class Picked(BaseModel):
    ids: list[int]


# Pick relevant videos
def pick_relevant(cands, topic, n=5):
    if not cands:
        return []
    lines = []
    for i, x in enumerate(cands):
        k = [t for t in (x.get("texts") or [x["title"]]) if len(re.findall(r"[^\W\d_]{2,}", t)) >= 3]
        lines.append(f"{i}. {' / '.join(k)[:200] or x['title']}")
    msgs = [{"role": "system",
             "content": 'You select talks from a numbered list. Reply with ONLY one JSON object: {"ids": [numbers]}.'},
            {"role": "user",
             "content": f"Topic: {topic}\nReturn the numbers of at most {n} talks whose MAIN subject is exactly this "
                        f"topic, not talks that only touch it or are about a broader field. Best first.\n\n"
                        + "\n".join(lines)}]
    text, backend = llm.chat(msgs, max_tokens=max(60, 10 + 4 * n))
    m = re.search(r"\{.*\}", text, re.S)
    try:
        ids = Picked.model_validate_json(m.group()).ids if m else []
    except Exception:
        ids = []
    log_event("pick_relevant", topic=topic, n_cands=len(cands), ids=ids, backend=backend)
    return [cands[i] for i in dict.fromkeys(ids) if 0 <= i < len(cands)][:n]


# 5. find_videos
def find_videos(topic, start_url=None, n=5, use_agents=True, deep=False):
    t = time.time()
    out = {"topic": topic, "start_url": start_url, "path": None, "videos": [], "rejected": [], "error": None}
    page_reason = None
    if not start_url:
        out["path"] = "ytsearch"
        try:
            with YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True, "logger": QuietLogger()}) as y:
                i = y.extract_info(f"ytsearch{2 * n}:{topic}", download=False)
            c = [{"title": e.get("title") or "", "url": e.get("url") or "", "why": "ytsearch", "source": "ytsearch"}
                 for e in i.get("entries") or [] if e.get("duration") and 120 <= e["duration"] <= 2700]
            out["videos"], out["rejected"] = check_videos(pick_relevant(c, topic, n), backend="ytsearch")
        except Exception as x:
            out["error"] = f"{type(x).__name__}: {x}"[:300]
    else:
        try:
            out["videos"], out["rejected"] = check_videos(pick_relevant(page_links(start_url), topic, n), backend="page")
            out["path"] = "page"
        except PageError as x:
            page_reason = x.reason
            out["error"] = f"page: {x.reason}: {x.detail}"[:300]
        except Exception as x:
            page_reason = type(x).__name__
            out["error"] = f"page: {type(x).__name__}: {x}"[:300]
    if not use_agents:
        out["agents"] = "skipped: use_agents=False"
    elif len(out["videos"]) >= n:
        out["agents"] = "skipped: enough videos"
    elif not start_url:
        out["agents"] = "skipped: no start_url"
    elif page_reason == "ssl":
        out["agents"] = "skipped: ssl"
    else:
        try:
            from . import agents
        except ImportError:
            out["agents"] = "unavailable"
        else:
            try:
                good, bad, p = agents.find(topic, start_url, n - len(out["videos"]), use_local=deep)
                d = {}
                for v in out["videos"] + good:
                    d.setdefault(v["url"], v)
                out["videos"], out["rejected"] = list(d.values())[:n], out["rejected"] + bad
                out["path"] = (out["path"] + "→" if out["path"] else "") + p
                out["agents"] = p
            except Exception as x:
                out["agents"] = f"error: {type(x).__name__}: {x}"[:300]
    out["seconds"] = round(time.time() - t, 1)
    log_event("find_videos", topic=topic, start_url=start_url, path=out["path"], n_ok=len(out["videos"]),
              reasons=sorted({x["reason"] for x in out["rejected"]}), seconds=out["seconds"], error=out["error"],
              agents=out.get("agents"))
    return out
