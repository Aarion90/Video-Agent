# Local browser agent
import os
os.environ.update(ANONYMIZED_TELEMETRY="false", BROWSER_USE_VERSION_CHECK="false", BROWSER_USE_CLOUD_HINTS="false")
import argparse, asyncio, json
from urllib.parse import urlparse
from pydantic import BaseModel
from browser_use import Agent, BrowserProfile, ChatOpenAI, Tools

# Agent settings
L = "mlx-community/Qwen2.5-14B-Instruct-4bit"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
VIDEO_SITES = ("youtube.com", "youtu.be", "vimeo.com")
BLOCKED = ["input", "send_keys", "upload_file", "select_dropdown", "evaluate", "write_file", "replace_file", "read_file",
           "save_as_pdf", "search"]


# Video result
class Video(BaseModel):
    title: str
    url: str
    why: str


# Video list schema
class VideoList(BaseModel):
    videos: list[Video]


# Run the agent
async def run(a, out):
    host = (urlparse(a.url).hostname or "").removeprefix("www.")
    llm = ChatOpenAI(model=a.model, base_url=a.base_url, api_key="local",
                     add_schema_to_system_prompt=True, dont_force_structured_output=True,
                     max_retries=0, max_completion_tokens=2048)
    profile = BrowserProfile(headless=True, user_data_dir=None, executable_path=CHROME,
                             allowed_domains=[f"*.{host}"] + [f"*.{d}" for d in VIDEO_SITES],
                             enable_default_extensions=False)
    task = f"{a.goal} Return up to {a.max_videos} videos: the title, the full URL of the video page, and why it fits."
    agent = Agent(task=task, llm=llm, browser_profile=profile, output_model_schema=VideoList,
                  tools=Tools(exclude_actions=BLOCKED),
                  initial_actions=[{"navigate": {"url": a.url, "new_tab": False}}],
                  use_vision=False, use_judge=False, max_failures=3, llm_timeout=a.llm_timeout)
    h = await agent.run(max_steps=a.steps)
    urls = list(dict.fromkeys(u for u in h.urls() if u))
    out.update(outcome="done" if h.is_done() and h.is_successful() else ("gave_up" if h.is_done() else "not_done"),
               success=h.is_successful(), steps=h.number_of_steps(), urls=urls, url_after=urls[-1] if urls else a.url)
    errs = [e for e in h.errors() if e]
    real = [e for e in errs if "maximum steps" not in e]
    out["n_errors"] = len(real)
    if errs and not h.is_done():
        out["error"] = (real or errs)[-1][:300]
    try:
        v = h.structured_output
        if v is not None:
            out["videos"] = [x.model_dump() for x in v.videos]
    except Exception as e:
        out["error"] = f"bad output: {type(e).__name__}"
        out["final"] = (h.final_result() or "")[:500]


# Entry point
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--goal", required=True)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--max-videos", type=int, default=5)
    p.add_argument("--model", default=L)
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--llm-timeout", type=int, default=120)
    a = p.parse_args()
    out = {"backend": "local", "goal": a.goal, "url": a.url, "outcome": "crashed", "success": None,
           "url_after": a.url, "steps": 0, "urls": [], "videos": [], "error": None, "n_errors": 0}
    try:
        asyncio.run(run(a, out))
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    print(json.dumps(out, ensure_ascii=False))


# Run as a script
if __name__ == "__main__":
    main()
