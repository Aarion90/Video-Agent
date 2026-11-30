# Local LLM server
import os
import shlex
import subprocess
import sys
import time

import psutil
from openai import APIError, OpenAI

from . import config as C

# Default model
LOCAL_DEFAULT = "mlx-community/Qwen2.5-14B-Instruct-4bit"


# Local model name
def _local(m=None):
    m = m or C.LLM_MODEL
    return m if m.startswith("mlx-community/") else LOCAL_DEFAULT


# Find the server
def find_server():
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        x = p.info["cmdline"] or []
        if any("mlx_lm.server" in a for a in x) and "--port" in x and x[x.index("--port") + 1] == str(C.LLM_PORT):
            out.append(p)
    return out


# Server model
def server_model(p):
    try:
        x = p.cmdline()
    except psutil.Error:
        return None
    return x[x.index("--model") + 1] if "--model" in x else None


# Stop the server
def stop_server():
    n = 0
    for p in find_server():
        p.terminate()
        try:
            p.wait(timeout=15)
        except psutil.TimeoutExpired:
            p.kill()
        n += 1
    C.PID_FILE.unlink(missing_ok=True)
    return n


# Start the server
def start_server(model=None, cache=None):
    C.LOGS.mkdir(parents=True, exist_ok=True)
    log = C.LOGS / "mlx_server.log"
    cmd = " ".join(shlex.quote(str(a)) for a in [sys.executable, "-m", "mlx_lm.server", "--model", _local(model),
                                                  "--port", C.LLM_PORT, "--prompt-cache-bytes",
                                                  cache or C.LLM_PROMPT_CACHE])
    out = subprocess.run(["/bin/sh", "-c", f"nohup {cmd} >> {shlex.quote(str(log))} 2>&1 & echo $!"],
                         capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL, start_new_session=True)
    pid = int(out.stdout.strip())
    C.PID_FILE.write_text(str(pid))
    return pid


# Health check
def llm_ok(model=None, timeout=60):
    try:
        r = OpenAI(base_url=C.LLM_BASE, api_key="local", max_retries=0, timeout=timeout).chat.completions.create(
            model=_local(model), messages=[{"role": "user", "content": "Say OK."}], max_tokens=1)
        return bool(r.choices)
    except Exception:
        return False


# Ensure the server
def ensure_server(model=None, wait=180):
    m = _local(model)
    x = find_server()
    if x and all(server_model(p) == m for p in x):
        pid = x[0].pid
        C.PID_FILE.write_text(str(pid))
        t = time.time()
        while time.time() - t < 30:
            if llm_ok(m, timeout=10):
                return pid
            time.sleep(3)
        print(f"⚠️ server {pid} ({m}) does not answer within ~30″ → stop + start (once)")
    if x:
        stop_server()
    pid = start_server(m)
    t = time.time()
    while not llm_ok(m, timeout=10):
        if time.time() - t > wait:
            raise RuntimeError(f"the server ({m}) did not answer within {wait}″")
        time.sleep(3)
    return pid


# API or local client
def get_client():
    k = os.getenv("LLM_API_KEY")
    if k and not C.LLM_MODEL.startswith("mlx-community/"):
        return OpenAI(base_url=C.LLM_API_BASE_URL, api_key=k, max_retries=0, timeout=30), C.LLM_MODEL, "api"
    return OpenAI(base_url=C.LLM_BASE, api_key="local"), _local(), "local"


# Chat call
def chat(messages, max_tokens=300):
    x, m, b = get_client()
    try:
        r = x.chat.completions.create(model=m, messages=messages, max_tokens=max_tokens, temperature=0)
    except APIError as e:
        if b == "local":
            raise
        print(f"⚠️ API → local ({type(e).__name__}, {getattr(e, 'status_code', None)})")
        x, m, b = OpenAI(base_url=C.LLM_BASE, api_key="local"), _local(), "local"
        r = x.chat.completions.create(model=m, messages=messages, max_tokens=max_tokens, temperature=0)
    if r.choices[0].finish_reason == "length":
        print(f"⚠️ truncated at {max_tokens} tokens")
    return r.choices[0].message.content, b
