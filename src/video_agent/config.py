# Settings and paths
import os

# Offline models
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pathlib import Path

from dotenv import load_dotenv

# Paths
ROOT = Path(os.getenv("VA_HOME", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
LOGS = DATA / "logs"
PID_FILE = DATA / "mlx_server.pid"

# Keys from .env
load_dotenv(ROOT / ".env")

# LLM settings
LLM_MODEL = os.getenv("LLM_MODEL", "mlx-community/Qwen2.5-14B-Instruct-4bit")
LLM_PORT = int(os.getenv("LLM_PORT", "8080"))
LLM_BASE = f"http://127.0.0.1:{LLM_PORT}/v1"
LLM_PROMPT_CACHE = os.getenv("LLM_PROMPT_CACHE", "8GB")
LLM_API_BASE_URL = os.getenv("LLM_API_BASE_URL", "https://api.openai.com/v1")
ANSWER_LANG = "en"

# Search and chunks
EMB_REPO = "intfloat/multilingual-e5-base"
FLOOR = 0.75
K = 5
REWRITE = "off"
TARGET, MAX, MIN = 180, 300, 40


# Settings summary
def summary():
    return {"ROOT": str(ROOT), "LLM_MODEL": LLM_MODEL, "LLM_PORT": LLM_PORT, "LLM_BASE": LLM_BASE,
            "LLM_PROMPT_CACHE": LLM_PROMPT_CACHE, "LLM_API_BASE_URL": LLM_API_BASE_URL, "EMB_REPO": EMB_REPO,
            "FLOOR": FLOOR, "K": K, "REWRITE": REWRITE, "ANSWER_LANG": ANSWER_LANG, "TARGET": TARGET, "MAX": MAX, "MIN": MIN,
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"), "has_llm_key": bool(os.getenv("LLM_API_KEY")),
            "has_typesafe_key": bool(os.getenv("TYPESAFE_API_KEY"))}
