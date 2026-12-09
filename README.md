<p align="center"><img src="images/header.svg" alt="Video Agent" width="100%"></p>

<p align="center">

![Python-3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white) ![Apple Silicon-MLX](https://img.shields.io/badge/Apple_Silicon-MLX-000000?style=for-the-badge&logo=apple&logoColor=white) ![Whisper-large-v3-turbo](https://img.shields.io/badge/Whisper-large--v3--turbo-74AA9C?style=for-the-badge) ![Qwen2.5-14B](https://img.shields.io/badge/Qwen2.5-14B-8E6CEF?style=for-the-badge) ![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white) ![yt-dlp](https://img.shields.io/badge/yt--dlp-F25C54?style=for-the-badge&logo=youtube&logoColor=white)

</p>

<h3 align="center">Video Agent · v1.2</h3>

Give it a **topic**: it finds talks on YouTube, downloads only the audio, transcribes it locally with Whisper and builds a searchable library. Then ask a **question**: it answers **only from that library**, with citations like `[V1 @ 01:39]` and a link that jumps to the right second, and it says *"This is not in the library."* when it does not know. A mentored project with **Leoson Hoay** (MentorCruise).

<table align="center"><tr>
<td align="center" width="25%"><h2>🎯<br>0.92</h2><sub>hit@5 on the English eval set</sub></td>
<td align="center" width="25%"><h2>⚡<br>0.05</h2><sub>Whisper real-time factor (mps)</sub></td>
<td align="center" width="25%"><h2>🏠<br>3 models</h2><sub>LLM, Whisper, embeddings run locally</sub></td>
<td align="center" width="25%"><h2>🧪<br>0/0/0/0</h2><sub>false refusals · false answers · invalid · unsupported</sub></td>
</tr></table>

<p align="center"><sub>Measured on one MacBook with small evaluation sets (n = 13), so the numbers are indicative: see the known limitations below.</sub></p>

## 🎬 1. What it does

**Topic → videos → audio → transcription → local library → questions.** It answers only from the library, with citations `[V1 @ mm:ss]` and an `&t=` link to the right second; otherwise it says "This is not in the library.".

It accepts questions **in English only** and always answers and refuses **in English** (since v1.2). A question with Greek characters gets "Please ask your question in English.", without a search and without the LLM.

**Local-first** on a MacBook Pro M5 Pro (48 GB): the LLM, Whisper and the embeddings run locally. The only external service with a cost is the browser agent Jev (TypeSafe), with a limit of 18.


## 🔀 2. Flow

```mermaid
flowchart TD
  subgraph S1["va collect"]
    A["topic"] --> B{"finder"}
    B -->|"--site URL"| C["the page's links"]
    B -->|"no --site"| D["ytsearch (yt-dlp)"]
    C --> E["pick_relevant (14B)"]
    D --> E
    E -->|"videos missing + --site"| F["jev (TypeSafe, budget)"]
    F -->|"--deep"| G["local agent (browser-use + 14B)"]
    E --> H["checks BEFORE the download: domain · exists · duration"]
    F --> H
    G --> H
    H --> I["yt-dlp: audio only → data/raw/ + catalog data/videos.jsonl"]
  end
  subgraph S2["va ingest"]
    J["Whisper large-v3-turbo (mps)"] --> K["chunks 180/300/40 words"]
    K --> L["summaries per video (14B)"]
    L --> M["SQLite: data/library.db"]
    M --> N["e5: data/chunk_index.npz"]
  end
  subgraph S3["va search / va ask"]
    O["question"] --> V{"Greek characters?"}
    V -->|"yes"| W["Please ask your question in English. (no search, no LLM)"]
    V -->|"no"| P{"top1 ≥ 0.75"}
    P -->|"no"| Q["This is not in the library. (no LLM)"]
    P -->|"yes"| R["ranking with the English question"]
    R --> S["context k=5 → 14B"]
    S --> T["label check by the code → [V1 @ mm:ss] + &t="]
    T --> U["answer in English"]
  end
  I --> J
  N --> O
```

- **`collect`:** first the cheap sources (the page's links or ytsearch) and then, only if videos are missing, the agents. jev runs only with `--site`, the local agent only with `--deep`. Before every download the domain is checked, whether the video already exists (`exists`) and its duration. The catalog is written **last**, after the file has been verified.
- **`ingest`:** it does only what is missing: transcripts and summaries from the cache, vectors with reuse per text. An error in one video is written to the log, and the run continues.
- **`ask`:** `in_library` and the valid labels are decided by the **code**, not by the LLM. Since v1.2 the input, the search, the answer and the refusal are all in English: the ranking uses only the question itself (no translation, no el+en).

## ⚙️ 3. Installation

```zsh
git clone https://github.com/Aarion90/Video-Agent.git
cd Video-Agent
uv venv --python 3.12 --seed .venv      # CPython 3.12
source .venv/bin/activate
pip install -e .                         # a new Mac: the dependencies of pyproject.toml
cp .env.example .env && chmod 600 .env   # then write your own keys in .env (both are optional)
va --help
```

Requirements: a Mac with Apple Silicon (the LLM runs with `mlx-lm`) and Python 3.12 (`uv` installs it).

- On this Mac the installation was done with `pip install --no-deps --no-build-isolation --no-index -e .`. The packages were already there, so there was **no download** and **no version change**. The command is `.venv/bin/va` (`video_agent.cli:main`).
- **`av<19` is intentional.** faster-whisper 1.2.1 calls `av.open(…, metadata_errors="ignore")`, a parameter that PyAV removed in v19. faster-whisper asks only for `av>=11`, so without the limit pip would upgrade it and the transcription would break.

**Models, offline.** The code sets `HF_HUB_OFFLINE=1` (`setdefault`, before any other import), so the models are read **only** from the local Hugging Face cache (`~/.cache/huggingface/hub`). On a new Mac they are downloaded **once**, with `HF_HUB_OFFLINE=0`.

| model | role | size |
|---|---|---|
| `mlx-community/Qwen2.5-14B-Instruct-4bit` | LLM (`mlx_lm.server`, `127.0.0.1:8080`) | 8.32 GB |
| `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | transcription (faster-whisper `large-v3-turbo`, mps, float16) | 1.62 GB |
| `intfloat/multilingual-e5-base` | embeddings (sentence-transformers) | 1.13 GB |
| `mlx-community/Qwen2.5-32B-Instruct-4bit` | only for a 14B ↔ 32B comparison, **not** needed | 18.44 GB |

Size on disk from `huggingface_hub.scan_cache_dir()`. The 3 necessary models take ~11.1 GB. In RAM the 14B takes ~8.3 GB, plus the prompt cache, which has a limit of 8 GB.

**The server.** `va server start` starts `mlx_lm.server` with a double fork (PPID 1), so that it lives independently of the Terminal. `va collect`, `va ingest` and `va ask` start it by themselves if it is not running (`ensure_server`). `va search` does **not** start it, and neither does `va ask` with a rejected (Greek) question.

**The 2 external venvs in `vendor/`** (in `.gitignore`). They are separate, because they have their own dependencies. They are called as subprocesses:

| folder | what | script |
|---|---|---|
| `vendor/typesafe-computer-use/.venv` | jev (System One / Jev, TypeSafe API) | `src/jev_browser_run.py` |
| `vendor/bu-venv` | browser-use 0.13.14 + the local 14B | `src/bu_run.py` |

If they are missing, the agents write `unavailable`, and `collect` continues with what it found.

**Optional: setting up the 2 agents** (only for `va collect --site` and `--deep`):

```zsh
git clone https://github.com/awlevin/typesafe-computer-use vendor/typesafe-computer-use
(cd vendor/typesafe-computer-use && uv sync)                     # → vendor/typesafe-computer-use/.venv
uv venv --python 3.12 --seed vendor/bu-venv
vendor/bu-venv/bin/pip install "browser-use==0.13.14"
```

## ▶️ 4. Usage

```zsh
va status                         # settings (without keys), budget, counts, server
va server start|stop|status       # the local LLM server (mlx_lm.server, :8080)
va collect "topic" [--site URL] [--url URL …] [-n 5] [--max-minutes 45] [--no-agents] [--deep]
va ingest [--force]               # --force: rebuilds transcripts and summaries
va search "question" [-k 5] [--json]
va ask "question" [-k 5] [--json]
```

**The flags of `collect`:**

| flag | what it does |
|---|---|
| `--site URL` | starts from a page (e.g. a conference page). **Only** then can the agents run (TypeSafe cost) |
| `--url URL …` | specific videos, without a search. Reproducible, unlike ytsearch |
| `-n` | at most this many videos (default 5) |
| `--max-minutes` | maximum duration (default 45′). Longer ones are cut **before** the download |
| `--no-agents` | without browser agents → 0 TypeSafe cost |
| `--deep` | also the local agent (slow, ~11′) |

**Reminders:**
- **Always quotes around the questions.** In zsh `;` ends the command and `?` is a file pattern ("no matches found").
- **stdout** has only the result. Progress and warnings go to **stderr**. That is why e.g. `va ask "…" --json | jq .answer` works, and the JSON does not contain `messages`.
- **v1.2:** questions in English only. A question with Greek characters gets `Please ask your question in English.` (exit code 0), without a search, without the LLM and without starting the server. `va search` answers the same way.
- `va search` prints `top1` (the score that the floor judges, 0.75), the ranking (`original`) and the hits with their links.

**A test run from the Terminal** (29/11/2026, topic "Model Context Protocol", v1.0). Three of its questions were in Greek; here they are shown in English, with the times of that run:

| command | real |
|---|---|
| `va status` | 0.52″ |
| `va collect "Model Context Protocol" -n 3 --max-minutes 30` | 29.34″ |
| `va ingest` | 115.25″ (60% of the total) |
| `va search "What is the Model Context Protocol?"` | 4.10″ |
| `va ask "What is the Model Context Protocol and what problem does it solve?"` | 20.33″ |
| `va ask "How does an MCP server expose tools to an LLM?"` | 8.14″ |
| `va ask "How do I make moussaka?"` | 4.14″ |
| `va ask "Why do computer-use agents need vision?"` | 11.21″ |
| `va status` | 0.41″ |
| **total** | **193″ (3.2′)** |

```zsh
$ va collect "Model Context Protocol" -n 3 --max-minutes 30          # 29.3″
collect «Model Context Protocol» · path ytsearch · got 2 · skipped 1 · 27.9′ · 28.9″
  got      eur8dUO9mvE    3.8′  What is MCP? Integrate AI Agents with Databases & APIs
  got      E2DEHOEbzks   24.1′  Model Context Protocol (MCP) Explained for Beginners: AI Fli
  skipped  GuTcle5edjk  duration (38.7′)

$ va ask "How does an MCP server expose tools to an LLM?"            # 8.1″
An MCP server exposes tools to an LLM by executing something that goes to a database, to an API, or a local piece of code, based on the request from the MCP host. When the MCP host asks for a tool result, the MCP server executes the necessary action and replies with a response, which is then sent back to the LLM.

Sources:
  [V1 @ 01:39] · What is MCP? Integrate AI Agents with Databases & APIs · https://www.youtube.com/watch?v=eur8dUO9mvE&t=99s
  [V1 @ 02:42] · What is MCP? Integrate AI Agents with Databases & APIs · https://www.youtube.com/watch?v=eur8dUO9mvE&t=162s

$ va status                                                          # 0.4″ (3 of the lines)
budget             {'limit': 18.0, 'spent': 0.004721, 'reserved': 0, 'remaining': 17.995279, 'n_reserved': 0}
counts             {'videos': 6, 'transcripts': 6, 'summaries': 6, 'chunks': 85, 'vectors': 85, 'db': (6, 85), 'translations': 45}
server             {'pids': [19890], 'model': 'mlx-community/Qwen2.5-14B-Instruct-4bit', 'llm_ok': True}
```

(The v1.0 output was partly in Greek; the lines above are the English ones, and in v1.2 the label before the links is `Sources:`.)

**v1.2 examples** (30/11/2026, the same `ask()` that `va ask` calls):

```zsh
$ va ask "Why do computer-use agents need vision?"                   # 6.6″ · reason llm · ranking original
Computer-use agents need vision because the web was built for human consumption, and thus, the source of truth is the pixels on the screen, not the underlying code. This means agents must interpret visual elements to operate effectively on the web.

Sources:
  [V1 @ 11:33] · Computer-use models will agentify the web, not APIs — Dhruv Batra, Yutori · https://www.youtube.com/watch?v=Ki980nV0__0&t=693s
  [V1 @ 14:55] · Computer-use models will agentify the web, not APIs — Dhruv Batra, Yutori · https://www.youtube.com/watch?v=Ki980nV0__0&t=895s

$ va ask "How does the browser-use agent loop work?"                 # 4.3″ · reason llm
The agent operates in a continuous loop with four phases: observation, state evaluation, action synthesis, and tool dispatch. In observation, it captures viewport pixels and pruned DOM accessibility trees. State evaluation compares the current page contents against user goals. Action synthesis generates structured JSON commands. Finally, tool dispatch executes actions like mouse clicks and keyboard typing. After dispatch, the agent pauses to await DOM stabilization and network responses.

Sources:
  [V1 @ 02:27] · Browser-Use: The Viral Open-Source Web AI Agent Explained (Full Tutorial) · https://www.youtube.com/watch?v=iATBIwElwkE&t=147s

$ va ask "How do I file a tax return?"                               # 1.8″ · top1 0.816 passes the floor → the LLM refuses
This is not in the library.

$ va ask "Why do computer-use agents need vision?" — asked in Greek  # 0.4″ · reason non_english · no search, no LLM
Please ask your question in English.
```

## 🔑 5. Environment variables

Names only, **never key values**. The keys go into `.env` at the root of the project (`chmod 600`, in `.gitignore`). `.env` is written **only** by the user. `.env.example` has the names, without values.

| name | default | what it does |
|---|---|---|
| `LLM_MODEL` | `mlx-community/Qwen2.5-14B-Instruct-4bit` | the model. If it starts with `mlx-community/` → local (`mlx_lm.server`), otherwise an API |
| `LLM_PORT` | `8080` | the port of the local server (`http://127.0.0.1:8080/v1`) |
| `LLM_PROMPT_CACHE` | `8GB` | the limit of the prompt cache of `mlx_lm.server` |
| `LLM_API_BASE_URL` | `https://api.openai.com/v1` | the API's base URL. Careful: **not** `LLM_BASE_URL` |
| `LLM_API_KEY` | — (empty) | the API key. If it is missing or empty → always local |
| `TYPESAFE_API_KEY` | — (empty) | Jev's (TypeSafe) key. It is passed **only** to jev's subprocess |
| `VA_HOME` | the project folder (`parents[2]` of `config.py`) | the root (`data/`, `.env`). E.g. a temporary home for tests |
| `VA_BUDGET_FILE` | `data/budget.json` | the file of the TypeSafe budget (tests on a copy) |
| `VA_BUDGET_LIMIT` | `18` | the limit (€ = $) when a new `budget.json` is created |
| `HF_HUB_OFFLINE` | `1` (`setdefault` in `config.py`) | models only from the cache. `0` only for the first download |

`ANSWER_LANG` is **no longer** an environment variable: since v1.2 it is fixed to `en` in `config.py`, and the `auto` option of v1.1 was removed. `REWRITE` is `off` (the translation is *unused since v1.2*).

`va status` shows only whether each key exists (`has_llm_key`, `has_typesafe_key`: `True`/`False`), never the value.

## 🗂️ 6. Data (`data/`)

The **files are the source of truth**. The functions read from them, not from variables in memory. The whole `data/` is in `.gitignore`.

| file | what it holds |
|---|---|
| `data/videos.jsonl` | the catalog: one line per video, written with a lock and `fsync` |
| `data/raw/` | the audio (`.m4a`) and yt-dlp's `.info.json` |
| `data/transcripts/` | transcripts with timestamps, one JSON per video |
| `data/chunks.jsonl` | the chunks (180/300/40 words) |
| `data/summaries/` | summaries, one JSON per video |

**Derived**, rebuilt from the above with `va ingest` without an LLM:
- `data/library.db`: SQLite (`videos`, `chunks`). Title and URL **only** in the catalog, with a JOIN.
- `data/chunk_index.npz`: the e5 vectors and the ids, with reuse per chunk text.

**Other:**
- `data/translations.json`: the old cache of question translations (unused since v1.2).
- `data/budget.json`: the TypeSafe budget (with `budget.json.lock`).
- `data/logs/decisions.jsonl`: every decision and event (`log_event`). One log for every `va` command.
- `data/eval/`: the **frozen** evaluation sets:
  - `retrieval.jsonl` (26 questions, el/en, written by the 14B; md5 `eb80830b…`). **The default set since v1.2 is its 13 English questions** (`lang == "en"`);
  - `retrieval_v2_en.jsonl` (v1.2): 13 hand-written questions in natural English, on the same chunks.
- `data/lora/`: the pairs for LoRA (§9).

## 📊 7. Decisions with measurements

| decision | measurement |
|---|---|
| Finding first from the page's links (or ytsearch). Agents only if videos are missing | page: **5/5 in ~11″** · agents: **2.5–11′** per run (local 7 steps in 11.2′) |
| `pick_relevant` also on ytsearch (asks for 2n, keeps n) | 6 → 3 in 8.5″ · it cuts videos that look like ads |
| Whisper `large-v3-turbo` on `mps` (float16) | **rtf ~0.05** (92″ for 27.9′ of audio) |
| Chunks of **180 / 300 / 40** words, with the chapters as preferred cut points | 43–206 words per chunk |
| **Floor 0.75** on the `top1` of the question, without an LLM | on 0.779–0.880 · off 0.731–0.829 → it cut 2/8 off, 0 on |
| **k = 5** | @5 is what counts for `ask`; 8 added nothing |
| **Variant C** (the code decides `in_library`) + `norm_label` + a robust parser (`repaired`) + **1 retry** on `truncated` | A: 4/4 refusals (even on the 2 that can be answered) → C: correct answers · then 0 false refusals and 0 invalid labels |
| **14B** instead of the 32B | 11.2″ versus 16.8″ (+50%) · wins 3 / 4 / = 1 (blind 2 / 3 / 1) · false refusals 1 / 2 → the rule "32B only with ≥ +2 on the blind ones" is not met |
| Prompt cache with a limit of **8 GB** | without a limit it reached 27 GB → Metal "Insufficient Memory" · with 8 GB ≤ 7.7 GB |
| The server with a **double fork** (PPID 1) | `start_new_session` was not enough, because ipykernel terminates all its descendants on a Restart · with a double fork, the same PID (19890) and `llm_ok` True after a Restart |
| Answers in English (`ANSWER_LANG = "en"`, v1.1) | 0/9 answers with Greek · 0/0/0/0 · an English refusal also for an off-topic question that passes the floor |
| **English only** (v1.2): input, search, answers, evaluation, LoRA | Greek questions → `Please ask your question in English.` with 0 searches and 0 LLM calls (4/4) · 6 `TESTS` in English **0/0/0/0** · hit@5 on the English set **0.92** (target ≥ 0.92) · `retrieval_v2_en` hit@5 0.85 · `qa_en.jsonl` 15 pairs (8 + 7), 0 Greek characters |
| Regression on the 6 `TESTS` | false refusals / false answers / invalid / unsupported = **0/0/0/0**, with 49 **and** 85 chunks, and again in v1.2 |

## ⚠️ 8. Known limitations

Everything was measured on this MacBook, with small n. The numbers are **indicative**.

- **English only, by characters.** Any Greek character rejects the question, even one symbol in an English question (e.g. a single Greek letter used as a symbol, such as beta). Other languages are **not** detected: a French question is searched as it is, and the answer is in English.
- **ytsearch is not reproducible.** The same search with `pick_relevant`, one minute later, chose another pair of videos, and that happened twice. A 2nd `va collect` on the same topic may download other videos. For a repeat there is `--url`.
- **The floor cuts little; the LLM is the main defence.** In v1.2, 7 of the 8 English off-topic questions passed the 0.75 floor (only the World Cup question was cut), and the LLM refused all 7. In an earlier test (v1.0) the margin of the floor narrowed as the library grew (49 → 85 chunks).
- **Cut at 900 tokens.** Long answers are cut (`truncated`): 1 in 14 in one test, with Greek answers. Now there is 1 retry with 1,800 tokens (`retried True`). If it is cut again, `reason truncated` stays and the answer is a refusal.
- **The local agent is slow.** browser-use with the 14B made 7 steps in 11.2′, while jev finished in 9.8″. That is why it runs only with `--deep`.
- **The evaluation sets are small (n = 13).** One question changes hit@k by 0.077, so hit@5 0.92 (`retrieval.jsonl` en) and 0.85 (`retrieval_v2_en.jsonl`) are indicative. The English questions of `retrieval.jsonl` were written by the 14B from the chunks themselves and copy their words (0.48), so they are optimistic; `retrieval_v2_en` is a translation of questions written by hand.
- **Supported ≠ answers.** `check_answer` checks that every label and every phrase is supported by the cited chunks, **not** that the answer answers the question. In v1.1 the "loop" question was answered with take control / JavaScript instead of the 4 phases and passed the check; in v1.2, with the English question, it is answered with the 4 phases, but the check would not have seen the difference.
- **The choice of the 14B rests on Greek answers, judged by an LLM.** That comparison was about Greek answers, it was judged by an LLM, not by a person, and 2/8 pairs were not blind. No comparison has been made on English answers.

## 🧪 9. Data for LoRA (v2)

One JSON per line, in the chat format `{"messages": [system, user, assistant]}` (each message `{"role", "content"}`), with the **same** prompt as production.

| file | pairs | what it is |
|---|---|---|
| `data/lora/qa_en.jsonl` | 15 | **the default since v1.2**: 8 answers and 7 refusals, English questions and English targets. Assistant = `{"answer", "citations"}` with normalized valid labels; every user message ends with `Answer language: English` |
| `data/lora/summaries.jsonl` | 6 | one per video: transcript → summary (JSON, English). Rebuilt in full on every `va ingest` with the current prompt |

**Which pairs go in:**
- **In** go only those that pass `check_answer`, i.e. 0 invalid labels and 0 unsupported phrases. The **LLM's refusals** (`reason llm`) go in too, as well as `repaired` answers, where the code builds the assistant message.
- **Out** stay the floor's refusals (`floor`: no LLM call), as well as `truncated`, `parse_error`, `llm_error`, `empty` and `non_english`.

**Known problems:**
- an inconsistent style: only a few answers have a label inside the text;
- 15 pairs are few.

The **"teacher"** of v2 will be an API (with a key, within the budget) or an **English open model**, run locally; the targets and the human evaluation set will be **in English**.

## 🔒 10. Security

- **Keys only in `.env`** (`chmod 600`). `data/`, `vendor/`, `.venv/` are in `.gitignore` too. The code reads the keys at the moment of use, and they do not go into constants or logs.
- **SSL never without verification.** The certificate check is always made with certifi, and `nocheckcertificate` is never used. A site with a certificate error → `skipped: ssl`, and it is **not** sent to an agent.
- **jev only on public pages.** A list of domains applies (`ALLOWED`: youtube.com, youtu.be, vimeo.com, ai.engineer), and the domain is checked **before** every yt-dlp call. The browser has a clean profile, without logins and cookies.
- **TypeSafe budget 18 (€ = $):**
  - `reserve` of the estimate before the run → `settle` with the real usage afterwards;
  - with an `fcntl` lock and `fsync` + `os.replace`;
  - if the estimate exceeds the balance → `skipped_budget`, without a run;
  - no retry on 402/429/timeout;
  - spent so far: 0.004721 (balance 17.995279).
- **The subprocesses (jev, browser-use) run with a clean environment.** `VIRTUAL_ENV`, `PYTHONPATH`, `PYTHONHOME` and every `*_API_KEY` / `*_TOKEN` / `*_SECRET` are removed, except `TYPESAFE_API_KEY`, which is passed only to jev. In browser-use telemetry is off (`ANONYMIZED_TELEMETRY=false`) and `enable_default_extensions=False` applies.
- The LLM server listens only on `127.0.0.1`. Nothing is deleted automatically: neither the catalog nor the cache entries.

## 🚀 11. v2 (next steps)

- **LoRA with a teacher**: an API or an English open model, with English targets (§9).
- **An English human evaluation set**, written by a person, not by an LLM, and larger than n = 13.
- **One label format inside the text** (1-shot), with a schema of only `{answer}`; the same in the prompt and in the targets.
- **More questions**, generated from the chunks (15 pairs are few).
- **A reranker** (cross-encoder) for relevance, instead of the absolute e5 floor.
- **A relevance check** of the answer against the question, e.g. question ↔ answer similarity or an LLM judge (§8).
- **A comparison 14B ↔ 32B on English answers**, judged by a person (§8).
- **`scripts/`** for `bu_run.py` / `jev_browser_run.py`. Today they are in `src/`, which the editable `.pth` puts on the path in full.
- **`collect` should fill `n`:** when a video is cut for its duration, continue to the next candidates (in one test run, 2 of 3).
- **A new measurement of the floor** with a larger library.


<p align="center"><img src="images/footer.svg" width="100%"></p>

<p align="center"><sub>A mentored project with <b>Leoson Hoay</b> (MentorCruise).<br>
Made by <b>Angelos Stavrakoglou</b> · <a href="https://www.linkedin.com/in/angelos-stavrakoglou">LinkedIn</a> · <a href="https://github.com/Aarion90">more projects</a></sub></p>
