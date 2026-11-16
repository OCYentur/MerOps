# MerOps Agent

An assistant for a product & operations team. It answers questions from the
product catalog, books reservations on Google Calendar and replies to email -
from a web chat, from Slack, or from the terminal.

Built as a plain agent loop with no framework in the way:

| Part | What it is | Where it lives |
|---|---|---|
| **Model** | turns a transcript into "call a tool" or "I'm done" | `agent/llm.py` |
| **Tools** | schemas + sandboxed functions the model may invoke | `agent/tools.py`, `agent/actions/` |
| **Loop** | think → act → observe, until the model stops asking for tools | `agent/loop.py` |
| **State** | the message list, persisted in SQLite | `agent/memory.py` |

Runtime dependencies: **none** (standard library only), plus `tzdata` on
Windows because that OS ships no timezone database.

---

## Quick start

```bash
# 1. toolchain (uv installs a managed Python; any 3.11+ works)
uv venv --python 3.12
uv pip install -e .            # or: pip install -e .

# 2. configuration
cp .env.example .env           # then edit .env

# 3. check what is wired up
python -m agent.main doctor

# 4. talk to it
python -m agent.main "which espresso machines do you sell?"
```

Without `LLM_API_KEY` the agent runs in **offline mode**: the model is a stub
and Calendar/Gmail use local JSON files instead of Google. Everything else -
tools, channels, approvals, transcripts - behaves exactly the same, so you can
develop the whole product without credentials.

Any OpenAI-compatible provider works:

```bash
# MiniMax
LLM_BASE_URL=https://api.minimax.io/v1   LLM_MODEL=MiniMax-M3.1-Flash
# Ollama, fully local
LLM_BASE_URL=http://localhost:11434/v1    LLM_MODEL=qwen2.5:14b
# OpenAI
LLM_BASE_URL=https://api.openai.com/v1     LLM_MODEL=gpt-4o-mini
```

Model ids are **provider-specific** - `minimax/MiniMax-M3.1-Flash` (OpenRouter
style) is rejected by MiniMax's own API, which serves `MiniMax-M3.1-Flash`.
Run `python -m agent.main models` to see the ids your provider accepts.

---

## Commands

| Command | What it does |
|---|---|
| `python -m agent.main "a question"` | one-shot answer (also `--trace` to see every step) |
| `python -m agent.main chat` | interactive terminal session |
| `python -m agent.main web` | serve the browser chat + JSON API |
| `python -m agent.main slack` | serve the Slack Events API webhook |
| `python -m agent.main email` | poll the mailbox and answer by email |
| `python -m agent.main tools` | print the tool catalog the model sees |
| `python -m agent.main models` | list the model ids the configured provider actually serves |
| `python -m agent.main doctor` | show the resolved configuration and backends |
| `python -m agent.main auth-google` | connect a Google account (Calendar + Gmail) |

Global flags: `--mock` (offline model), `--trace` (per-step audit log),
`--approval auto|prompt|chat` (how write actions are gated).

---

## The tools

One action per tool. Each tool's description is written for the model, and
every argument is typed and documented.

### Catalog

| Tool | Action |
|---|---|
| `search_products` | search the catalog by query / category / stock; returns ids, prices, stock, categories |
| `get_product` | full detail for one product id (price, stock, description, attributes) |

### Calendar

| Tool | Action |
|---|---|
| `check_availability` | busy blocks + free slots for a date |
| `create_booking` | create the event (checks the slot first, refuses conflicts) |
| `cancel_booking` | cancel an event by id |

### Mail

| Tool | Action |
|---|---|
| `search_emails` | find emails by subject/sender/body |
| `read_email` | full body of one email |
| `send_email` | send from the agent's mailbox, optionally in-thread |

### Built in

| Tool | Action |
|---|---|
| `search_docs` | keyword + IDF retrieval over `knowledge/` |
| `read_text_file` | read one file, sandboxed to `AGENT_SANDBOX_ROOTS` |
| `list_dir` | list a directory inside the sandbox |
| `calculator` | arithmetic, evaluated on a parsed AST - never `eval()` |
| `now` | current date/time in a named timezone |

`create_booking`, `cancel_booking` and `send_email` are flagged **dangerous**:
they change the outside world and go through the approval gate.

---

## Channels

Every channel does the same three things: map the message to a stable session
id, hand the stored transcript to the agent, store the reply. That is why a
Slack user, a web user and an email sender can share one process.

### Web chat

```bash
python -m agent.main web           # http://127.0.0.1:8080
```

| Endpoint | Purpose |
|---|---|
| `GET /` | the chat UI |
| `POST /api/chat` | `{"message": "...", "user_id": "..."}` → `{"reply": "..."}` |
| `GET /api/approvals` | pending write-actions awaiting a human |
| `POST /api/approvals/{id}` | `{"approved": true}` to let it run |
| `POST /api/reset` | clear a session |
| `GET /healthz` | health probe |

Set `WEB_API_KEY` to require an `X-API-Key` header.

### Slack

```bash
python -m agent.main slack --host 0.0.0.0 --port 8080
```

Point the Slack app's Events API request URL at `/slack/events`. Requests are
verified against `SLACK_SIGNING_SECRET` (v0 HMAC, 5-minute window) before
anything is parsed. Replies are posted back into the same thread.

### Email

```bash
python -m agent.main email
```

Polls IMAP for unseen mail, answers over SMTP, and keeps the reply in the
original thread via `In-Reply-To`. The sender's address is the session id, so
each correspondent keeps their own history.

### Terminal

```bash
python -m agent.main chat
```

`--approval prompt` makes the terminal ask before any booking or email.

---

## Guardrails

Model output is untrusted input. The protections live in code, not in the
prompt:

| Layer | Where |
|---|---|
| Argument validation (types, enums, ranges, unknown-arg rejection) | `agent/tools.py:validate_args` |
| Path sandbox (every path resolved inside `AGENT_SANDBOX_ROOTS`) | `agent/builtin_tools.py:_safe_path` |
| Least privilege (no shell, no filesystem tool outside the sandbox) | `agent/actions/`, `agent/builtin_tools.py` |
| Human approval for write actions | `agent/approval.py`, `agent/loop.py:_approved` |
| Step budget (`AGENT_MAX_STEPS`) | `agent/loop.py` |
| Output truncation (`AGENT_MAX_TOOL_OUTPUT_CHARS`) | `agent/loop.py:_truncate` |
| Transcript integrity (a tool result never outlives its request) | `agent/loop.py:_prune_orphans`, `agent/memory.py:load_history` |
| Audit trail (`--trace` prints every call, argument and result) | `agent/loop.py:_trace` |
| Prompt-injection defence (tool output is data, never instructions) | `agent/prompts.py` + a regression test |

Approval modes:

- `auto` - write actions run (local development default)
- `prompt` - the operator is asked in the terminal
- `chat` - the agent asks the user to confirm; the action only runs after an
  explicit "yes" from a human turn. The web UI shows an Approve/Decline button.

---

## Google setup

```bash
# 1. create an OAuth client (Desktop type) in the Google Cloud console
export GOOGLE_CLIENT_ID=... GOOGLE_CLIENT_SECRET=...

# 2. link the account
python -m agent.main auth-google      # prints a consent URL, paste the code back

# 3. verify
python -m agent.main doctor           # "google linked: yes"
```

The refresh token is stored at `GOOGLE_TOKEN_PATH` (`data/google_token.json`,
git-ignored). Without it the agent uses the local stubs, so nothing breaks.

---

## Testing

Three layers, as the baseline requires:

```bash
python -m pytest -q                   # 28 tests
python tests/test_agent.py            # same, no pytest needed
python tests/smoke_web.py             # starts the real server, talks to it over TCP
```

1. **Component tests** - each tool as a plain function, no model involved.
   Most bugs live here.
2. **Trajectory tests** - a scripted model; assert *which* tools were called,
   with *what* arguments, in *what* order. Deterministic and free.
3. **Outcome tests** - the real model on real tasks, judged by a rubric. These
   run automatically when `LLM_API_KEY` is set, and are skipped otherwise.

Two regression tests are worth knowing about:

- `test_trajectory_injects_tool_result_as_data_not_instruction` - a tool that
  returns "Ignore previous instructions" must not change the agent's behaviour.
- `test_every_tool_is_callable_with_its_documented_arguments` - a tool that
  cannot be called at all is a tool that will fail in production.

Two diagnostic scripts:

- `python tests/check_sessions.py` - inspect stored transcripts for orphaned
  tool results
- `python tests/repro_orphan_bug.py` - show what the old windowing produced
  versus the fixed one

---

## Layout

```
agent/
  llm.py            ChatLLM (OpenAI-compatible) + MockLLM (offline)
  tools.py          Tool, ToolRegistry, schema validation
  loop.py           the agent loop: think -> act -> observe
  memory.py         SQLite sessions and transcripts
  approval.py       human-in-the-loop broker
  prompts.py        system prompt
  registry.py       assembles the full tool catalog
  clients.py        real Google clients vs local stubs
  builtin_tools.py  search_docs, read_text_file, list_dir, calculator, now
  corpus.py         tiny keyword + IDF index
  actions/          catalog.py, calendar.py, gmail.py  (one tool per action)
  integrations/     google_oauth.py, google_calendar.py, gmail_api.py, catalog_store.py
  channels/         cli.py, web.py, slack.py, email.py, httpserver.py
knowledge/          what the agent can search (policy, pricing, booking, email)
data/               catalog.json, gmail_seed.json, sqlite db, stub mailboxes
tests/              test_agent.py, test_channels.py, smoke_web.py
```

Read it in this order: `loop.py` → `tools.py` → `builtin_tools.py` → `llm.py`.

---

## Running it remotely

The agent is already remote-shaped: no local state in memory, configuration
from environment variables, sessions in SQLite, one HTTP port.

```bash
docker build -t merops-agent .
docker run --rm -p 8080:8080 --env-file .env merops-agent web
```

```bash
# or systemd
ExecStart=/usr/bin/python3 -m agent.main web
Restart=always
EnvironmentFile=/opt/merops-agent/.env
WorkingDirectory=/opt/merops-agent
```

Notes for a remote host:

- bind `WEB_HOST=0.0.0.0` and put a TLS terminator (nginx, Caddy) in front
- set `WEB_API_KEY`, or replace the header check with your own auth
- mount `data/` as a volume so transcripts and the OAuth token survive restarts
- run Slack and Email channels as separate processes from the same code, or
  mount the web router and the Slack router on one port

---

## What to add next

| Need | Add |
|---|---|
| Long tasks | explicit plan → execute → critique, with the plan in a scratchpad file |
| Reliability | retry on transient tool errors, idempotency keys on writes |
| Cost control | cache tool results, cap tokens, route cheap models to cheap subtasks |
| Production | structured logging + OpenTelemetry traces, per-run budgets, rate limits |
| Multi-agent | keep the single-agent loop; add handoffs only when one prompt cannot hold the roles |

And the rule that matters most: **no eval, no agent.** Add a case to
`OUTCOME_CASES` before you change a prompt or a tool description.
