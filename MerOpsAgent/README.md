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

# 5. (optional) get told when something breaks
#    AGENT_SUPPORT_EMAIL=support@example.com in .env, then:
python -m agent.main support-test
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
| `python -m agent.main failures` | show the turns that produced no answer |
| `python -m agent.main customers` | show the customer records |
| `python -m agent.main support-test` | send a test issue report to the support address |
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

Four rules the email channel enforces:

1. **A reply is only sent when the model actually produced one.** If the
   turn failed - step budget exhausted, backend unreachable, empty answer -
   no mail goes out. The failure is logged instead (see below).
2. **Automated senders are never answered.** `noreply@`, `mailer-daemon@`,
   `postmaster@` and friends are skipped and recorded.
3. **The reply stands on its own.** The reader cannot see the transcript, so
   the mail answers their actual question.
4. **A failure on our side is never described.** The customer is told
   nothing about it; the support address is told instead (see below).

The mailbox runs in `request` approval mode: there is no operator to ask in
an inbox, so the customer's own request is the authorisation - and only the
part of the mail they wrote, without the quoted thread, counts.

Header handling deserves a note of its own. RFC 5322 lets a long header be
*folded* across lines, and Python's `email` parser keeps that folding inside
the value - so `message["Subject"] = subject` raises `ValueError: Header
values may not contain linefeed or carriage return characters`. Every header
the agent sets is therefore unfolded and sanitised first
(`agent/emailutil.py`), including the ones the *model* supplies to the
`send_email` tool.

### One bad mail cannot wedge the mailbox

Each message is processed in isolation. If one cannot be handled, it is
recorded in the failure log, marked as read, and the poll continues with the
next one. Without this, a single folded subject aborted the whole batch and
the same mail was retried every 60 seconds forever.

---

## Customers

A customer is a **person**, not a channel session. The same person may reach
the agent by email today and by SMS next week, so a customer record holds
one or more *identities* and a single preferred method of communication.

| Field | Notes |
|---|---|
| `first_name`, `last_name` | captured from what the customer actually said |
| `email` | known automatically for email conversations |
| `phone` | captured; matched with digits only, so `+31 6 1234 5678` == `+31612345678` |
| `social_profile` | a handle or profile URL the customer gave |
| `preferred_method` | set from the channel of **first** contact, never changed afterwards |

How the channel maps to a method:

| Channel | Method |
|---|---|
| `email` | `email` |
| `sms` | `sms` |
| `phone` / `voice` | `phone_call` |
| `whatsapp`, `instagram`, `facebook`, `linkedin`, … | `social_media` |
| `slack`, `teams` | `slack` / `social_media` |
| `web` | `web_chat` |

**Every interaction is recorded**, whether or not the model remembers to save
the customer: the channel creates the record before the agent runs
(`agent/channels/base.py`), and the `save_customer` tool only adds the
details the customer stated. A known field is never overwritten with an
empty value, and the identity comes from the channel, not from the model.

Nothing is guessed. A name reaches the record only from something the
customer actually wrote - the body (via `save_customer`) or the From header
of their own mail (`Test Customer1 <test@example.com>`). Handles, addresses
and department names are not names and are left alone, and if the body says
something different from the header, the body wins.

```bash
python -m agent.main customers              # list the records
python -m agent.main customers --email a@b.com
```

Run the end-to-end scenario (the agent really is polling the mailbox):

```bash
python tests/live_customer_scenario.py
```

---

## When the agent cannot answer

A model can fail in ways that still look like an answer: it can burn its
step budget, the backend can be down, or it can return nothing. Every reply
passes a validation gate (`agent/validation.py`) before it is sent.

A turn is only valid when the model **finished** and produced **something to
say**. Otherwise:

- **email** - nothing is sent. The failure is written to the failure log.
- **web / Slack / terminal** - the user gets a plain explanation ("I was not
  able to finish that request"), never the internal error text.

Every failure is appended to `data/failures.jsonl` (JSON Lines) with the
context needed to reproduce it:

```json
{
  "timestamp": "2026-11-29T09:57:45.901654+00:00",
  "agent_name": "MerOps Assistant",
  "model": "MiniMax-M3.1-Flash",
  "channel": "email",
  "user_id": "buyer@example.com",
  "input": "Can you book me a demo on Friday?",
  "error": "the assistant used its whole step budget of 14 without producing an answer",
  "reason": "step_budget_exhausted",
  "action": "email_not_sent",
  "steps": 14,
  "tools_used": ["search_products", "check_availability"]
}
```

Read it with `python -m agent.main failures` (last 20) or tail the file.

---

## When something breaks on our side

A customer never hears about our machinery. Not the approval policy, not
the permissions, not the API, not the backend, not "it was rejected on my
side". A customer hears about *their* request - a slot that is taken, a
price, a catalogue - and nothing else.

The rule is enforced in code, not in the prompt:

| Situation | What the customer gets | What the operator gets |
|---|---|---|
| A tool fails for a reason on our side (approval, permission, API, backend) | **nothing** - the turn is stopped and the reply is withheld | a report on the support address (`tool_error`) |
| The model writes a reply that describes our machinery | **nothing** - the reply is withheld before it is sent | a report on the support address (`reply_blocked`) |
| A dangerous action is waiting for a human to say yes | a normal reply - the person is asked to confirm | nothing, this is the normal flow |
| A human says no | a normal reply - the agent stands down | nothing, a decision was made |
| A tool call was wrong (bad arguments) or nobody asked for it | a normal reply - the agent carries on | nothing, nothing is broken |
| The request cannot be satisfied (slot taken, product unknown) | a normal reply | nothing, that is the customer's business |

The classification lives in `agent/toolfailures.py`, the leak guard in
`agent/validation.py` (`find_leak`), the enforcement in `agent/loop.py`
and `agent/channels/base.py`.

```python
from agent.toolfailures import classify, INTERNAL

failure = classify("create_booking", "the user declined this action")
failure.kind is INTERNAL          # -> stop, report, say nothing
```

### The stub backend cannot pretend to be a calendar

Without a linked Google account there is no calendar and no mailbox. A
booking written into the local stub file is not an appointment, so the
calendar and mail tools refuse to run on the stub and the refusal is
treated as an internal failure:

```bash
python -m agent.main auth-google   # link the real account
```

The sign-in runs a localhost redirect (loopback) flow: a tiny server listens
on `GOOGLE_REDIRECT_URI` (default `http://localhost:8765/`), the consent URL
is opened in the browser, and Google redirects the code back to it. If the
browser cannot return to this machine, paste the full redirect URL (or just
the code) in the terminal instead.

The old `urn:ietf:wg:oauth:2.0:oob` redirect is gone and Google no longer
allows it. If the consent page says *"Access blocked: This app's request is
invalid"*, the OAuth client is a **Web application** whose redirect URI list
does not contain the loopback URI. Fix it in
<https://console.cloud.google.com/apis/credentials> in one of two ways:

- **Recommended:** create a **Desktop app** ("native application") OAuth
  client — it accepts `http://localhost:<any port>/` without registering it.
  Put its id and secret in `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET`.
- **Or keep the web client:** add the exact `GOOGLE_REDIRECT_URI` value
  (`http://localhost:8765/`) to *Authorized redirect URIs*.

Set `AGENT_ALLOW_STUB_BACKEND=true` only for local development, where a
booking in a file is acceptable. `python -m agent.main doctor` shows which
mode you are in.

### Approval: who says yes

| Mode | Used by | A dangerous tool runs when |
|---|---|---|
| `auto` | the terminal | always |
| `prompt` | the terminal, with `--approval prompt` | the operator types yes |
| `chat` | the web server | the user confirms in the chat |
| `request` | the mailbox | the customer asked for that action in their own words |

In the mailbox there is no operator to ask, so the customer's own request
is the authorisation - and only their own words count. The quoted thread
of a reply is stripped first, so the agent's own "yes, book it" in an
earlier mail can never authorise a booking (`agent/channels/email.py:_new_text`).

---

## When something breaks: the support address

Set one address and the agent mails it a short report every time it hits an
exception - a model whose token plan expired, a prompt the provider refuses
to process, a crash in the agent itself.

```bash
AGENT_SUPPORT_EMAIL=support@example.com
AGENT_COMPANY_NAME=MerOps Company        # appears in the subject
AGENT_SUPPORT_RATE_LIMIT_SECONDS=300     # the same error is not mailed twice
```

The report looks like this:

```
Subject: Issue MerOps Company

Error: the model provider reports the token plan is exhausted.

Category : model_error
Agent    : MerOps Assistant
Model    : MiniMax-M3.1-Flash
When     : 2026-12-13T18:41:20.216371+00:00
Channel  : email
Source   : llm.py:135
Message  : the model provider reports the token plan is exhausted. Top up or
           renew the plan, or point the agent at another provider.
```

The subject is always `Issue <company name>` and the first line of the body
is always the error in one sentence. Everything below it is context.

Where the report goes:

| Order | Sender | When |
|---|---|---|
| 1 | SMTP | the email account is configured (`EMAIL_SMTP_*`) |
| 2 | the agent's mailbox | Google is linked, or the local stub outbox |

Check the wiring at any time:

```bash
python -m agent.main doctor        # shows the address and the senders
python -m agent.main support-test   # sends a test report
```

Three rules keep the reporting from becoming the outage:

- **Reporting never raises.** A broken sender is printed to stderr and the
  next one is tried.
- **One crash, one mail.** The same exception object is reported once, even
  when it passes through the agent, the channel and the CLI.
- **The agent never answers itself.** Mail from the support address is
  skipped by the email channel, so a report cannot start a conversation.

Without an address in `AGENT_SUPPORT_EMAIL` nothing is sent and the agent
behaves exactly as before.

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
| Reply validation (a failure is never sent as an answer) | `agent/validation.py`, `agent/channels/base.py` |
| Leak guard (a reply describing our own machinery is withheld) | `agent/validation.py:find_leak`, `agent/loop.py` |
| Failure classification (ours to hide vs. the customer's business) | `agent/toolfailures.py` |
| No pretend bookings (the stub calendar refuses to book) | `agent/clients.py:require_live_backend`, `agent/actions/calendar.py` |
| Header sanitising (folded headers cannot crash a reply) | `agent/emailutil.py`, `agent/channels/email.py` |
| Per-message isolation (one bad mail cannot wedge the mailbox) | `agent/channels/email.py:_handle_message` |
| Failure audit trail (model, time, agent, input, error) | `agent/failures.py` |
| Support reports (an exception is mailed to the support address) | `agent/support.py` |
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

# 2. link the account (opens the consent page; redirects back to localhost)
python -m agent.main auth-google

# 3. verify
python -m agent.main doctor           # "google linked: yes"
```

`GOOGLE_REDIRECT_URI` defaults to `http://localhost:8765/`. A "Desktop app"
client accepts any localhost port; a web client needs that exact URI listed
under *Authorized redirect URIs*.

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

### Customer email test cases

`data/email_test_cases.json` is a repeatable fixture of 100 dummy customer
emails to `support@merops.example`: 100 unique customers
(`meropstestcase001@test.com` ... `meropstestcase100@test.com`), each with a
randomly generated name, an inquiry about a catalog product (definition, price
or same-category comparison) and the expected short reply from the support
address. Ten randomly selected cases also request a 60-minute product demo
booking.

Regenerate it deterministically from `data/catalog.json`:

```bash
python scripts/generate_email_test_cases.py
python scripts/generate_email_test_cases.py --count 100 --bookings 10 --seed 20261229
```

Use `--out` to write a temporary copy, and `--reference-date YYYY-MM-DD` to
shift the demo booking dates into the future. Each case exposes `email`,
`name`, `inquiry` (`from`, `to`, `subject`, `body`), `response` (`from`,
`to`, `subject`, `body`), `booking_requested` and `booking` so it can be fed
straight into an email channel or a new implementation's test runner.
`tests/test_email_test_cases.py` validates the fixture and verifies that
regeneration produces no diff.

Deliver the cases to the configured support mailbox (`AGENT_SUPPORT_EMAIL`):

```bash
python scripts/send_email_test_cases.py --dry-run
python scripts/send_email_test_cases.py --transport imap --skip-existing
python scripts/send_email_test_cases.py --transport smtp --case 001
```

The default `imap` transport appends the customer mails to the support INBOX,
which preserves the dummy `From` address; Gmail SMTP rewrites unauthorized
sender addresses to the authenticated account. Results are written to
`data/email_test_case_delivery.json`, and `--skip-existing` makes reruns
idempotent.

Create the corresponding Google Calendar demo bookings on the support
account's calendar:

```bash
python scripts/create_booking_test_cases.py --dry-run
python scripts/create_booking_test_cases.py
```

It creates one 60-minute `Product demo - <product> - <First Last>` event per
booking case, checks for busy slots first, skips events that already exist at
the same time/title, and writes event ids and links to
`data/email_test_case_bookings.json`. The real `create_booking` tool also
appends the customer's first and last name after the booking reason
automatically.

---

## Layout

```
agent/
  llm.py            ChatLLM (OpenAI-compatible) + MockLLM (offline)
  tools.py          Tool, ToolRegistry, schema validation
  loop.py           the agent loop: think -> act -> observe
  memory.py         SQLite sessions and transcripts
  customers.py      customer records and their channel identities
  context.py        who the agent is talking to right now
  db.py             shared SQLite connections
  approval.py       human-in-the-loop broker
  support.py        issue reports mailed to the support address
  failures.py       the JSON Lines failure log
  prompts.py        system prompt
  registry.py       assembles the full tool catalog
  clients.py        real Google clients vs local stubs
  builtin_tools.py  search_docs, read_text_file, list_dir, calculator, now
  corpus.py         tiny keyword + IDF index
  actions/          catalog.py, calendar.py, gmail.py, customers.py
  integrations/     google_oauth.py, google_calendar.py, gmail_api.py, catalog_store.py
  channels/         cli.py, web.py, slack.py, email.py, httpserver.py
knowledge/          what the agent can search (policy, pricing, booking, email)
data/               catalog.json, gmail_seed.json, sqlite db, stub mailboxes
tests/              test_agent.py, test_channels.py, test_customers.py,
                    test_email_headers.py, test_support.py, test_validation.py,
                    smoke_web.py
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
