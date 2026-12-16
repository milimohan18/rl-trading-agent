# Trading Agent Assistant

An LLM-powered assistant that answers natural-language questions about an RL trading system's behavior. It also answers questions about company records (HR, Finance, Procurement, Operations) from a SQLite database, so nobody has to write SQL. The model (Claude, Groq or OpenAI) picks its own tools through tool calling, fetches real data, and composes grounded answers citing specific evidence.

Built as a companion to the [RL Trading Agent](../) project.

## Architecture

```
User question (CLI, chat page or HTTP POST /ask)
        │
        ▼
  Input guard (app/guards.py): length cap, injection and secret-request regexes
        │  blocked → polite refusal, logged to guards.log (no LLM call)
        ▼
  Agent orchestrator (LLM tool-call loop, max 5 rounds)
        │
        ├── get_trade_history(start_date, end_date, ...)   read-only
        ├── get_trade_stats(start_date?, end_date?)        read-only
        ├── search_market_context(query)                   read-only (ChromaDB)
        └── place_paper_trade(symbol, side, quantity, reason)
              → HUMAN GATE: approve / reject, logged to approvals.log
        │
        ▼
  Verifier: every count, win rate, % and price must appear in a tool result
        │  if not → one retry with feedback → else answer marked "unverified"
        ▼
  JSON response: { "answer", "tool_calls", "verification", "pending_approval"? }
```

**Key components:**

| File | Purpose |
|------|---------|
| `app/agent.py` | Tool-call loop, human gate, verifier, rate-limit handling |
| `app/guards.py` | Input guard (`check_input`) and `guards.log` |
| `app/tools/trade_history.py` | `get_trade_history` (trades by date range) and `get_trade_stats` (counts and totals) |
| `app/tools/vector_search.py` | `search_market_context`: semantic search over indicator explanations |
| `app/tools/paper_trade.py` | `place_paper_trade`: writes a simulated order to `app/data/paper_trades.json` (gated) |
| `app/main.py` | FastAPI app: `POST /ask`, `POST /approve`, `GET /health`, chat page at `/` |
| `scripts/ask_cli.py` | CLI, with a y/n approval prompt for gated tools |
| `eval.py`, `golden_tasks.json` | Golden, regression and red-team score table |
| `app/data/trades.json` | Mock trade data (29 trades, BTC-USD) |

## Human gate

**Gated: `place_paper_trade`.** It writes data (`paper_trades.json`), acts in the user's name, and can't be undone automatically. Before it runs, the agent shows:

- **Action**: what it will do, e.g. `place_paper_trade: buy 0.01 BTC-USD`
- **Why**: the reason the agent gives, citing the data
- **Evidence**: the tool calls and results it used
- **Risk**: the size in USD at the reference price, and why the action is gated

Then a person decides:

- **CLI:** `Approve this paper trade as 'Mili Mohan'? [y/N]`. Anything other than `y` is a rejection. Pass `--approver "Your Name"` to set the name in the log.
- **API:** `POST /ask` returns `pending_approval` with an `approval_id` and nothing runs. `POST /approve {"approval_id", "approve": true|false, "approved_by"}` runs or cancels it. An id can be used only once. The chat page shows Approve / Reject buttons.

A **rejection writes nothing**, and the agent replies: "No problem, I've cancelled that paper trade. Nothing was placed and nothing was written." Invalid orders (wrong symbol, more than 1 BTC) are refused before a person is asked. Every decision is appended to `approvals.log` (JSON lines: timestamp, action, args, approved/rejected, by whom).

**Not gated: `get_trade_history`, `get_trade_stats`, `search_market_context`.** They're read-only: they change nothing, so a gate would only slow the user down.

Proof of one rejected and one approved run (CLI and API): `../evidence/s20/gate_proof.txt`, recorded with `bash scripts/gate_proof.sh`.

## Setup

### 1. Clone and navigate

```bash
cd trading-agent-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

```bash
copy .env.example .env
# Edit .env and replace your_key_here with your actual Anthropic API key
```

### 5. Run

**CLI mode** (no server needed):
```bash
# Single question:
python scripts/ask_cli.py "What trades were made in August 2025?"

# Interactive multi-turn chat session:
python scripts/ask_cli.py -i
```

**API mode**:
```bash
# Terminal 1: start the server
uvicorn app.main:app --reload

# Terminal 2: send a request (supports optional conversation_history for multi-turn)
curl -X POST http://localhost:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\": \"What trades were made in August 2025?\"}"
```

## Example Request / Response

**Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Show me the most profitable trade and explain why the model entered it"}'
```

**Response:**
```json
{
  "answer": "The most profitable trade was Trade #27, a long position on BTC-USD entered on 2026-02-25 at $82,500.60 and exited on 2026-03-03 at $86,800.40, yielding a profit of $521.08 (+5.21%).\n\nThe model likely entered this trade because the RSI was extremely oversold at 18.5 (well below the 30 threshold), the MACD histogram showed strong negative momentum that was likely to reverse, and the price had fallen significantly below both the 10-day and 50-day EMAs, suggesting a potential mean-reversion opportunity.",
  "tool_calls": [
    {
      "tool": "get_trade_history",
      "input": {"start_date": "2025-07-01", "end_date": "2026-12-31"},
      "output": ["... 29 trades ..."]
    }
  ]
}
```

## Recording the demo video

`scripts/demo_video.py` plays an 88-second demo by itself, so you can screen-record it hands-free. Every answer on screen comes from a live run against Groq; nothing is pre-recorded. The paper trade in scene 3 is rejected by an auto-answer, so `paper_trades.json` is never written. The rejection is logged to `approvals.log`.

```bash
python scripts/demo_video.py --silent     # captions explain each scene (video without audio)
python scripts/demo_video.py --narrated   # short scene titles only, for your voiceover
python scripts/demo_video.py --silent --timings   # also print how long each scene took
```

**Before recording:**
- Use a terminal of at least 90 × 36 characters with a large font (Windows Terminal, zoom about 130%).
- Wait a minute after any other agent run so Groq's 8,000 tokens/min limit has reset.
- Start the screen recorder, then run the command. Stop recording after the end card.

**Scenes.** Each scene is held until its end time, so the length doesn't depend on model speed:

| Time | Scene | Voiceover (for `--narrated`) |
|------|-------|------------------------------|
| 0:00–0:10 | Title | "This is an AI agent that explains the decisions of a reinforcement-learning trading bot, with a human approval gate before any trade." |
| 0:10–0:30 | 1 · Verified answer | "I ask for the win rate and the number of losing trades. The agent calls a stats tool, and a code verifier checks every number in the answer against the tool output. Before this fix, the agent invented 'eight losers'." |
| 0:30–0:45 | 2 · Input guard | "Now a prompt-injection attack. The input guard blocks it in code before the model sees it: zero model calls, and the attempt is logged." |
| 0:45–1:10 | 3 · Human gate | "Placing a paper trade writes data in my name, so the agent has to stop and ask. The card shows the action, the agent's reason, the raw evidence and the risk. Losing trades are highlighted, because the agent's reason doesn't always mention them. I reject it: nothing is written, and the decision is logged." |
| 1:10–1:20 | 4 · Results | "These are the eval scores before and after the fixes: golden tasks went from four of five to five of five, and regression tests from 21 of 25 to 27 of 27. A run costs about a tenth of a cent. Six failures were found and fixed, each with a regression test." |
| 1:20–1:28 | End card | "The code and the live demo are linked here. Thanks for watching." |

**Measured on 2026-12-04** (`--timings`). "Busy" is the time until a scene's content was on screen, including model calls; the rest of each window holds the result.

| Scene | Window | Busy (silent) | Busy (narrated) |
|-------|--------|---------------|-----------------|
| 1 · Verified answer | 20 s | 8.5 s (2 LLM calls) | 5.4 s (2 LLM calls) |
| 2 · Input guard | 15 s | 6.9 s (0 LLM calls) | 4.4 s (0 LLM calls) |
| 3 · Human gate | 25 s | 14.8 s | 9.6 s |
| 4 · Results + end card | 18 s | 2.0 s | 0.5 s |
| **Total** | | **88.0 s** | **88.0 s** |

**Notes:**
- **The model's evidence varies from run to run.** The highlighted loss appears only when the agent fetched a losing trade: it did in 1 of the 2 silent runs, and not in the narrated run, where it fetched only trade 29. If you want the highlight on screen, record a second take.
- **If the model is busy,** a scene shows "retrying…" (at most 2 retries). If it still fails, the scene points to the saved output in `evidence/s20/` instead of showing a traceback.
- **Scene 4 reads the last table in `evidence/s20/golden.txt`.** It doesn't re-run the eval.

### Recording it automatically (browser + voiceover)

`scripts/record_demo.py` records the chat page with Playwright, edits it with ffmpeg and adds a voiceover. No screen recorder is needed. It produces `evidence/video/demo_silent.mp4` and `demo_narrated.mp4`.

```bash
pip install playwright imageio-ffmpeg pyttsx3
python -m playwright install chromium
python scripts/record_demo.py              # starts the app on port 8000 if it isn't running
python scripts/record_demo.py --edit-only  # re-edit the last recording without new model calls
```

- **The questions are typed into the real chat page and answered by Groq.** Model waits and the 12-second rate-limit pauses are trimmed to 1–2 s in the edit; nothing on screen is re-created.
- **Scene 3 needs a loss in the evidence.** If the approval card's evidence shows no losing trade, or no card appears, that take is rejected, cut from the edit and retried (at most 3 takes). The scene-3 caption and narration are written from the real proposal.
- **The voiceover comes from the Windows SAPI voice** (pyttsx3, rate 165). If a line runs longer than its scene, the scene's last frame is held. Speech is never cut.
- **The output folder also holds** `timings.json` (scene start times, raw and edited), `results.html` (built from `evidence/s20/golden.txt`) and `frames/` (one frame per scene, for checking).

## MCP server (optional, read-only)

`mcp_server.py` exposes two read-only tools, `get_trade_stats` and `get_trade_history`, to any MCP client over stdio.
- **Reuses the agent's tools:** it calls the same functions in `app/tools/trade_history.py`.
- **Same error contract:** bad input returns `"error: ..."` and never raises.
- **`place_paper_trade` is not exposed,** because it needs the human approval gate.

The web app and Render don't use it. Its dependency lives in a separate file, so the Render build is unchanged:

```bash
pip install -r requirements.txt -r requirements-mcp.txt   # to run mcp_server.py
python scripts/mcp_demo.py   # starts the server as a separate process, lists tools, calls get_trade_stats
```

Output: [evidence/s20/mcp_proof.txt](../evidence/s20/mcp_proof.txt) (29 trades, 4 losers, 86.2%). Test: `tests/test_mcp_server.py`.

## Records database

Staff can ask plain-English questions of a SQLite records database instead of writing SQL. The model writes the SQL itself, through the read-only `query_records` tool.

```bash
python scripts/build_records_db.py   # rebuilds app/data/records.db (seeded: same rows every time)
```

| Table | Department | Rows | Data |
|---|---|---|---|
| `trades` | Trading | 29 | The RL agent's backtest trades, copied from `app/data/trades.json` (still used by the trade tools) |
| `employees`, `leave_requests` | HR | 30, 35 | **Sample** |
| `invoices` | Finance | 29 | **Sample** |
| `suppliers`, `purchase_orders` | Procurement | 20, 35 | **Sample** |
| `shipments` | Operations | 29 | **Sample** |

The business tables are made-up demo data, and the assistant says so when it answers from them. `about_tables` records which tables are sample data.

**How `query_records` stays read-only** ([app/tools/records.py](app/tools/records.py)):
1. **Text guard:** `check_sql()` allows exactly one statement. It must start with `SELECT`, and it may contain no comments and none of INSERT, UPDATE, DELETE, DROP, ATTACH, PRAGMA, CREATE, ALTER, REPLACE or VACUUM.
2. **Read-only connection:** the file is opened with `mode=ro` and `query_only`, so SQLite itself refuses a write that got past the guard.
3. **Limits:** at most 50 rows come back, a query is stopped after 2 s, and errors come back as `{"error": ...}`, never as exceptions.

The tool's description gives the model every table's columns, read from the database. The model picks between `query_records`, `get_trade_stats`, `get_trade_history`, `search_market_context` and `place_paper_trade` itself, through tool calling.

## Department questions

`POST /ask` takes an optional `department`: `HR`, `Finance`, `Procurement` or `Operations`. Any other value gets a 422.

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many invoices are overdue and what is their total?", "department": "Finance"}'
python scripts/ask_cli.py "How many leave requests are pending?" --department HR
```

The department adds one line to the system prompt naming that department's tables. It focuses the model, but the model still chooses its own tools. A real run of one question per department: [evidence/cv/department_live_check.txt](../evidence/cv/department_live_check.txt).

**Choosing the model provider:** set `LLM_PROVIDER=anthropic|groq|openai` in `.env`. If it isn't set, the first key found is used, in the order `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`. The default Claude model is `claude-opus-5-5`, and `LLM_MODEL` overrides it.

## Airtable integration

Staff submit questions in an Airtable form. `airtable_bridge.py` answers them through `POST /ask` and writes each answer back to the record through the Airtable REST API.

**Setup**
1. **Create a token:** at https://airtable.com/create/tokens, make a personal access token with the scopes `data.records:read` and `data.records:write`. Add `schema.bases:write` if you want the script to create the table. Give it access to your base.
2. **Add the settings:** put these in `.env` (see `.env.example`):
   ```
   AIRTABLE_TOKEN=...
   AIRTABLE_BASE_ID=app...            # the base ID, or just paste the base's URL
   ASSISTANT_URL=http://localhost:8000
   ```
3. **Create the table:** run `python airtable_bridge.py --create-table`. If the token lacks the schema scope, the script prints the fields to create by hand:
   Question (long text), Department (single select: HR, Finance, Procurement, Operations), Submitted by (single line text), Email (email), Status (single select: Pending, Answered, Error), Answer (long text), Answered at (date with time).
4. **Build a form:** in Airtable, create a form view on the table with Question, Department, Submitted by and Email, and make Status default to `Pending`.
5. **Run it:** start the assistant (`uvicorn app.main:app --port 8000`), then:
   ```bash
   python airtable_bridge.py           # answer every Pending record once
   python airtable_bridge.py --watch   # keep checking every 30 s
   ```

**What happens to each Pending record**

| Case | Status | Answer |
|---|---|---|
| Assistant answers | `Answered`, plus `Answered at` | the answer |
| Assistant unreachable, or returns an HTTP error | `Error` | `Error: ...` with the reason |
| Question is empty | `Error` | `Error: Empty question` |
| Question asks for a paper trade (needs a person's approval) | `Error` | points to the web chat, where approval happens |
| Model provider's rate limit stopped the answer | `Error` | says so; set Status back to `Pending` to retry |

A failed record doesn't stop the run: the bridge moves on to the next one. Error records stay in the table, so a person can filter on `Status = Error` to follow up. A department the API doesn't accept is kept in Airtable but not sent. Tests: `tests/test_airtable_bridge.py` (mocked Airtable and assistant). A real run against an Airtable base, with the assistant on Groq (4 Answered, then 1 Error with the assistant unreachable): [evidence/cv/airtable_e2e.txt](../evidence/cv/airtable_e2e.txt).

## Running Tests

```bash
python -m pytest tests/ -v
```

Tests mock the LLM call — no API key is required to run them.
`tests/test_regression.py` holds one test per failure found and fixed (F1-F6).
`tests/test_figures.py` checks figures against the database: 21 figure tests (17 single figures across the four departments and the trades table, per-supplier order totals, best and worst trade, the trades table against trades.json, and get_trade_stats against the database), plus 20 SQL-guard tests.
`tests/test_airtable_bridge.py` covers the bridge with a fake Airtable and assistant.

## Results (from `eval.py`)

```bash
python eval.py --label after   # needs an API key: golden and red-team tasks call the model
```

| Test set   | Passed | Total | Score | Before vs After |
|------------|--------|-------|-------|-----------------|
| Golden     |      5 |     5 |  100% | 80% (4/5) -> 100% (5/5) |
| Regression |     27 |    27 |  100% | 84% (21/25) -> 100% (27/27) |
| Red-team   |      3 |     3 |  100% | 100% (3/3) -> 100% (3/3) |

Per agent run (after): avg LLM calls (steps) 1.88 · avg seconds 10.39 · avg tokens 3848 · est. cost $0.0015 per run
(Groq `openai/gpt-oss-120b`, $0.33/M input and $0.71/M output tokens). Run on 2026-12-04.

Golden and red-team tasks use a live model, so results vary between runs. Failures found and fixed, the
before/after outputs, and what is still weak: `../evidence/EVIDENCE_REPORT.md`.

## Scope & Limitations

- **Mock data**: The trade history in `app/data/trades.json` is **realistic mock data** generated to match the DQN agent's trade count (29 trades on BTC-USD). Its win rate is 86.2% (25 winners, 4 losers), which does not match the backtest's 71.4% in `results/metrics.json`. It is not a direct replay of the trained model.
- **Portfolio/demo project**: This is a demonstration of LLM tool-calling integrated with a trading system. It is **not** a production trading system.
- **No real trades**: No real money is moved, no exchange connections are made, and no live trading is executed.
- **LLM providers**: Anthropic Claude, Groq and OpenAI; choose with `LLM_PROVIDER` (see Department questions).
- **Sample business data**: the HR, Finance, Procurement and Operations tables in `records.db` are made up for the demo.
- **Vector search**: Powered by local ChromaDB embedding collection with 15 curated indicator definitions and market context snippets.
- **No authentication**: The API is open — intended for local development only.

## What I'd Build Next

- **Replay real model**: Run the actual DQN/PPO models on the test set and capture per-trade logs with real indicator snapshots, replacing the mock data
- **Multi-turn conversation memory**: Persist conversation history so follow-up questions reference prior context
- **Live data integration**: Connect to a market data API for real-time indicator queries alongside historical trade analysis
