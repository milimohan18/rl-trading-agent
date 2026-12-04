# Trading Agent Assistant

An LLM-powered assistant that answers natural-language questions about an RL trading system's behavior. It uses Anthropic Claude with native tool calling to fetch real trade data and indicator values, then composes grounded answers citing specific evidence.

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

## Running Tests

```bash
python -m pytest tests/ -v
```

Tests mock the LLM call — no API key is required to run them.
`tests/test_regression.py` holds one test per failure found and fixed (F1-F6).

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
- **LLM providers**: Supports Anthropic Claude (via `ANTHROPIC_API_KEY`) and OpenAI (via `OPENAI_API_KEY`).
- **Vector search**: Powered by local ChromaDB embedding collection with 15 curated indicator definitions and market context snippets.
- **No authentication**: The API is open — intended for local development only.

## What I'd Build Next

- **Replay real model**: Run the actual DQN/PPO models on the test set and capture per-trade logs with real indicator snapshots, replacing the mock data
- **Multi-turn conversation memory**: Persist conversation history so follow-up questions reference prior context
- **Live data integration**: Connect to a market data API for real-time indicator queries alongside historical trade analysis
