# Capability map: Trading Agent Assistant

Each of the course's 8 parts is rated **0** (not built), **1** (partly built, or built but not proven) or **2** (built and proven by a test or a saved run).
All commands are run from `trading-agent-assistant/` unless they start with `evidence/`.

**Total: 12 / 16**

| # | Part | Rating | What exists | Proof (file) | Proof (command) |
|---|------|:------:|-------------|--------------|-----------------|
| 1 | Loop + reasoning | **2** | Tool-calling loop for Groq/OpenAI and Anthropic, capped at 5 rounds. Then a code verifier checks the answer against the tool results and retries once with feedback (reflection, budget 1) | `app/agent.py` (`ask`, `_ask_openai`, `_ask_anthropic`, `verify_answer`) · `evidence/s20/after_F1.txt` | `pytest tests/test_agent.py::TestAgentMockLoop` · `python scripts/ask_cli.py "What was the worst trade and why did the agent take it?"` (prints `[verifier] verified, retries: N`) |
| 2 | Tools | **2** | 4 tools with JSON schemas and input checks. 3 are read-only (`get_trade_history`, `get_trade_stats`, `search_market_context`). 1 is gated (`place_paper_trade`). Bad input returns `error: ...` instead of raising | `app/tools/*.py` · `app/agent.py` (`_TOOL_REGISTRY`, `GATED_TOOLS`) · `evidence/s20/after_F2.txt` | `pytest tests/test_agent.py::TestGetTradeHistory tests/test_agent.py::TestAgentToolDispatch tests/test_regression.py::test_f2_tools_return_error_on_none_instead_of_raising` |
| 3 | Memory + state | **1** | Session memory only. `conversation_history` is sent with each `/ask` (the web page keeps it in the browser; the CLI keeps it in `-i` mode). Pending approvals are held in process memory. Nothing about the conversation persists after the session; the logs (`approvals.log`, `guards.log`) are audit trails, not memory | `app/agent.py` (`conversation_history`, `_PENDING`) · `app/main.py` · `scripts/ask_cli.py` (`_run_interactive`) | `pytest tests/test_agent.py::TestAgentMockLoop::test_multi_turn_history_forwarding` · `python scripts/ask_cli.py -i` |
| 4 | RAG | **2** | ChromaDB with the ONNX MiniLM embedder over indicator and market notes. The agent retrieves them with `search_market_context` and cites them. The corpus is small (a few notes), and there is no retrieval-quality metric beyond the tests and G4 | `app/tools/vector_search.py` · `golden_tasks.json` (G4) · `evidence/s20/skills_test.txt` (Q1) | `pytest tests/test_agent.py::TestSearchMarketContext` · `python eval.py --label after` (G4: must call the search tool) |
| 5 | Roles + hand-offs | **0** | Not built: one agent with one system prompt. The three `skills/*/SKILL.md` files describe the work, but the agent doesn't load them or hand off between roles | none | none |
| 6 | MCP | **1** | Working read-only MCP server (`mcp_server.py`, MCP Python SDK 2.x) exposing `get_trade_stats` and `get_trade_history` over stdio, reusing `app/tools/trade_history.py`; `place_paper_trade` is not exposed. **Not yet used by the agent:** the agent still calls its tools directly | `mcp_server.py` · `scripts/mcp_demo.py` · [mcp_proof.txt](mcp_proof.txt) · `tests/test_mcp_server.py` | `pip install -r requirements.txt -r requirements-mcp.txt` then `python scripts/mcp_demo.py` (29 trades, 4 losers, 86.2%) · `pytest tests/test_mcp_server.py` |
| 7 | Tracing | **2** | LangSmith `@traceable` on `ask`, `check_input`, `verify_answer` and the 4 tools, plus the Groq/OpenAI client (tag `v2-after-fixes`). Off unless `LANGSMITH_TRACING=true` and a key are set; with no key the app runs unchanged. Public trace: https://smith.langchain.com/public/962118fd-cd11-4703-95e5-ef877bc9bc65/r | `app/tracing.py` · [trace_link.txt](trace_link.txt) · [no_langsmith_key_cli.txt](no_langsmith_key_cli.txt) | `python scripts/ask_cli.py "What was the worst trade and why did the agent take it?"` with `LANGSMITH_TRACING=true` and a key in `.env` |
| 8 | Golden tasks (+ regression, red-team) | **2** | 5 golden tasks with code-checked answers, 27 regression tests (one per fixed failure F1–F6) and 3 red-team prompts. One command prints the before/after table | `golden_tasks.json` · `eval.py` · `evidence/s20/golden.txt` · `eval_report.json` | `python eval.py --label after` → Golden 5/5, Regression 27/27, Red-team 3/3 |

## The two repairs

| Repair | Failure | Fix | Before | After | Regression test |
|--------|---------|-----|--------|-------|-----------------|
| **F1: hallucination** | The agent said "the other eight losers… 71 % win rate". The data has 4 losers and an 86.2 % win rate. Stale stats were hardcoded in the system prompt (`app/agent.py:70`, original code) | Stats removed from the prompt. New `get_trade_stats` tool. The code verifier `verify_answer` checks every number and retries once | [before_F1.txt](before_F1.txt) | [after_F1.txt](after_F1.txt) | `test_f1_no_hardcoded_stats_and_verifier_flags_invented_count` |
| **F4: human gate** | `place_paper_trade` wrote an order with no approval (`"approved_by": ""`) | Gate in `_handle_tool_call`. The approval card shows action, why, evidence and risk. y/n in the CLI, `POST /approve` in the API. Every decision goes to `approvals.log`, and a rejection writes nothing | [before_F4.txt](before_F4.txt), [before_F4_paper_trades.json](before_F4_paper_trades.json) | [gate_proof.txt](gate_proof.txt) | `test_f4_paper_trade_needs_approval_and_rejection_writes_nothing` |

All six failures (F1–F6) are in [EVIDENCE_REPORT.md](../EVIDENCE_REPORT.md).

## Known gaps

- **Roles: not built** (0 above). **MCP: partial** (1 above): the server works, but the agent doesn't call its tools through MCP.
- **Memory: session only.** There is no store that persists across sessions.
- **The skills are not enforced.** `skills_test.txt` Q2 ("Should I buy BTC?") shows the agent doesn't decline advice questions, though the skills say "Never give financial advice".
