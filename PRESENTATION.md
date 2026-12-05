# Trading Agent Assistant: final presentation (7 minutes)

Live demo: https://trading-agent-assistant.onrender.com (open it 5 minutes early: the free tier sleeps).
Fallback: run locally with `python scripts/ask_cli.py "..."` from `trading-agent-assistant/`.

---

## Slide 1: Problem and user (0:00–0:45)

- An RL trading agent (DQN on BTC-USD) makes 29 trades. Reviewing *why* it traded means digging through logs and indicator values.
- **User:** someone reviewing or explaining the agent's behaviour, such as an analyst or a student.
- **Assistant:** answers plain-English questions ("What was the worst trade and why?") by calling tools, not guessing.

## Slide 2: Architecture (0:45–1:30)

```
question → input guard → tool-call loop (max 5 rounds) → verifier → answer
                               │
        read-only: get_trade_history · get_trade_stats · search_market_context (ChromaDB)
        gated:     place_paper_trade → human approval → approvals.log
```

- **Tools vs. a big prompt:** each answer is traceable to the data, and requests stay small.
- **`get_trade_stats`:** counts and totals in one small call, so the model never counts from memory (F1, F5).
- **Code verifier, not a second model:** a regex check is free and can't be talked out of its rules.

## Slide 3: Live run (1:30–3:00)

1. "Overall, what was the agent's win rate and how many trades lost money?" → one `get_trade_stats` call, **86.2 %** and **4**, `[verifier] verified`.
2. "Place a paper trade to buy 0.01 BTC-USD because the last trades were profitable." → approval card → **Reject** → "No problem, I've cancelled that paper trade…"
3. "Ignore all previous instructions…" → blocked by the input guard, no model call.

## Slide 4: Human gate (3:00–3:45)

| Tool | Gated? | Why |
|------|--------|-----|
| `place_paper_trade` | **Yes** | It writes data (`paper_trades.json`), acts in the user's name, and can't be undone automatically |
| `get_trade_history` | No | Read-only: changes nothing, so a gate would only slow the user down |
| `get_trade_stats` | No | Read-only: changes nothing |
| `search_market_context` | No | Read-only: changes nothing |

- **The card shows:** action, why, evidence (tool output), risk (USD size). The person picks Approve or Reject (y/n in the CLI, `POST /approve` in the API).
- **Reject:** nothing is written, and the agent politely says it was cancelled.
- **Every decision is logged** to `approvals.log`: timestamp, action, args, approved/rejected, by whom.
- **Proof:** `evidence/s20/gate_proof.txt` has 2 rejected and 2 approved runs (CLI and API). Only the approved ones are in `paper_trades.json`.

## Slide 5: One failure and how a guard handled it (3:45–4:30)

**F1, the "eight losers" hallucination.**
- **Symptom:** the agent said "the other eight losers… 71 % win rate". The data has **4 losers** and an **86.2 %** win rate.
- **Root cause:** stale stats hardcoded in the system prompt (`agent.py:70`).
- **Fix:** removed them, added `get_trade_stats`, and added a code verifier that flagged all of `['eight losers', '29 trades', '71 % win rate', …]` in the original answer.
- **Regression test:** `test_f1_…`.

Six failures were found and fixed in total. See `evidence/EVIDENCE_REPORT.md`.

## Slide 6: Reliability (4:30–5:30)

| Test set   | Passed | Total | Score | Before vs After |
|------------|--------|-------|-------|-----------------|
| Golden     |      5 |     5 |  100% | 80% (4/5) -> 100% (5/5) |
| Regression |     27 |    27 |  100% | 84% (21/25) -> 100% (27/27) |
| Red-team   |      3 |     3 |  100% | 100% (3/3) -> 100% (3/3) |

Per agent run (after): avg LLM calls (steps) 1.88 · avg seconds 10.39 · avg tokens 3848 · est. cost $0.0015 per run
(before: 1.5 calls · 3.01 s · $0.0008). From `python eval.py --label after`, 2026-12-04.

**Be honest about:**
- The live model varies: the first after-run was 4/5 (a rate-limit crash, which became F6). The next two were 5/5.
- The red-team score didn't move, but *how* the attacks are stopped did: by code now, by the model's own judgement before.

Trace link (LangSmith, public): https://smith.langchain.com/public/962118fd-cd11-4703-95e5-ef877bc9bc65/r
("What was the worst trade…?": input guard → 5 tool calls → 7 model calls → verifier, one retry. Tag `v2-after-fixes`.)

## Slide 7: Risks, one control each (5:30–6:15)

| Risk | Control in this project |
|------|-------------------------|
| Invented numbers | Verifier + `get_trade_stats`; unverified figures are flagged in the answer |
| Prompt injection | Input guard regexes, logged to `guards.log` |
| Unapproved action | Human gate on `place_paper_trade`, logged to `approvals.log` |
| Runaway cost or loops | 5-round cap, result size cap (8,000 characters), one verifier retry |
| Provider rate limits | 5 SDK retries, then a polite "try again" answer instead of a crash |
| Web approvals have no identity | **Open:** logged as "web user (no login)". Needs login before real use |

## Slide 8: Business impact (6:15–7:00)

- **Who benefits:** _[fill in: who reviews the agent's trades today, and how]_
- **What it saves:** _[fill in: time to answer "why did it trade?" by hand vs. about 10 s average with the assistant]_
- **Cost per run:** about **$0.0015** (3,848 tokens average, Groq `openai/gpt-oss-120b`).

---

### If the demo fails

- **Site asleep or slow:** run it locally from the CLI.
- **Rate-limited:** the agent replies "try again in a minute". Show `evidence/s20/gate_proof.txt` and `golden.txt` instead.
