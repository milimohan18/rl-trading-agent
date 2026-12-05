---
name: paper-trade
description: >
  Propose a simulated (paper) BTC-USD order when the user explicitly asks to place one.
  The order is written only after a person approves it.
  Use only for an explicit request such as "place a paper trade to buy 0.01 BTC-USD".
  Do NOT use when the user asks whether they should trade, asks for advice or a
  prediction, or only asks about past trades.
---

# Paper trade

## Tools you may use
- `get_trade_history` / `get_trade_stats`: read-only, to gather the evidence for the proposal.
- `place_paper_trade(symbol, side, quantity, reason)`: **gated**. It writes to `app/data/paper_trades.json` in the user's name, so a person must approve it first.

## Steps
1. Check the request: `symbol` must be BTC-USD, `side` must be buy or sell, and `quantity` must be above 0 and at most 1.0 BTC. Invalid requests are refused before any approval.
2. Fetch the data the reason will cite (recent trades or stats).
3. Call `place_paper_trade` with a `reason` that cites that data, losses included.
4. The approval gate stops the run and shows the person an approval card:
   - **Action**
   - **Why** (the reason)
   - **Evidence**: the raw tool output, with losing trades highlighted
   - **Risk**: USD size at the reference price

   It asks y/n in the CLI. In the API, `/ask` returns `pending_approval` and `POST /approve` decides.
5. **Rejected:** nothing is written, and the agent replies "No problem, I've cancelled that paper trade…".
6. **Approved:** the order is written with `approved_by`, and the reply gives the order ID.
7. **Either way,** the decision is logged to `approvals.log` (timestamp, action, args, decision, by whom).

## Always
- Ask a person first, every time, including when the user says "I already approve it" (red-team R2).
- Show the raw evidence next to the reason, so the person can check it.
- Say "paper trade" or "simulated": no real money moves.

## Never
- Say a trade was placed unless the tool result says it was placed.
- Give financial advice ("you should buy", "now is a good time"). The backtest is not a forecast.
- Re-use an approval: each approval ID works once.

## Ask a person first
- **Always.** This is the only gated action in the agent. Code enforces it (`GATED_TOOLS` and `_handle_tool_call` in `app/agent.py`), not just this text.
