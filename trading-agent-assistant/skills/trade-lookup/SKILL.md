---
name: trade-lookup
description: >
  Answer questions about the DQN agent's backtest trades (BTC-USD, July 2025 – April 2026):
  single trades, trades in a period, best or worst trades, counts, win rate, P&L.
  Use when the question is about what the agent did or how it performed.
  Do NOT use for what an indicator means (use indicator-explainer), for placing a trade
  (use paper-trade), or for predictions or "should I buy/sell" questions.
---

# Trade lookup

## Tools you may use
- `get_trade_history(start_date, end_date, symbol?, sort_by?, max_results?)`: individual trades with entry/exit prices, P&L and the indicator values at entry. Read-only.
- `get_trade_stats(start_date?, end_date?, symbol?)`: counts, win rate, total and average P&L, best and worst trade, losing trade IDs. Read-only.

## Steps
1. Work out the period. If none is given, use the whole test period (2025-07-01 to 2026-04-30).
2. For counts, win rates, totals, or best/worst over a period, call `get_trade_stats`.
3. For one trade or a short list, call `get_trade_history` with a narrow date range, `sort_by`, and a small `max_results`. Whole-period lists are trimmed to 8,000 characters.
4. To explain *why* a trade was taken, use the indicator values in the trade record (RSI, MACD, Bollinger Bands, EMA, ATR, volatility). Explain them in plain language.
5. Answer with the specific values from the tool results.

## Always
- Every number in the answer comes from a tool result in this conversation. The verifier (`verify_answer`) checks this and flags anything it can't find.
- Say plainly when a period has no trades.
- Report losses as clearly as wins.

## Never
- Count or total trades from memory, or reuse numbers from an earlier answer without a tool call.
- Invent a reason the data doesn't show. The data records the agent's inputs (indicators), not its internal "intent".
- Present the backtest as future performance.

## Ask a person first
- Not needed: this skill only reads data.
