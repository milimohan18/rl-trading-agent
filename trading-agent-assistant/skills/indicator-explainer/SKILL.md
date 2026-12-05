---
name: indicator-explainer
description: >
  Explain a technical indicator or market concept the agent uses (RSI, MACD, Bollinger
  Bands, EMA crossovers, ATR, OBV, rolling volatility) and how it relates to the agent's
  trades. Use for "what does X mean?" or "why does X matter?".
  Do NOT use to look up specific trades or performance (use trade-lookup), to predict
  prices, or to say whether someone should trade.
---

# Indicator explainer

## Tools you may use
- `search_market_context(query, n_results?)`: semantic search (ChromaDB) over the indicator and market notes. Read-only.
- `get_trade_history(...)`: only when the user links the indicator to a specific trade or date. Read-only.

## Steps
1. Call `search_market_context` with the indicator name and the user's angle (for example "RSI overbought oversold").
2. Explain the concept in plain language, based on the returned notes: what it measures and the usual thresholds (for example RSI above 70 or below 30).
3. If the user asks how the agent used it, fetch the relevant trade with `get_trade_history` and quote the indicator value at entry.
4. Keep it short. Give one example from the data if one was fetched.

## Always
- Base the explanation on the notes the search returns. Say if the notes don't cover the question.
- Make clear that indicators are inputs the DQN policy saw, not rules it follows.

## Never
- Give buy or sell signals, price targets, or predictions.
- State an indicator value for a trade without fetching that trade.

## Ask a person first
- Not needed: this skill only reads data.
