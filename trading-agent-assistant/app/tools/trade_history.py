"""
Trade history tool — fetches executed trades from the mock trade log.

The tool returns structured data (list of trade dicts) so the LLM can
compose its own natural-language answer.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.tracing import traced


# Path to the trade data file (relative to this module)
_DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "trades.json"

# Cached trade data — loaded once on first call
_trades_cache: Optional[List[Dict[str, Any]]] = None


def _load_trades() -> List[Dict[str, Any]]:
    """Load and cache the trade data from disk."""
    global _trades_cache
    if _trades_cache is None:
        with open(_DATA_FILE, "r") as f:
            _trades_cache = json.load(f)
    return _trades_cache


def _parse_date(date_str: str) -> date:
    """Parse an ISO date string (YYYY-MM-DD) into a date object."""
    return datetime.strptime(date_str, "%Y-%m-%d").date()


@traced("tool.get_trade_history", run_type="tool")
def get_trade_history(
    start_date: str,
    end_date: str,
    symbol: Optional[str] = None,
    sort_by: Optional[str] = None,
    max_results: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Fetch executed trades for a date range, optionally filtered by symbol.

    Parameters
    ----------
    start_date : str
        ISO date string, e.g. ``"2025-08-01"``.
    end_date : str
        ISO date string, e.g. ``"2025-08-31"``.
    symbol : str, optional
        Ticker symbol filter, e.g. ``"BTC-USD"``.
    sort_by : str, optional
        Sort results. Options: ``"pnl"`` (highest first), ``"pnl_asc"``
        (lowest first), ``"date"`` (chronological), ``"date_desc"`` (newest first).
    max_results : int, optional
        Maximum number of trade records to return (default: all).

    Returns
    -------
    list[dict]
        List of trade records. Each trade contains:
        - trade_id, symbol, action, position_type
        - entry_date, entry_price, exit_date, exit_price
        - pnl, pnl_pct
        - indicators_at_entry, indicators_at_exit
    """
    for name, value in (("start_date", start_date), ("end_date", end_date)):
        if not isinstance(value, str) or not value.strip():
            return [{"error": f"error: {name} must be a date string like 2025-08-01, got {value!r}."}]
    if symbol is not None and not isinstance(symbol, str):
        return [{"error": f"error: symbol must be a string like BTC-USD, got {symbol!r}."}]
    if max_results is not None and (isinstance(max_results, bool) or not isinstance(max_results, int)):
        return [{"error": f"error: max_results must be a whole number, got {max_results!r}."}]

    trades = _load_trades()

    try:
        start = _parse_date(start_date)
        end = _parse_date(end_date)
    except ValueError as e:
        return [{"error": f"error: invalid date format: {e}. Use YYYY-MM-DD."}]

    if start > end:
        return [{"error": "error: start_date must be before or equal to end_date."}]

    results: List[Dict[str, Any]] = []
    for trade in trades:
        entry = _parse_date(trade["entry_date"])
        exit_ = _parse_date(trade["exit_date"])

        # Include trade if it overlaps with the requested date range
        if exit_ < start or entry > end:
            continue

        # Apply symbol filter if provided
        if symbol and trade["symbol"].upper() != symbol.upper():
            continue

        results.append(trade)

    # Apply sorting
    if sort_by == "pnl":
        results.sort(key=lambda t: t["pnl"], reverse=True)
    elif sort_by == "pnl_asc":
        results.sort(key=lambda t: t["pnl"])
    elif sort_by == "date_desc":
        results.sort(key=lambda t: t["entry_date"], reverse=True)
    # default "date" / None: trades.json is already chronological

    # Apply result cap
    if max_results is not None and max_results > 0:
        results = results[:max_results]

    return results


@traced("tool.get_trade_stats", run_type="tool")
def get_trade_stats(
    start_date: str = "2025-07-01",
    end_date: str = "2026-04-30",
    symbol: Optional[str] = None,
) -> Dict[str, Any]:
    """Counts and totals for a period, computed from the trade log.

    Use this instead of fetching every trade: it answers "how many", "win
    rate", "total P&L" and "best/worst trade" in a few hundred tokens.
    """
    trades = get_trade_history(start_date, end_date, symbol=symbol)
    if trades and "error" in trades[0]:
        return trades[0]

    winners = [t for t in trades if t["pnl"] > 0]
    losers = [t for t in trades if t["pnl"] < 0]

    def brief(t: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if t is None:
            return None
        return {k: t[k] for k in ("trade_id", "entry_date", "exit_date", "pnl", "pnl_pct")}

    return {
        "period": {"start_date": start_date, "end_date": end_date, "symbol": symbol or "all"},
        "total_trades": len(trades),
        "winning_trades": len(winners),
        "losing_trades": len(losers),
        "win_rate_pct": round(100 * len(winners) / len(trades), 1) if trades else None,
        "total_pnl": round(sum(t["pnl"] for t in trades), 2),
        "average_pnl": round(sum(t["pnl"] for t in trades) / len(trades), 2) if trades else None,
        "best_trade": brief(max(trades, key=lambda t: t["pnl"], default=None)),
        "worst_trade": brief(min(trades, key=lambda t: t["pnl"], default=None)),
        "losing_trade_ids": [t["trade_id"] for t in losers],
    }


# ── Tool schema for the LLM (Anthropic format) ─────────────────────────────

TOOL_SCHEMA = {
    "name": "get_trade_history",
    "description": (
        "Fetch executed trades and their outcomes for a date range, "
        "optionally filtered by symbol. Returns structured data including "
        "entry/exit prices, P&L, and technical indicator values at the "
        "time of each trade. Use sort_by='pnl' with max_results=1 to get "
        "the most profitable trade; use sort_by='pnl_asc' with max_results=1 "
        "to get the worst trade."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "start_date": {
                "type": "string",
                "description": "ISO date, e.g. 2025-08-01",
            },
            "end_date": {
                "type": "string",
                "description": "ISO date, e.g. 2025-08-31",
            },
            "symbol": {
                "type": "string",
                "description": "Optional ticker filter, e.g. BTC-USD",
            },
            "sort_by": {
                "type": "string",
                "enum": ["pnl", "pnl_asc", "date", "date_desc"],
                "description": (
                    "Sort order: 'pnl' = highest P&L first, 'pnl_asc' = lowest first, "
                    "'date' = chronological (default), 'date_desc' = newest first."
                ),
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of records to return. Use 1 to get a single top result.",
            },
        },
        "required": ["start_date", "end_date"],
    },
}


STATS_TOOL_SCHEMA = {
    "name": "get_trade_stats",
    "description": (
        "Counts and totals for a period: total, winning and losing trades, "
        "win rate, total and average P&L, best and worst trade. Use this for "
        "any 'how many', 'win rate', 'overall' or 'total' question instead of "
        "fetching every trade. Defaults to the whole test period."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "start_date": {"type": "string", "description": "ISO date, default 2025-07-01"},
            "end_date": {"type": "string", "description": "ISO date, default 2026-04-30"},
            "symbol": {"type": "string", "description": "Optional ticker filter, e.g. BTC-USD"},
        },
        "required": [],
    },
}
