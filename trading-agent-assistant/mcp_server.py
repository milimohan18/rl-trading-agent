#!/usr/bin/env python
"""
MCP server: exposes the agent's two READ-ONLY trade tools to any MCP client.

    python mcp_server.py            # stdio transport (what MCP clients launch)

Tools: get_trade_stats, get_trade_history. They reuse app/tools/trade_history.py.
place_paper_trade is deliberately NOT exposed: it writes data and needs a human
approval gate, which only the agent's own loop provides.

Error contract (same as the agent's tools): bad input returns a string starting with
"error: ...". Tools never raise. Success returns the result as JSON text.

Uses the MCP Python SDK 2.x, where FastMCP is called MCPServer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from app.tools import trade_history  # noqa: E402

server = MCPServer(
    name="trading-agent-data",
    instructions=("Read-only access to a DQN trading agent's BTC-USD backtest trades "
                  "(2025-07-01 to 2026-04-30). Use get_trade_stats for counts, win rate and "
                  "totals; get_trade_history for individual trades."),
)


def _as_text(result: Any) -> str:
    """Map a tool result to the error contract: 'error: ...' or JSON text."""
    if isinstance(result, list) and len(result) == 1 and isinstance(result[0], dict) and "error" in result[0]:
        result = result[0]["error"]
    elif isinstance(result, dict) and "error" in result:
        result = result["error"]
    if isinstance(result, str):
        return result if result.startswith("error:") else f"error: {result}"
    return json.dumps(result, default=str)


@server.tool(description="Counts, win rate, total and average P&L, best/worst trade and "
                         "losing trade IDs for a period (ISO dates). Read-only.")
def get_trade_stats(start_date: str = "2025-07-01", end_date: str = "2026-04-30",
                    symbol: Optional[str] = None) -> str:
    try:
        return _as_text(trade_history.get_trade_stats(start_date, end_date, symbol))
    except Exception as e:  # the contract: never raise
        return f"error: {type(e).__name__}: {e}"


@server.tool(description="Executed trades between two ISO dates, with entry/exit prices, P&L and "
                         "indicator values at entry. sort_by: pnl (highest first), pnl_asc, date (default), date_desc. "
                         "Read-only.")
def get_trade_history(start_date: str, end_date: str, symbol: Optional[str] = None,
                      sort_by: Optional[str] = None, max_results: Optional[int] = None) -> str:
    try:
        return _as_text(trade_history.get_trade_history(start_date, end_date, symbol, sort_by, max_results))
    except Exception as e:  # the contract: never raise
        return f"error: {type(e).__name__}: {e}"


if __name__ == "__main__":
    server.run("stdio")
