"""MCP server: read-only tools only, real data, and the 'error: ...' contract."""

from __future__ import annotations

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_mcp_server_is_read_only_and_returns_real_stats():
    import mcp_server

    names = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
    assert names == {"get_trade_stats", "get_trade_history"}  # never place_paper_trade

    stats = json.loads(mcp_server.get_trade_stats())
    assert (stats["total_trades"], stats["losing_trades"], stats["win_rate_pct"]) == (29, 4, 86.2)

    assert mcp_server.get_trade_history("not-a-date", "2026-04-30").startswith("error:")
    assert mcp_server.get_trade_history(None, None).startswith("error:")
