#!/usr/bin/env python
"""
MCP demo: start mcp_server.py as a separate process over stdio, list its tools,
call them, and print the real results.

    python scripts/mcp_demo.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _text(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py")], cwd=str(ROOT))
    print(f"# Starting MCP server as a separate process: {Path(sys.executable).name} mcp_server.py (stdio)")
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            info = getattr(init, "server_info", None) or getattr(init, "serverInfo", None)
            print(f"# Connected to server: {getattr(info, 'name', '?')}")

            tools = await session.list_tools()
            print(f"\n# list_tools -> {len(tools.tools)} tools")
            for t in tools.tools:
                print(f"  - {t.name}: {(t.description or '')[:90]}")
            names = {t.name for t in tools.tools}
            print(f"  place_paper_trade exposed? {'YES (problem)' if 'place_paper_trade' in names else 'no (read-only server)'}")

            print("\n# call_tool get_trade_stats {}  (whole test period)")
            stats = json.loads(_text(await session.call_tool("get_trade_stats", {})))
            print(json.dumps({k: stats[k] for k in ("total_trades", "winning_trades", "losing_trades",
                                                    "win_rate_pct", "total_pnl", "losing_trade_ids")}, indent=2))
            print(f"  => {stats['total_trades']} trades, {stats['losing_trades']} losers, "
                  f"win rate {stats['win_rate_pct']}%")

            print("\n# call_tool get_trade_history worst trade (sort_by=pnl_asc, max_results=1)")
            worst = json.loads(_text(await session.call_tool("get_trade_history", {
                "start_date": "2025-07-01", "end_date": "2026-04-30", "sort_by": "pnl_asc", "max_results": 1})))
            w = worst[0]
            print(f"  trade {w['trade_id']}: {w['entry_date']} -> {w['exit_date']}, P&L {w['pnl']} ({w['pnl_pct']}%)")

            print("\n# call_tool get_trade_history with a bad date (error contract: returns 'error: ...', no exception)")
            print("  " + _text(await session.call_tool("get_trade_history", {"start_date": "not-a-date",
                                                                             "end_date": "2026-04-30"})))


if __name__ == "__main__":
    asyncio.run(main())
