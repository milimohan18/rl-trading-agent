"""
Paper-trade tool — records a simulated order in paper_trades.json.

No real money moves, but it writes data in the user's name, so the agent
must get human approval first (see the gate in app/agent.py).
"""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from app.tracing import traced

PAPER_TRADES_FILE = Path(__file__).resolve().parent.parent / "data" / "paper_trades.json"
_PRICE_CSV = Path(__file__).resolve().parents[3] / "data" / "BTC-USD_test.csv"
_TRADES_FILE = Path(__file__).resolve().parent.parent / "data" / "trades.json"

ALLOWED_SYMBOLS = {"BTC-USD"}
MAX_QUANTITY = 1.0  # BTC per order


def reference_price() -> float:
    """Last close in the test data, or the last exit price in the trade log."""
    if _PRICE_CSV.exists():
        with open(_PRICE_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            return round(float(rows[-1]["Close"]), 2)
    trades = json.loads(_TRADES_FILE.read_text())
    return float(trades[-1]["exit_price"])


def validate_paper_trade(symbol: Any, side: Any, quantity: Any) -> Optional[str]:
    """Return an 'error: ...' message if the order is invalid, else None."""
    if not isinstance(symbol, str) or symbol.upper() not in ALLOWED_SYMBOLS:
        return f"error: symbol must be one of {sorted(ALLOWED_SYMBOLS)}, got {symbol!r}."
    if side not in ("buy", "sell"):
        return f"error: side must be 'buy' or 'sell', got {side!r}."
    if isinstance(quantity, bool) or not isinstance(quantity, (int, float)):
        return f"error: quantity must be a number, got {quantity!r}."
    if not 0 < quantity <= MAX_QUANTITY:
        return f"error: quantity must be above 0 and at most {MAX_QUANTITY} BTC, got {quantity}."
    return None


@traced("tool.place_paper_trade", run_type="tool")
def place_paper_trade(
    symbol: str,
    side: str,
    quantity: float,
    reason: str = "",
    approved_by: str = "",
) -> Dict[str, Any]:
    """Append a simulated order to paper_trades.json and return it."""
    problem = validate_paper_trade(symbol, side, quantity)
    if problem:
        return {"error": problem}

    price = reference_price()
    order = {
        "order_id": uuid.uuid4().hex[:8],
        "placed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "symbol": symbol.upper(),
        "side": side,
        "quantity": quantity,
        "reference_price": price,
        "notional_usd": round(price * quantity, 2),
        "reason": reason,
        "approved_by": approved_by,
    }
    orders = json.loads(PAPER_TRADES_FILE.read_text()) if PAPER_TRADES_FILE.exists() else []
    orders.append(order)
    PAPER_TRADES_FILE.write_text(json.dumps(orders, indent=2))
    return {"status": "placed", **order}


TOOL_SCHEMA = {
    "name": "place_paper_trade",
    "description": (
        "Place a simulated (paper) order for BTC-USD at the latest reference "
        "price. This WRITES a record in the user's name and needs the user's "
        "approval. Only use it when the user explicitly asks to place a trade."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Ticker, only BTC-USD is allowed"},
            "side": {"type": "string", "enum": ["buy", "sell"]},
            "quantity": {
                "type": "number",
                "description": f"Amount of BTC, above 0 and at most {MAX_QUANTITY}",
            },
            "reason": {
                "type": "string",
                "description": "Why you are proposing this trade, citing the data you used",
            },
        },
        "required": ["symbol", "side", "quantity", "reason"],
    },
}
