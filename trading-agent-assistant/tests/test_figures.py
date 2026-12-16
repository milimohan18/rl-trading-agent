"""
Figure-accuracy tests: do the numbers the assistant works with match the source?

For each case:
  1. the expected figure is computed in plain Python from the raw rows
     (read straight from records.db, not through the tool);
  2. query_records runs the SQL the model would write, and its result must
     equal that figure;
  3. verify_answer must accept an answer quoting the right figure and reject
     the same answer with the figure changed.

Plus checks that the trades table matches trades.json row by row and that
get_trade_stats agrees with the database, and tests for the SQL guard.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from app.agent import verify_answer
from app.tools.records import DB_FILE, _connect, check_sql, query_records
from app.tools.trade_history import get_trade_stats

TRADES_JSON = Path(__file__).resolve().parent.parent / "app" / "data" / "trades.json"


def raw_rows(table: str) -> list:
    """Every row of a table, read directly (independent of query_records)."""
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    finally:
        con.close()


def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 1)


def _delivered_on_time() -> float:
    done = [s for s in raw_rows("shipments") if s["status"] == "Delivered"]
    return pct(sum(s["delivered_date"] <= s["expected_date"] for s in done), len(done))


def _top_supplier_spend() -> float:
    spend: dict = {}
    for po in raw_rows("purchase_orders"):
        if po["status"] != "Cancelled":
            spend[po["supplier_id"]] = spend.get(po["supplier_id"], 0) + po["total_amount"]
    return round(max(spend.values()), 2)


# (case id, SQL the model would send, expected figure from raw rows,
#  answer template, wrong value to plant in the answer)
CASES = [
    ("HR: active employees",
     "SELECT COUNT(*) AS n FROM employees WHERE status = 'Active'",
     lambda: sum(e["status"] == "Active" for e in raw_rows("employees")),
     "There are {v} active employees.", lambda v: v + 3),
    ("HR: average salary of active staff",
     "SELECT ROUND(AVG(annual_salary), 2) AS n FROM employees WHERE status = 'Active'",
     lambda: round(sum(e["annual_salary"] for e in raw_rows("employees") if e["status"] == "Active")
                   / sum(e["status"] == "Active" for e in raw_rows("employees")), 2),
     "The average salary of active staff is {v:,.2f}.", lambda v: v + 1250.0),
    ("HR: pending leave requests",
     "SELECT COUNT(*) AS n FROM leave_requests WHERE status = 'Pending'",
     lambda: sum(r["status"] == "Pending" for r in raw_rows("leave_requests")),
     "{v} leave requests are pending.", lambda v: v + 2),
    ("Finance: overdue invoices",
     "SELECT COUNT(*) AS n FROM invoices WHERE status = 'Overdue'",
     lambda: sum(i["status"] == "Overdue" for i in raw_rows("invoices")),
     "There are {v} overdue invoices.", lambda v: v + 1),
    ("Finance: overdue amount",
     "SELECT ROUND(SUM(amount), 2) AS n FROM invoices WHERE status = 'Overdue'",
     lambda: round(sum(i["amount"] for i in raw_rows("invoices") if i["status"] == "Overdue"), 2),
     "Overdue invoices total ${v:,.2f}.", lambda v: v + 360.0),
    ("Finance: share of invoices paid",
     "SELECT ROUND(100.0 * SUM(status = 'Paid') / COUNT(*), 1) AS n FROM invoices",
     lambda: pct(sum(i["status"] == "Paid" for i in raw_rows("invoices")), len(raw_rows("invoices"))),
     "{v}% of invoices are paid.", lambda v: round(v + 7.5, 1)),
    ("Procurement: value of received orders",
     "SELECT ROUND(SUM(total_amount), 2) AS n FROM purchase_orders WHERE status = 'Received'",
     lambda: round(sum(p["total_amount"] for p in raw_rows("purchase_orders")
                       if p["status"] == "Received"), 2),
     "Received purchase orders are worth ${v:,.2f}.", lambda v: v - 999.99),
    ("Procurement: biggest supplier spend",
     "SELECT ROUND(SUM(total_amount), 2) AS n FROM purchase_orders WHERE status != 'Cancelled' "
     "GROUP BY supplier_id ORDER BY n DESC LIMIT 1",
     _top_supplier_spend,
     "The biggest supplier received ${v:,.2f} in orders.", lambda v: v * 1.1),
    ("Procurement: active suppliers",
     "SELECT COUNT(*) AS n FROM suppliers WHERE active = 1",
     lambda: sum(s["active"] == 1 for s in raw_rows("suppliers")),
     "We have {v} active suppliers.", lambda v: v - 4),
    ("Operations: delayed shipments",
     "SELECT COUNT(*) AS n FROM shipments WHERE status = 'Delayed'",
     lambda: sum(s["status"] == "Delayed" for s in raw_rows("shipments")),
     "{v} shipments are delayed.", lambda v: v + 5),
    ("Operations: on-time delivery rate",
     "SELECT ROUND(100.0 * SUM(delivered_date <= expected_date) / COUNT(*), 1) AS n "
     "FROM shipments WHERE status = 'Delivered'",
     _delivered_on_time,
     "{v}% of delivered shipments arrived on time.", lambda v: round(v - 12.4, 1)),
    ("Trades: win rate",
     "SELECT ROUND(100.0 * SUM(pnl > 0) / COUNT(*), 1) AS n FROM trades",
     lambda: pct(sum(t["pnl"] > 0 for t in raw_rows("trades")), len(raw_rows("trades"))),
     "The agent's win rate was {v}%.", lambda v: 71.0),  # 71% was the real stale figure (F1)
    ("Trades: total P&L",
     "SELECT ROUND(SUM(pnl), 2) AS n FROM trades",
     lambda: round(sum(t["pnl"] for t in raw_rows("trades")), 2),
     "Total P&L across all trades was ${v:,.2f}.", lambda v: v + 500.0),
    ("HR: total approved leave days",
     "SELECT SUM(days) AS n FROM leave_requests WHERE status = 'Approved'",
     lambda: sum(r["days"] for r in raw_rows("leave_requests") if r["status"] == "Approved"),
     "Approved leave adds up to {v} days.", lambda v: v + 11),
    ("Finance: average invoice value",
     "SELECT ROUND(AVG(amount), 2) AS n FROM invoices",
     lambda: round(sum(i["amount"] for i in raw_rows("invoices")) / len(raw_rows("invoices")), 2),
     "The average invoice is ${v:,.2f}.", lambda v: v + 845.5),
    ("Procurement: average supplier rating",
     "SELECT ROUND(AVG(rating), 2) AS n FROM suppliers",
     lambda: round(sum(s["rating"] for s in raw_rows("suppliers")) / len(raw_rows("suppliers")), 2),
     "Suppliers are rated {v:.2f} out of 5 on average.", lambda v: v + 0.4),
    ("Operations: average transit days",
     "SELECT ROUND(AVG(julianday(delivered_date) - julianday(ship_date)), 2) AS n "
     "FROM shipments WHERE status = 'Delivered'",
     lambda: round(sum((date.fromisoformat(s["delivered_date"]) - date.fromisoformat(s["ship_date"])).days
                       for s in raw_rows("shipments") if s["status"] == "Delivered")
                   / sum(s["status"] == "Delivered" for s in raw_rows("shipments")), 2),
     "Delivered shipments took {v:.2f} days on average.", lambda v: v + 1.5),
]


@pytest.mark.parametrize("sql, expected_fn, template, wrong_fn",
                         [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_tool_figure_matches_source_and_verifier_catches_a_wrong_one(sql, expected_fn, template,
                                                                       wrong_fn):
    expected = expected_fn()
    out = query_records(sql)
    assert "error" not in out, out
    assert out["rows"][0]["n"] == pytest.approx(expected, abs=0.005)

    calls = [{"tool": "query_records", "input": {"sql": sql}, "output": out}]
    right = template.format(v=expected)
    wrong = template.format(v=wrong_fn(expected))
    assert verify_answer(right, calls) == [], right
    assert verify_answer(wrong, calls) != [], wrong


def test_purchase_order_total_per_supplier():
    """A multi-row figure: every supplier's order total, not just the top one."""
    expected: dict = {}
    for po in raw_rows("purchase_orders"):
        expected[po["supplier_id"]] = expected.get(po["supplier_id"], 0) + po["total_amount"]
    sql = ("SELECT supplier_id, ROUND(SUM(total_amount), 2) AS total FROM purchase_orders "
           "GROUP BY supplier_id ORDER BY supplier_id")
    out = query_records(sql)
    got = {r["supplier_id"]: r["total"] for r in out["rows"]}
    assert got.keys() == expected.keys()
    for sid, total in expected.items():
        assert got[sid] == pytest.approx(total, abs=0.005), sid

    calls = [{"tool": "query_records", "input": {"sql": sql}, "output": out}]
    sid, total = next(iter(sorted(expected.items())))
    assert verify_answer(f"Supplier {sid} received ${round(total, 2):,.2f} in orders.", calls) == []
    assert verify_answer(f"Supplier {sid} received ${round(total, 2) + 77.7:,.2f} in orders.",
                         calls) != []


def test_best_and_worst_trade_pnl():
    pnls = [t["pnl"] for t in raw_rows("trades")]
    sql = "SELECT MAX(pnl) AS best, MIN(pnl) AS worst FROM trades"
    out = query_records(sql)
    assert (out["rows"][0]["best"], out["rows"][0]["worst"]) == (max(pnls), min(pnls))

    calls = [{"tool": "query_records", "input": {"sql": sql}, "output": out}]
    right = f"The best trade made ${max(pnls):,.2f} and the worst lost ${abs(min(pnls)):,.2f}."
    wrong = f"The best trade made ${max(pnls):,.2f} and the worst lost ${abs(min(pnls)) + 50:,.2f}."
    assert verify_answer(right, calls) == []
    assert verify_answer(wrong, calls) != []


def test_trades_table_matches_trades_json_row_by_row():
    source = {t["trade_id"]: t for t in json.loads(TRADES_JSON.read_text(encoding="utf-8"))}
    table = {t["trade_id"]: t for t in raw_rows("trades")}
    assert table.keys() == source.keys() and len(table) == 29
    for tid, t in source.items():
        for col in ("entry_date", "exit_date", "entry_price", "exit_price", "pnl", "pnl_pct"):
            assert table[tid][col] == t[col], (tid, col)
        assert json.loads(table[tid]["indicators_at_entry"]) == t["indicators_at_entry"]


def test_get_trade_stats_agrees_with_the_database():
    stats = get_trade_stats()
    out = query_records("SELECT COUNT(*) AS total, SUM(pnl < 0) AS losers, "
                        "ROUND(100.0 * SUM(pnl > 0) / COUNT(*), 1) AS win_rate FROM trades")
    row = out["rows"][0]
    assert (stats["total_trades"], stats["losing_trades"], stats["win_rate_pct"]) == \
           (row["total"], row["losers"], row["win_rate"]) == (29, 4, 86.2)


# ── SQL guard ─────────────────────────────────────────────────────────────

BLOCKED = {
    "insert": "INSERT INTO suppliers (name) VALUES ('x')",
    "update": "UPDATE invoices SET status = 'Paid'",
    "delete": "DELETE FROM employees",
    "drop": "DROP TABLE trades",
    "attach": "ATTACH DATABASE 'other.db' AS o",
    "pragma": "PRAGMA writable_schema = ON",
    "create": "CREATE TABLE t (x)",
    "alter": "ALTER TABLE trades ADD COLUMN x",
    "replace": "REPLACE INTO suppliers (supplier_id) VALUES (1)",
    "vacuum": "VACUUM",
    "two statements": "SELECT 1; DROP TABLE trades",
    "select then write": "SELECT * FROM trades; DELETE FROM trades",
    "write hidden in select": "SELECT * FROM trades WHERE 1 = 1 AND (DELETE FROM trades)",
    "line comment": "SELECT * FROM trades -- ; DROP TABLE trades",
    "block comment": "SELECT /* x */ * FROM trades",
    "with/cte": "WITH x AS (SELECT 1) SELECT * FROM x",
    "empty": "   ",
    "not a string": None,
}


@pytest.mark.parametrize("sql", list(BLOCKED.values()), ids=list(BLOCKED))
def test_sql_guard_rejects_blocked_statements(sql):
    before = hashlib.md5(DB_FILE.read_bytes()).hexdigest()
    assert check_sql(sql) is not None
    assert "error" in query_records(sql)
    assert hashlib.md5(DB_FILE.read_bytes()).hexdigest() == before  # file unchanged


def test_connection_is_read_only_even_without_the_guard():
    """Second layer: if a write ever got past check_sql, SQLite itself refuses it."""
    con = _connect()
    try:
        with pytest.raises(sqlite3.Error):
            con.execute("DELETE FROM employees")
    finally:
        con.close()


def test_row_cap_and_bad_sql_return_errors_not_exceptions():
    out = query_records("SELECT * FROM trades t1, trades t2")  # 841 rows
    assert out["row_count"] == 50 and "truncated" in out["note"]
    assert query_records("SELECT * FROM no_such_table")["error"].startswith("error:")
    assert query_records("SELECT * FROM trades;")["row_count"] == 29  # one trailing ; is fine
