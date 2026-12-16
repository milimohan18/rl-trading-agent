"""
query_records tool: read-only SQL over app/data/records.db.

The model writes one SELECT; this module decides whether it may run.
Three layers keep it read-only, so no single check has to be perfect:

1. check_sql(): a plain-text guard. One statement only, must start with
   SELECT, no comments, and none of the write/admin keywords below.
2. The database is opened read-only (sqlite URI mode=ro) with query_only on,
   so even a statement that slipped past the guard cannot change anything.
3. Limits: at most MAX_ROWS rows come back, and a query is stopped after
   TIME_LIMIT_S seconds.

Errors are returned as {"error": "..."}; this tool never raises.
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

from app.tracing import traced

DB_FILE = Path(__file__).resolve().parent.parent / "data" / "records.db"
MAX_ROWS = 50
TIME_LIMIT_S = 2.0

# Statements and functions that write, change the schema, or reach outside the file.
BLOCKED_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ATTACH", "DETACH", "PRAGMA", "ALTER",
    "CREATE", "REPLACE", "VACUUM", "REINDEX", "TRUNCATE", "UPSERT", "LOAD_EXTENSION",
)
_BLOCKED = re.compile(r"\b(" + "|".join(BLOCKED_KEYWORDS) + r")\b", re.I)


def check_sql(sql: Any) -> Optional[str]:
    """Return why this SQL is refused, or None if it may run.

    Deliberately strict: a keyword is refused even inside a quoted string
    (e.g. WHERE note = 'delete me'). A false refusal is safer than a write.
    """
    if not isinstance(sql, str) or not sql.strip():
        return "error: sql must be a non-empty string"
    text = sql.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()          # one trailing semicolon is harmless
    if ";" in text:
        return "error: only one statement is allowed (found ';')"
    if "--" in text or "/*" in text:
        return "error: SQL comments are not allowed"
    if not re.match(r"select\b", text, re.I):
        return "error: only SELECT queries are allowed"
    found = _BLOCKED.search(text)
    if found:
        return f"error: '{found.group(1).upper()}' is not allowed; this tool is read-only"
    return None


def _connect() -> sqlite3.Connection:
    """Open records.db read-only; query_only makes SQLite itself refuse writes."""
    con = sqlite3.connect(f"{DB_FILE.as_uri()}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")   # set by our code, not by the model
    con.row_factory = sqlite3.Row
    return con


@traced("tool.query_records", run_type="tool")
def query_records(sql: str) -> Dict[str, Any]:
    """Run one read-only SELECT against records.db and return the rows."""
    problem = check_sql(sql)
    if problem:
        return {"error": problem}
    if not DB_FILE.exists():
        return {"error": "error: records.db not found; run python scripts/build_records_db.py"}

    deadline = time.monotonic() + TIME_LIMIT_S
    try:
        con = _connect()
        # SQLite calls this every 10,000 steps; returning True stops the query.
        con.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            cur = con.execute(sql.strip().rstrip(";"))
            rows = cur.fetchmany(MAX_ROWS + 1)
            columns = [d[0] for d in cur.description or []]
        finally:
            con.close()
    except sqlite3.Error as e:
        if "interrupted" in str(e):
            return {"error": f"error: query took longer than {TIME_LIMIT_S:g}s and was stopped"}
        return {"error": f"error: {e}"}

    truncated = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    result: Dict[str, Any] = {
        "row_count": len(rows),
        "columns": columns,
        "rows": [dict(r) for r in rows],
    }
    if truncated:
        result["note"] = (f"truncated: only the first {MAX_ROWS} rows are shown. Use COUNT, "
                          "SUM, AVG or GROUP BY for totals instead of counting rows.")
    return result


# ── Tool schema for the LLM ───────────────────────────────────────────────

def describe_schema() -> str:
    """Tables, owning department and columns, read from the database itself."""
    if not DB_FILE.exists():
        return "(records.db is missing: run python scripts/build_records_db.py)"
    con = _connect()
    try:
        lines = []
        about = con.execute(
            "SELECT table_name, department, description FROM about_tables ORDER BY rowid").fetchall()
        for t in about:
            cols = ", ".join(f"{c['name']} {c['type']}".strip()
                             for c in con.execute(f"PRAGMA table_info({t['table_name']})"))
            lines.append(f"- {t['table_name']} [{t['department']}]: {t['description']}\n"
                         f"  columns: {cols}")
        return "\n".join(lines)
    finally:
        con.close()


TOOL_SCHEMA = {
    "name": "query_records",
    "description": (
        "Run ONE read-only SQLite SELECT against the company records database and get the "
        f"rows back (at most {MAX_ROWS}). Use it for questions about employees, leave, "
        "invoices, suppliers, purchase orders, shipments, or to compute figures over the "
        "trades table. Compute counts, totals and averages in SQL (COUNT, SUM, ROUND(AVG(x),2), "
        "GROUP BY) rather than counting rows yourself. Dates are TEXT 'YYYY-MM-DD'. "
        "Only SELECT is allowed: no INSERT/UPDATE/DELETE/DROP/ATTACH/PRAGMA, no comments, "
        "one statement. Tables marked SAMPLE contain made-up demo data; say so when you "
        "answer from them.\n\nTables:\n" + describe_schema()
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "sql": {"type": "string", "description": "A single SQLite SELECT statement."},
        },
        "required": ["sql"],
    },
}
