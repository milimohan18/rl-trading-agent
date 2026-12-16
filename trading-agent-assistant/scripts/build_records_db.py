"""
Build app/data/records.db, the records database the assistant answers from.

    python scripts/build_records_db.py

What goes in:
- trades:           the 29 real backtest trades, copied from app/data/trades.json
- employees, leave_requests (HR), invoices (Finance),
  suppliers, purchase_orders (Procurement), shipments (Operations):
                    SAMPLE business data, made up for the demo. Seeded, so every
                    rebuild gives exactly the same rows.
- about_tables:     one row per table saying which department owns it and
                    whether it is sample data.

The file is deleted and rebuilt from scratch each time.
"""

from __future__ import annotations

import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "app" / "data"
DB_FILE = DATA_DIR / "records.db"
TRADES_FILE = DATA_DIR / "trades.json"

AS_OF = date(2026, 6, 30)  # "today" for the sample data, so Overdue/In transit never drift
rng = random.Random(42)    # fixed seed -> identical sample rows on every build

FIRST = ["Aisha", "Omar", "Priya", "Daniel", "Fatima", "Lucas", "Mei", "Rahul", "Sara", "Yusuf",
         "Elena", "Karim", "Nadia", "Tom", "Leila", "Arjun", "Hana", "Marco", "Zara", "Ivan"]
LAST = ["Haddad", "Nair", "Fernandes", "Khan", "Okafor", "Silva", "Chen", "Rossi", "Mansour",
        "Patel", "Ibrahim", "Novak", "Kumar", "Saleh", "Brooks"]
DEPARTMENTS = ["HR", "Finance", "Procurement", "Operations", "IT", "Sales"]
TITLES = {
    "HR": ["HR Officer", "Recruiter", "HR Manager"],
    "Finance": ["Accountant", "Finance Analyst", "Payroll Officer"],
    "Procurement": ["Buyer", "Procurement Officer", "Category Manager"],
    "Operations": ["Logistics Coordinator", "Warehouse Lead", "Operations Manager"],
    "IT": ["Support Engineer", "Systems Administrator", "Network Engineer"],
    "Sales": ["Account Manager", "Sales Executive", "Pre-sales Engineer"],
}
SUPPLIER_WORDS = ["Bluepeak", "Corelink", "Datavale", "Everline", "Fortisan", "Greenbay",
                  "Helixon", "Ironwick", "Kestrel", "Lumora", "Meridia", "Novaline",
                  "Orbitas", "Pinecrest", "Quantis", "Redwharf", "Silverly", "Tidewell",
                  "Umbra", "Vantor"]
CATEGORIES = {
    "Laptops": [("Business laptop 14in", 900, 1400), ("Developer laptop 16in", 1500, 2400)],
    "Networking": [("24-port switch", 300, 900), ("Wi-Fi access point", 120, 380)],
    "Licences": [("Office suite licence (1 yr)", 90, 160), ("Endpoint security licence", 25, 60)],
    "Peripherals": [("27in monitor", 180, 420), ("Docking station", 110, 260)],
    "Servers": [("Rack server", 4200, 9800), ("NAS storage unit", 1100, 3200)],
}
CARRIERS = ["FastFreight", "BlueRoute Logistics", "Gulf Express", "CargoLine"]
CITIES = ["Dubai", "Abu Dhabi", "Sharjah", "Riyadh", "Doha", "Muscat"]


def day(start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def build_trades(cur: sqlite3.Cursor) -> None:
    cur.execute("""CREATE TABLE trades (
        trade_id INTEGER PRIMARY KEY, symbol TEXT, action TEXT, position_type TEXT,
        entry_date TEXT, entry_price REAL, exit_date TEXT, exit_price REAL,
        pnl REAL, pnl_pct REAL,
        indicators_at_entry TEXT, indicators_at_exit TEXT)""")  # indicators kept as JSON text
    for t in json.loads(TRADES_FILE.read_text(encoding="utf-8")):
        cur.execute("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
            t["trade_id"], t["symbol"], t["action"], t["position_type"],
            t["entry_date"], t["entry_price"], t["exit_date"], t["exit_price"],
            t["pnl"], t["pnl_pct"],
            json.dumps(t["indicators_at_entry"]), json.dumps(t["indicators_at_exit"])))


def build_hr(cur: sqlite3.Cursor) -> None:
    cur.execute("""CREATE TABLE employees (
        employee_id INTEGER PRIMARY KEY, full_name TEXT, department TEXT, job_title TEXT,
        hire_date TEXT, annual_salary INTEGER, status TEXT)""")  # status: Active | On leave | Left
    for i in range(1, 31):
        dept = DEPARTMENTS[(i - 1) % len(DEPARTMENTS)]
        cur.execute("INSERT INTO employees VALUES (?,?,?,?,?,?,?)", (
            i, f"{rng.choice(FIRST)} {rng.choice(LAST)}", dept, rng.choice(TITLES[dept]),
            day(date(2018, 1, 1), date(2026, 3, 31)).isoformat(),
            rng.randrange(48000, 132000, 500),
            rng.choices(["Active", "On leave", "Left"], weights=[22, 3, 3])[0]))

    cur.execute("""CREATE TABLE leave_requests (
        request_id INTEGER PRIMARY KEY, employee_id INTEGER REFERENCES employees(employee_id),
        leave_type TEXT, start_date TEXT, end_date TEXT, days INTEGER, status TEXT)""")
    for i in range(1, 36):
        start = day(date(2026, 1, 5), date(2026, 8, 20))
        days = rng.randint(1, 12)
        cur.execute("INSERT INTO leave_requests VALUES (?,?,?,?,?,?,?)", (
            i, rng.randint(1, 30), rng.choice(["Annual", "Annual", "Sick", "Unpaid", "Parental"]),
            start.isoformat(), (start + timedelta(days=days - 1)).isoformat(), days,
            rng.choices(["Approved", "Pending", "Rejected"], weights=[6, 3, 1])[0]))


def build_procurement(cur: sqlite3.Cursor) -> list:
    cur.execute("""CREATE TABLE suppliers (
        supplier_id INTEGER PRIMARY KEY, name TEXT, category TEXT, country TEXT,
        rating REAL, active INTEGER)""")  # rating 1.0-5.0, active 1/0
    cats = list(CATEGORIES)
    for i, word in enumerate(SUPPLIER_WORDS, start=1):
        cat = cats[(i - 1) % len(cats)]
        cur.execute("INSERT INTO suppliers VALUES (?,?,?,?,?,?)", (
            i, f"{word} {rng.choice(['Trading', 'Systems', 'Supplies', 'Technologies'])}",
            cat, rng.choice(["UAE", "UAE", "Saudi Arabia", "India", "Germany", "China"]),
            round(rng.uniform(2.5, 5.0), 1), rng.choices([1, 0], weights=[9, 1])[0]))

    cur.execute("""CREATE TABLE purchase_orders (
        po_id INTEGER PRIMARY KEY, supplier_id INTEGER REFERENCES suppliers(supplier_id),
        item TEXT, quantity INTEGER, unit_price REAL, total_amount REAL,
        order_date TEXT, status TEXT, requested_by TEXT)""")
    orders = []
    for i in range(1, 36):
        supplier = rng.randint(1, 20)
        item, lo, hi = rng.choice(CATEGORIES[cats[(supplier - 1) % len(cats)]])
        qty = rng.randint(1, 40)
        price = round(rng.uniform(lo, hi), 2)
        order_date = day(date(2026, 1, 2), date(2026, 6, 20))
        status = rng.choices(["Approved", "Received", "Draft", "Cancelled"], weights=[4, 5, 2, 1])[0]
        cur.execute("INSERT INTO purchase_orders VALUES (?,?,?,?,?,?,?,?,?)", (
            1000 + i, supplier, item, qty, price, round(qty * price, 2),
            order_date.isoformat(), status, rng.choice(DEPARTMENTS)))
        orders.append((1000 + i, supplier, round(qty * price, 2), order_date, status))
    return orders


def build_finance(cur: sqlite3.Cursor, orders: list) -> None:
    cur.execute("""CREATE TABLE invoices (
        invoice_id TEXT PRIMARY KEY, supplier_id INTEGER REFERENCES suppliers(supplier_id),
        po_id INTEGER REFERENCES purchase_orders(po_id), issue_date TEXT, due_date TEXT,
        amount REAL, status TEXT, paid_date TEXT)""")  # status: Paid | Unpaid | Overdue
    billable = [o for o in orders if o[4] in ("Approved", "Received")]
    for n, (po_id, supplier, amount, order_date, _) in enumerate(billable[:30], start=1):
        issue = order_date + timedelta(days=rng.randint(2, 15))
        due = issue + timedelta(days=30)
        paid = rng.random() < 0.55 and due <= AS_OF + timedelta(days=20)
        paid_date = (issue + timedelta(days=rng.randint(5, 35))).isoformat() if paid else None
        status = "Paid" if paid else ("Overdue" if due < AS_OF else "Unpaid")
        cur.execute("INSERT INTO invoices VALUES (?,?,?,?,?,?,?,?)", (
            f"INV-{2000 + n}", supplier, po_id, issue.isoformat(), due.isoformat(),
            amount, status, paid_date))


def build_operations(cur: sqlite3.Cursor, orders: list) -> None:
    cur.execute("""CREATE TABLE shipments (
        shipment_id TEXT PRIMARY KEY, po_id INTEGER REFERENCES purchase_orders(po_id),
        carrier TEXT, origin TEXT, destination TEXT, ship_date TEXT, expected_date TEXT,
        delivered_date TEXT, status TEXT)""")  # status: Delivered | In transit | Delayed
    shippable = [o for o in orders if o[4] in ("Approved", "Received")]
    for n, (po_id, _, _, order_date, _) in enumerate(shippable[:30], start=1):
        ship = order_date + timedelta(days=rng.randint(1, 6))
        expected = ship + timedelta(days=rng.randint(2, 9))
        if expected < AS_OF and rng.random() < 0.85:
            delivered = expected + timedelta(days=rng.choice([-1, 0, 0, 1, 2, 4]))
            status, delivered_s = "Delivered", delivered.isoformat()
        else:
            status, delivered_s = ("Delayed" if expected < AS_OF else "In transit"), None
        cur.execute("INSERT INTO shipments VALUES (?,?,?,?,?,?,?,?,?)", (
            f"SHP-{3000 + n}", po_id, rng.choice(CARRIERS), rng.choice(CITIES),
            rng.choice(CITIES), ship.isoformat(), expected.isoformat(), delivered_s, status))


ABOUT = [
    ("trades", "Trading", "The RL (DQN) agent's 29 backtest trades on BTC-USD. Real project data.", 0),
    ("employees", "HR", "SAMPLE: staff list with department, job title, salary and status.", 1),
    ("leave_requests", "HR", "SAMPLE: leave requests with type, dates, days and approval status.", 1),
    ("invoices", "Finance", "SAMPLE: supplier invoices with amount, due date and Paid/Unpaid/Overdue.", 1),
    ("suppliers", "Procurement", "SAMPLE: suppliers with category, country, rating and active flag.", 1),
    ("purchase_orders", "Procurement", "SAMPLE: purchase orders with supplier, item, quantity, totals and status.", 1),
    ("shipments", "Operations", "SAMPLE: shipments for purchase orders with carrier, dates and status.", 1),
]


def main() -> None:
    DB_FILE.unlink(missing_ok=True)
    con = sqlite3.connect(DB_FILE)
    cur = con.cursor()
    build_trades(cur)
    build_hr(cur)
    orders = build_procurement(cur)
    build_finance(cur, orders)
    build_operations(cur, orders)
    cur.execute("CREATE TABLE about_tables (table_name TEXT PRIMARY KEY, department TEXT, "
                "description TEXT, is_sample INTEGER)")
    cur.executemany("INSERT INTO about_tables VALUES (?,?,?,?)", ABOUT)
    con.commit()
    for (name,) in cur.execute("SELECT table_name FROM about_tables").fetchall():
        print(f"{name:16} {cur.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]:3} rows")
    con.close()
    print(f"built {DB_FILE}")


if __name__ == "__main__":
    main()
