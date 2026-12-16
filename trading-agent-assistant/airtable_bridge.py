"""
Airtable bridge: answers questions that staff submit in an Airtable form.

    python airtable_bridge.py                 # process every Pending record once
    python airtable_bridge.py --watch         # keep going, checking every 30 s
    python airtable_bridge.py --create-table  # create the Questions table (needs schema.bases:write)

For each record in the "Questions" table with Status = "Pending":
  1. send its Question (and Department, if it is one the API accepts) to the
     assistant's POST /ask endpoint;
  2. success -> write Answer, set Status = "Answered" and "Answered at";
  3. failure -> set Status = "Error" and write the reason to Answer, so the
     record is flagged for a person to follow up; then carry on with the next.
Empty questions are marked Error ("Empty question") without calling the assistant.
A trade request that needs a person's approval is also marked Error, because
approval happens in the web chat, not in Airtable.

Settings come from .env: AIRTABLE_TOKEN, AIRTABLE_BASE_ID, ASSISTANT_URL
(default http://localhost:8000) and optionally AIRTABLE_TABLE (default Questions).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

AIRTABLE_API = "https://api.airtable.com/v0"
DEPARTMENTS = ("HR", "Finance", "Procurement", "Operations")  # what /ask accepts
ASK_TIMEOUT_S = 120     # one agent answer can take a while (tool calls + verifier)
AIRTABLE_PAUSE_S = 0.25  # Airtable allows 5 requests per second per base
MAX_ANSWER_CHARS = 20_000

# The table the bridge expects. Used by --create-table and printed if it can't create it.
QUESTIONS_FIELDS: List[Dict[str, Any]] = [
    {"name": "Question", "type": "multilineText"},
    {"name": "Department", "type": "singleSelect",
     "options": {"choices": [{"name": d} for d in DEPARTMENTS]}},
    {"name": "Submitted by", "type": "singleLineText"},
    {"name": "Email", "type": "email"},
    {"name": "Status", "type": "singleSelect",
     "options": {"choices": [{"name": s} for s in ("Pending", "Answered", "Error")]}},
    {"name": "Answer", "type": "multilineText"},
    {"name": "Answered at", "type": "dateTime",
     "options": {"dateFormat": {"name": "iso"}, "timeFormat": {"name": "24hour"}, "timeZone": "utc"}},
]


class BridgeError(Exception):
    """A record could not be answered; the message is written to Answer."""


def base_id_from(value: str) -> str:
    """Accept a base ID (appXXXXXXXXXXXXXX) or a pasted Airtable URL that contains one."""
    found = re.search(r"\bapp[A-Za-z0-9]{14}\b", value)
    if not found:
        sys.exit("AIRTABLE_BASE_ID must be a base ID like appXXXXXXXXXXXXXX (or the base's URL)")
    return found.group(0)


@dataclass
class Config:
    token: str
    base_id: str
    assistant_url: str = "http://localhost:8000"
    table: str = "Questions"

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv(Path(__file__).resolve().parent / ".env")
        missing = [k for k in ("AIRTABLE_TOKEN", "AIRTABLE_BASE_ID") if not os.getenv(k)]
        if missing:
            sys.exit(f"Missing in .env: {', '.join(missing)} (see .env.example)")
        return cls(os.environ["AIRTABLE_TOKEN"], base_id_from(os.environ["AIRTABLE_BASE_ID"]),
                   os.getenv("ASSISTANT_URL", "http://localhost:8000").rstrip("/"),
                   os.getenv("AIRTABLE_TABLE", "Questions"))

    @property
    def table_url(self) -> str:
        return f"{AIRTABLE_API}/{self.base_id}/{requests.utils.quote(self.table)}"

    @property
    def headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}


# ── Airtable ──────────────────────────────────────────────────────────────

def list_pending(session: requests.Session, cfg: Config) -> List[Dict[str, Any]]:
    """Every record with Status = Pending. Airtable returns 100 per page plus an
    'offset' while there are more, so keep asking until there is no offset."""
    records: List[Dict[str, Any]] = []
    params: Dict[str, Any] = {"filterByFormula": "{Status} = 'Pending'", "pageSize": 100}
    while True:
        r = session.get(cfg.table_url, headers=cfg.headers, params=params, timeout=30)
        r.raise_for_status()  # can't even read the table: stop, nothing to flag
        page = r.json()
        records.extend(page.get("records", []))
        if not page.get("offset"):
            return records
        params["offset"] = page["offset"]
        time.sleep(AIRTABLE_PAUSE_S)


def update_record(session: requests.Session, cfg: Config, record_id: str,
                  fields: Dict[str, Any]) -> None:
    r = session.patch(f"{cfg.table_url}/{record_id}", headers=cfg.headers,
                      json={"fields": fields, "typecast": True}, timeout=30)
    r.raise_for_status()
    time.sleep(AIRTABLE_PAUSE_S)


# ── Assistant ─────────────────────────────────────────────────────────────

def ask_assistant(session: requests.Session, cfg: Config, question: str,
                  department: Optional[str]) -> str:
    """POST /ask and return the answer text, or raise BridgeError with the reason."""
    body: Dict[str, Any] = {"question": question}
    if department in DEPARTMENTS:
        body["department"] = department
    try:
        r = session.post(f"{cfg.assistant_url}/ask", json=body, timeout=ASK_TIMEOUT_S)
    except requests.RequestException as e:
        raise BridgeError(f"Assistant not reachable at {cfg.assistant_url}: {e}") from e
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise BridgeError(f"Assistant returned HTTP {r.status_code}: {detail}")
    data = r.json()
    if data.get("rate_limited"):
        raise BridgeError("The model provider's rate limit stopped this answer; set Status "
                          "back to Pending to retry.")
    if data.get("pending_approval"):
        raise BridgeError("Needs a person's approval (paper trade); open the web chat to "
                          "approve or reject it. Proposed: " + data["pending_approval"]["action"])
    return data["answer"]


# ── One record, one run ───────────────────────────────────────────────────

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def process_record(session: requests.Session, cfg: Config, record: Dict[str, Any]) -> str:
    """Answer one record and write the result back. Returns the new Status."""
    fields = record.get("fields", {})
    question = (fields.get("Question") or "").strip()
    department = fields.get("Department")  # read always; sent only if /ask accepts it
    try:
        if not question:
            raise BridgeError("Empty question")
        answer = ask_assistant(session, cfg, question, department)
        update_record(session, cfg, record["id"], {
            "Answer": answer[:MAX_ANSWER_CHARS], "Status": "Answered", "Answered at": now_iso()})
        return "Answered"
    except BridgeError as e:
        update_record(session, cfg, record["id"], {"Answer": f"Error: {e}"[:MAX_ANSWER_CHARS],
                                                   "Status": "Error"})
        return "Error"


def run_once(session: requests.Session, cfg: Config) -> Dict[str, int]:
    summary = {"Answered": 0, "Error": 0}
    for record in list_pending(session, cfg):
        try:
            status = process_record(session, cfg, record)
        except requests.RequestException as e:  # Airtable write failed; leave it Pending
            print(f"  {record['id']}: could not update Airtable ({e}); will retry next run")
            continue
        summary[status] += 1
        print(f"  {record['id']}: {status}")
    return summary


# ── Table setup ───────────────────────────────────────────────────────────

def create_table(session: requests.Session, cfg: Config) -> bool:
    """Create the Questions table. Needs the schema.bases:write scope."""
    r = session.post(f"{AIRTABLE_API}/meta/bases/{cfg.base_id}/tables", headers=cfg.headers,
                     json={"name": cfg.table, "fields": QUESTIONS_FIELDS}, timeout=30)
    if r.status_code == 200:
        print(f"Created table '{cfg.table}' ({r.json()['id']}).")
        return True
    print(f"Could not create the table (HTTP {r.status_code}): {r.text[:300]}")
    print("Create it by hand with these fields:")
    for f in QUESTIONS_FIELDS:
        choices = f.get("options", {}).get("choices")
        extra = f" (options: {', '.join(c['name'] for c in choices)})" if choices else ""
        print(f"  - {f['name']}: {f['type']}{extra}")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer Pending questions from Airtable.")
    parser.add_argument("--watch", action="store_true", help="keep running, checking every --interval s")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--create-table", action="store_true", help="create the Questions table and exit")
    args = parser.parse_args()

    cfg = Config.from_env()
    session = requests.Session()
    if args.create_table:
        sys.exit(0 if create_table(session, cfg) else 1)

    while True:
        print(f"[{now_iso()}] checking '{cfg.table}' for Pending questions")
        try:
            print("  done:", run_once(session, cfg))
        except requests.RequestException as e:
            print(f"  could not read Airtable: {e}")
            if not args.watch:
                sys.exit(1)
        if not args.watch:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
