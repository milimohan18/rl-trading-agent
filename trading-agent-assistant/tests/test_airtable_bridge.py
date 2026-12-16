"""Airtable bridge with a fake HTTP session: no network, no real Airtable or assistant."""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import patch

import pytest
import requests

import airtable_bridge as bridge

CFG = bridge.Config(token="test-token", base_id="appTEST", assistant_url="http://assistant")


class FakeResponse:
    def __init__(self, status: int = 200, body: Any = None):
        self.status_code, self._body = status, body or {}
        self.text = str(self._body)

    def json(self) -> Any:
        return self._body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Serves Airtable pages and assistant answers; records every write."""

    def __init__(self, pages: List[Dict[str, Any]], ask=None):
        self.pages, self.ask, self.patches, self.asked, self.get_params = pages, ask, {}, [], []

    def get(self, url, headers=None, params=None, timeout=None):
        self.get_params.append(dict(params))
        return FakeResponse(body=self.pages[len(self.get_params) - 1])

    def post(self, url, json=None, timeout=None, headers=None):
        self.asked.append(json)
        return self.ask(json)

    def patch(self, url, headers=None, json=None, timeout=None):
        self.patches[url.rsplit("/", 1)[1]] = json["fields"]
        return FakeResponse()


def rec(rid: str, question: str, department: str = "Finance") -> Dict[str, Any]:
    return {"id": rid, "fields": {"Question": question, "Department": department, "Status": "Pending"}}


@pytest.fixture(autouse=True)
def no_sleep():
    with patch.object(bridge.time, "sleep"):
        yield


def test_success_writes_answer_status_and_time_and_sends_department():
    s = FakeSession([{"records": [rec("rec1", "How many invoices are overdue?")]}],
                    ask=lambda body: FakeResponse(body={"answer": "14 invoices are overdue."}))
    assert bridge.run_once(s, CFG) == {"Answered": 1, "Error": 0}
    assert s.asked == [{"question": "How many invoices are overdue?", "department": "Finance"}]
    written = s.patches["rec1"]
    assert written["Status"] == "Answered" and written["Answer"] == "14 invoices are overdue."
    assert written["Answered at"].endswith("+00:00")
    assert s.get_params[0]["filterByFormula"] == "{Status} = 'Pending'"


def test_assistant_error_marks_error_and_continues_with_next_record():
    answers = iter([FakeResponse(500, {"detail": "Agent error: boom"}),
                    FakeResponse(body={"answer": "ok"})])
    s = FakeSession([{"records": [rec("bad", "Q1"), rec("good", "Q2", "HR")]}],
                    ask=lambda body: next(answers))
    assert bridge.run_once(s, CFG) == {"Answered": 1, "Error": 1}
    assert s.patches["bad"] == {"Answer": "Error: Assistant returned HTTP 500: Agent error: boom",
                                "Status": "Error"}
    assert s.patches["good"]["Status"] == "Answered"


def test_unreachable_assistant_is_flagged_with_the_reason():
    def down(body):
        raise requests.ConnectionError("connection refused")
    s = FakeSession([{"records": [rec("rec1", "Q")]}], ask=down)
    bridge.run_once(s, CFG)
    assert s.patches["rec1"]["Status"] == "Error"
    assert "not reachable at http://assistant" in s.patches["rec1"]["Answer"]


def test_empty_question_is_error_without_calling_the_assistant():
    s = FakeSession([{"records": [rec("rec1", "   ")]}], ask=None)
    assert bridge.run_once(s, CFG) == {"Answered": 0, "Error": 1}
    assert s.asked == []
    assert s.patches["rec1"] == {"Answer": "Error: Empty question", "Status": "Error"}


def test_pagination_follows_offset_until_the_last_page():
    pages = [{"records": [rec("r1", "Q1")], "offset": "page2"},
             {"records": [rec("r2", "Q2")], "offset": "page3"},
             {"records": [rec("r3", "Q3")]}]
    s = FakeSession(pages, ask=lambda body: FakeResponse(body={"answer": "a"}))
    assert bridge.run_once(s, CFG) == {"Answered": 3, "Error": 0}
    assert [p.get("offset") for p in s.get_params] == [None, "page2", "page3"]
    assert set(s.patches) == {"r1", "r2", "r3"}


def test_unknown_department_is_stored_but_not_sent():
    s = FakeSession([{"records": [rec("rec1", "Q", department="Marketing")]}],
                    ask=lambda body: FakeResponse(body={"answer": "a"}))
    bridge.run_once(s, CFG)
    assert s.asked == [{"question": "Q"}]


def test_base_id_can_be_given_as_a_pasted_url():
    url = "https://airtable.com/appAbCdEf12345678/tblAbCdEf12345678/viwAbCdEf12345678?blocks=hide"
    assert bridge.base_id_from(url) == "appAbCdEf12345678"
    assert bridge.base_id_from("appAbCdEf12345678") == "appAbCdEf12345678"


def test_rate_limited_answer_is_flagged_not_answered():
    s = FakeSession([{"records": [rec("rec1", "Q")]}],
                    ask=lambda body: FakeResponse(body={"answer": "try again", "rate_limited": True}))
    assert bridge.run_once(s, CFG) == {"Answered": 0, "Error": 1}
    assert "rate limit" in s.patches["rec1"]["Answer"]
