# Standards cards: ROUGH NOTES (not the final cards)

The final `standards_cards.md` is written separately, in my own words. These are pointers only.
Template: course repo, `Week 6/Day 21 - Student Downloads/Day 21 - Standards Card TEMPLATE.docx`
(fields: standard · publisher+year · what for · cert/framework/law · 3 requirements · 1 control in MY project · pass today? · source URL + date).

---

## NIST AI RMF 1.0

- **Publisher / year:** NIST (US Dept of Commerce), Jan 2023. Doc id NIST AI 100-1.
- **Type:** voluntary framework. Not a certification, not a law.
- **Source (publisher):**
  - https://www.nist.gov/itl/ai-risk-management-framework (checked 2026-12-05, loads)
  - PDF: https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf (nist.gov domain, loads)
- **4 functions:** GOVERN · MAP · MEASURE · MANAGE.

**1. MEASURE: test and track how the system performs and fails**
- `trading-agent-assistant/eval.py` + `golden_tasks.json`: golden 5, regression 27, red-team 3.
- `evidence/s20/golden.txt`: before 4/5 → after 5/5.
- `app/agent.py` `verify_answer`: checks numbers vs tool data on every answer.
- `evidence/s20/trace_link.txt`: LangSmith trace.

**2. MANAGE: act on risks; humans can step in or stop actions**
- Human gate on `place_paper_trade`: `app/agent.py` (`GATED_TOOLS`, `_handle_tool_call`); `POST /approve` in `app/main.py`.
- `approvals.log`; proof in `evidence/s20/gate_proof.txt`.
- F1–F6 fixed, each with a regression test: `evidence/EVIDENCE_REPORT.md`.

**3. MAP: know the context, the data and what could go wrong**
- `evidence/s21/governance_map.md`: data, who reads it, retention, controls.
- `evidence/s20/capability_map.md`.
- "What still fails" list in `EVIDENCE_REPORT.md`.

**(GOVERN, maybe)**
- Policies, roles, accountability. Weak: solo project, no written AI policy, web approvals have no identity ("web user (no login)").

**Pass today?**
- Partly: MEASURE and MANAGE are strong for a demo.
- GOVERN is thin (no policy or roles doc). MAP has no impact assessment beyond the governance map.

**Likely fail + smallest fix**
- GOVERN: no named owner or policy → 1-page `POLICY.md` (owner, allowed use, "not financial advice", incident contact).

---

## ISO/IEC 42001

- **Publisher / year:** ISO + IEC (joint committee ISO/IEC JTC 1/SC 42), 2023 → "ISO/IEC 42001:2023".
- **Type:** management system standard. An organisation CAN be certified against it. It's about the org's AI management system (policy, roles, risk, controls, improvement), not one app.
- **Source (publisher):** https://www.iso.org/standard/81230.html
  - iso.org blocks automated fetches (403 bot check), so open it in a browser yourself to confirm the title and access date.
  - Standard text is paid; use the iso.org summary page.
- **Structure to mention:** clauses 4–10 (context, leadership, planning incl. AI risk assessment + impact assessment, support, operation, performance evaluation, improvement) + Annex A controls.
  - Check exact Annex A numbering yourself before quoting it.

**1. Risk assessment + AI system impact assessment (planning clause 6; Annex A "assessing impacts")**
- `evidence/s21/governance_map.md` (data + risks + controls).
- `PRESENTATION.md` slide 7 (risks, one control each).
- `evidence/EVIDENCE_REPORT.md` (failures found).

**2. Operation / life-cycle controls incl. event logs (clause 8; Annex A "AI system life cycle")**
- `approvals.log`, `guards.log` (JSON lines).
- LangSmith traces (`app/tracing.py`).
- New redaction gate `app/redact.py` (no keys/emails in logs/traces).
- Tests: `tests/test_regression.py`, `tests/test_redaction.py`.

**3. Performance evaluation + continual improvement (clauses 9–10)**
- `eval.py` before/after table; F1–F6 found → fixed → regression test each.
- `evidence/s20/eval_before.json` vs `eval_after.json`.

**(also: data for AI systems / third-party suppliers in Annex A)**
- Groq and LangSmith are third parties receiving data (governance map rows 4–5).
- No supplier review done, and retention not verified.

**Pass today?**
- No for certification: no org, no AI policy, no roles, no management review, no internal audit.
- Partly at the project level: risk list, logs, eval and fixes exist.

**Likely fail + smallest fix**
- AI policy + roles missing → `POLICY.md` (owner, purpose, not financial advice, who approves trades, review date).
- Third-party data: question sent to Groq unredacted, retention unknown → note Groq/LangSmith retention in the governance map (from their policy pages), and mask the question before the model call (needs an `app/agent.py` change, later).

---

## Possible answers for "which TWO requirements would my project fail today"

1. **Governance / AI policy and roles** (NIST GOVERN; ISO 42001 leadership + policy).
   - Fix: a 1-page `POLICY.md`, plus a login on web approvals so "by" is a real person.
2. **Third-party data handling** (ISO 42001 Annex A suppliers/data; NIST MAP).
   - The question goes to Groq unmasked and retention isn't checked.
   - Fix: apply `app/redact.py` to the question before the model call; write the Groq/LangSmith retention into the governance map.

## Third card (optional), from the template list

- OWASP Top 10 for LLM Applications fits best:
  - prompt injection → `app/guards.py` (F3, red-team R1);
  - excessive agency → human gate (F4);
  - sensitive info disclosure → `app/redact.py` + R3.
- Official site: owasp.org (check the current list version yourself).
