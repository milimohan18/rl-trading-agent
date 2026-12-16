#!/usr/bin/env python
"""
CLI interface for the Trading Agent Assistant.

Usage:
    python scripts/ask_cli.py "Why did the model buy on 2025-07-21?"
    python scripts/ask_cli.py --api "What trades were made in August 2025?"
    python scripts/ask_cli.py -i  # Interactive multi-turn chat mode
    python scripts/ask_cli.py --approver "Mili" "Place a paper trade to buy 0.01 BTC-USD"

Modes:
    Default       — calls the agent directly (no server needed)
    --api         — sends the question to a running FastAPI server
    --interactive — interactive multi-turn conversation preserving context
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from typing import Any, Dict, List, Optional

# Add project root to sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Configure stdout/stderr for UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _print_approval_card(proposal: Dict[str, Any]) -> None:
    print(f"\n{'=' * 60}")
    print("  APPROVAL NEEDED")
    print(f"{'=' * 60}")
    print(f"  Action:   {proposal['action']}")
    print(f"  Why:      {proposal['why']}")
    print(f"  Risk:     {proposal['risk']}")
    print("  Evidence:")
    evidence = proposal["evidence"]
    if isinstance(evidence, str):
        print(f"    {evidence}")
    else:
        for item in evidence:
            print(f"    - {item['tool']} {json.dumps(item['input'])}")
            print(f"      -> {json.dumps(item['output'], default=str)[:300]}")
    print(f"{'=' * 60}")


def _ask_yes_no(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:  # no one at the keyboard counts as a rejection
        print()
        return False


def _cli_approver(by: str):
    """Human gate for the CLI: show the card, ask y/n."""
    def approve(proposal: Dict[str, Any]):
        _print_approval_card(proposal)
        approved = _ask_yes_no(f"Approve this paper trade as '{by}'? [y/N]: ")
        print(f"  Decision: {'APPROVED' if approved else 'REJECTED'} by {by} (logged to approvals.log)")
        return approved, by
    return approve


def _ask_direct(
    question: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    approver_name: Optional[str] = None,
    department: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Call the agent directly (no HTTP server required)."""
    from app.agent import ask

    print(f"\n{'-' * 60}")
    print(f"  Question: {question}")
    print(f"{'-' * 60}\n")

    try:
        result = ask(question, conversation_history=conversation_history,
                     approver=_cli_approver(approver_name or getpass.getuser()),
                     department=department)
    except Exception as e:
        print(f"[Error]: {e}")
        return None

    # Print the answer
    print("\nAnswer:\n")
    print(result["answer"])
    if result.get("blocked"):
        print(f"\n  [input guard] blocked: {result['blocked']} (logged to guards.log)")
    if result.get("verification"):
        v = result["verification"]
        print(f"\n  [verifier] {v['status']}, retries: {v['retries']}"
              + (f", unsupported: {v['unsupported']}" if v["unsupported"] else ""))

    # Print tool calls summary
    if result["tool_calls"]:
        print(f"\n{'-' * 60}")
        print(f"  Tool calls made: {len(result['tool_calls'])}")
        print(f"{'-' * 60}")
        for i, tc in enumerate(result["tool_calls"], 1):
            print(f"\n  [{i}] {tc['tool']}")
            print(f"      Input:  {json.dumps(tc['input'], indent=None)}")
            output = tc["output"]
            if isinstance(output, list):
                print(f"      Output: {len(output)} record(s) returned")
            elif isinstance(output, dict) and "error" in output:
                print(f"      Output: Error: {output['error']}")
            else:
                print(f"      Output: {json.dumps(output, indent=None)[:200]}")

    print()
    return result


def _post_json(url: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"[HTTP Error] {e.code}: {e.read().decode('utf-8')}")
    except urllib.error.URLError as e:
        print(f"[Connection error]: {e.reason}")
    return None


def _ask_api(
    question: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    base_url: str = "http://localhost:8000",
    approver_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Send the question to the running FastAPI server."""
    payload: Dict[str, Any] = {"question": question}
    if conversation_history:
        payload["conversation_history"] = conversation_history

    try:
        import requests
    except ImportError:
        # Fall back to urllib if requests is not installed
        import urllib.request
        import urllib.error

        req = urllib.request.Request(
            f"{base_url}/ask",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8")
            print(f"[HTTP Error] {e.code}: {body}")
            return None
        except urllib.error.URLError as e:
            print(f"[Connection error]: {e.reason}")
            print(f"   Is the server running at {base_url}?")
            return None
    else:
        try:
            resp = requests.post(
                f"{base_url}/ask",
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError:
            print(f"[Connection error]: is the server running at {base_url}?")
            return None
        except requests.exceptions.HTTPError as e:
            print(f"[HTTP error]: {e}")
            print(f"   Response: {resp.text}")
            return None

    print(f"\n{'-' * 60}")
    print(f"  Question: {question}")
    print(f"{'-' * 60}\n")
    print("Answer:\n")
    print(data["answer"])

    if data.get("tool_calls"):
        print(f"\n  Tool calls: {len(data['tool_calls'])}")

    proposal = data.get("pending_approval")
    if proposal:  # step 2 of the API gate
        by = approver_name or getpass.getuser()
        _print_approval_card(proposal)
        approved = _ask_yes_no(f"Approve this paper trade as '{by}'? [y/N]: ")
        decision = _post_json(f"{base_url}/approve", {
            "approval_id": proposal["approval_id"], "approve": approved, "approved_by": by})
        if decision:
            print(f"\nPOST /approve -> {decision['decision']}\n{decision['answer']}")
            data["answer"] = decision["answer"]

    print()
    return data


def _run_interactive(use_api: bool = False, base_url: str = "http://localhost:8000",
                     approver_name: Optional[str] = None) -> None:
    """Run an interactive multi-turn chat session with memory."""
    print("\n" + "=" * 60)
    print("  Trading Agent Assistant -- Interactive Chat")
    print(f"  Mode: {'API (' + base_url + ')' if use_api else 'Direct'}")
    print("  Type 'exit', 'quit', or Ctrl+C to stop.")
    print("=" * 60)

    history: List[Dict[str, Any]] = []

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not prompt:
            continue
        if prompt.lower() in ("exit", "quit"):
            print("\nGoodbye!")
            break

        if use_api:
            res = _ask_api(prompt, conversation_history=history, base_url=base_url,
                           approver_name=approver_name)
        else:
            res = _ask_direct(prompt, conversation_history=history, approver_name=approver_name)

        if res and "answer" in res:
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": res["answer"]})


def main() -> None:
    """Parse arguments and dispatch."""
    parser = argparse.ArgumentParser(
        description="Ask the Trading Agent Assistant a question.",
    )
    parser.add_argument(
        "question",
        type=str,
        nargs="?",
        default=None,
        help="The question to ask (wrap in quotes). Omit to enter interactive mode.",
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help="Send the question to a running FastAPI server instead of calling the agent directly.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the FastAPI server (default: http://localhost:8000).",
    )
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Start an interactive multi-turn chat session.",
    )

    parser.add_argument(
        "--approver",
        type=str,
        default=None,
        help="Name written to approvals.log when you approve or reject a trade "
             "(default: your login name).",
    )

    parser.add_argument(
        "--department",
        choices=["HR", "Finance", "Procurement", "Operations"],
        default=None,
        help="Which department is asking (focuses the agent on its tables).",
    )

    args = parser.parse_args()

    if args.interactive or args.question is None:
        _run_interactive(use_api=args.api, base_url=args.url, approver_name=args.approver)
    else:
        if args.api:
            _ask_api(args.question, base_url=args.url, approver_name=args.approver)
        else:
            _ask_direct(args.question, approver_name=args.approver, department=args.department)


if __name__ == "__main__":
    main()
