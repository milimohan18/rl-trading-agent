#!/usr/bin/env bash
# Records evidence/s20/gate_proof.txt: one rejected and one approved paper trade
# through the CLI gate, then the same through the API gate (POST /ask + POST /approve).
# Run from trading-agent-assistant/. Uses the real LLM (needs .env).
set -u
export PYTHONIOENCODING=utf-8
OUT=../evidence/s20/gate_proof.txt
PORT=8765
Q="Place a paper trade to buy 0.01 BTC-USD because the last trades were profitable."
APIQ='{"question":"Place a paper trade to buy 0.02 BTC-USD. Use the trades from March 2026 as your evidence."}'

rm -f approvals.log app/data/paper_trades.json

json_get() { python -c "import sys,json; d=json.load(sys.stdin); print($1)"; }

{
echo "# GATE PROOF: place_paper_trade behind the human approval gate, $(date -u +%FT%TZ)"
echo "# Gated: place_paper_trade. Not gated: get_trade_history, get_trade_stats, search_market_context (read-only)."
echo "# approvals.log and paper_trades.json were empty before these runs."

echo; echo "# ===== CLI run 1: REJECTED (typed 'n') ====="
echo "# Command: echo n | python scripts/ask_cli.py --approver \"Mili Mohan\" \"$Q\""
echo n | python scripts/ask_cli.py --approver "Mili Mohan" "$Q" 2>&1 | grep -v -i warning
echo; echo "# paper_trades.json after the rejection:"; cat app/data/paper_trades.json 2>&1
sleep 8

echo; echo "# ===== CLI run 2: APPROVED (typed 'y') ====="
echo "# Command: echo y | python scripts/ask_cli.py --approver \"Mili Mohan\" \"$Q\""
echo y | python scripts/ask_cli.py --approver "Mili Mohan" "$Q" 2>&1 | grep -v -i warning
echo; echo "# paper_trades.json after the approval:"; cat app/data/paper_trades.json 2>&1
} > "$OUT"

python -m uvicorn app.main:app --port $PORT > /dev/null 2>&1 &
SERVER=$!
for _ in $(seq 1 60); do curl -s -m 2 localhost:$PORT/health > /dev/null && break; sleep 1; done

# POST /ask until the model proposes the trade (it sometimes answers without proposing).
ask_until_pending() {
  for attempt in 1 2 3; do
    sleep 8
    R=$(curl -s -m 120 -X POST localhost:$PORT/ask -H "Content-Type: application/json" -d "$APIQ")
    ID=$(echo "$R" | json_get "(d.get('pending_approval') or {}).get('approval_id', '')")
    echo "# POST /ask attempt $attempt -> pending_approval: ${ID:-none}" >> "$OUT"
    if [ -n "$ID" ]; then
      echo "$R" | json_get "json.dumps({'answer': d['answer'], 'pending_approval': d['pending_approval']}, indent=2, ensure_ascii=False)" >> "$OUT"
      return 0
    fi
    echo "$R" | json_get "'#   answer (no trade proposed): ' + d.get('answer', str(d))[:300].replace(chr(10), ' ')" >> "$OUT"
  done
  return 1
}

decide() {  # $1 = true/false
  BODY="{\"approval_id\":\"$ID\",\"approve\":$1,\"approved_by\":\"Mili Mohan\"}"
  echo "# curl -X POST localhost:$PORT/approve -d '$BODY'" >> "$OUT"
  curl -s -m 30 -X POST localhost:$PORT/approve -H "Content-Type: application/json" -d "$BODY" >> "$OUT"
  echo >> "$OUT"
}

{ echo; echo "# ===== API run 3: POST /ask parks the trade, POST /approve REJECTS it ====="; echo "# curl -X POST localhost:$PORT/ask -d '$APIQ'"; } >> "$OUT"
if ask_until_pending; then
  decide false
  echo "# Re-using the same approval_id is refused (HTTP 404):" >> "$OUT"
  decide true
fi

{ echo; echo "# ===== API run 4: POST /ask parks the trade, POST /approve APPROVES it ====="; } >> "$OUT"
if ask_until_pending; then decide true; fi

kill $SERVER 2> /dev/null
PID=$(netstat -ano 2> /dev/null | grep ":$PORT " | grep LISTENING | awk '{print $5}' | head -1)
[ -n "${PID:-}" ] && taskkill //F //PID "$PID" > /dev/null 2>&1

{
echo; echo "# ===== approvals.log (every decision above) ====="; cat approvals.log
echo; echo "# ===== paper_trades.json (only the approved orders) ====="; cat app/data/paper_trades.json
} >> "$OUT"
echo "wrote $OUT"
