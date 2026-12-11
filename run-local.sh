#!/bin/sh
# Run the bare-metal engine + Bun gateway together for local use.
#
#   ./run-local.sh
#
# The engine loads weights (slow, ~1-2 min) and keeps them resident; the gateway
# auto-connects once the socket appears. Ctrl-C stops both. Environment:
#   QWEN4_CORE, QWEN4_TOKENIZER, QWEN4_ENGINE_SOCKET, QWEN4_THREADS,
#   QWEN4_ENGINE_LOG, QWEN4_PORT, QWEN4_DEBUG (default 1)
set -eu

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

CORE=${QWEN4_CORE:-$HOME/qwen4/qwen4_core.q4e}
TOK=${QWEN4_TOKENIZER:-$HOME/qwen4/tokenizer.json}
SOCK=${QWEN4_ENGINE_SOCKET:-/tmp/engine.sock}
THREADS=${QWEN4_THREADS:-6}
LOG=${QWEN4_ENGINE_LOG:-/tmp/qwen4-engine.log}

[ -x ./bin/qwen4_serve ] || { echo "missing ./bin/qwen4_serve (run: make bin/qwen4_serve)" >&2; exit 1; }
[ -f "$CORE" ] || { echo "missing core artifact: $CORE (set QWEN4_CORE=...)" >&2; exit 1; }
[ -f build/tokenizer.bin ] || { echo "missing build/tokenizer.bin (run: make tokenizer-bin)" >&2; exit 1; }

rm -f "$SOCK"
echo "starting engine (log: $LOG)"
./bin/qwen4_serve --serve-uds "$CORE" build/tokenizer.bin "$THREADS" "$SOCK" --allow-swap >"$LOG" 2>&1 &
ENGINE_PID=$!

cleanup() { kill "$ENGINE_PID" 2>/dev/null || true; wait "$ENGINE_PID" 2>/dev/null || true; }
trap cleanup INT TERM EXIT

i=0
while [ ! -S "$SOCK" ]; do
  if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
    echo "engine exited during startup:" >&2
    tail -20 "$LOG" >&2
    exit 1
  fi
  i=$((i + 1))
  if [ "$i" -gt 300 ]; then
    echo "engine did not become ready in 300s:" >&2
    tail -20 "$LOG" >&2
    exit 1
  fi
  sleep 1
done

grep -E "arena: ctx=|READY" "$LOG" || true

echo "starting gateway on http://127.0.0.1:${QWEN4_PORT:-8000}  (Ctrl-C stops both)"
cd harness
QWEN4_TOKENIZER="$TOK" QWEN4_DEBUG="${QWEN4_DEBUG:-1}" bun run start
