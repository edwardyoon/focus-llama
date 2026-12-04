#!/usr/bin/env bash
# kv_offload_hole_probe - self-contained run: launch server, probe, tear down.
#
# Run this AFTER stopping the production unit:
#   sudo systemctl stop qwen4-focus
#   ./kv_hole_run.sh
#
# It launches its own throwaway qwen4 :8080 server (on arm, then off arm), runs
# the probe against each, captures the server log, then shuts the server down.
# Nothing is left running. The production unit stays stopped (you restart it).
#
# FOCUS_SPARSE_DEBUG=1 is set inline on the server launch (launch_arm) so the
# holes-mode journal prints - without it "progressive cut completed" / "kv-recut"
# / "seq_rm no-op" / "kv-offload-holes: applied" never appear and the run looks
# like the cut never fired (it may have; the log is just gated off).
#
# Usage:
#   ./kv_hole_run.sh [FILLER_K]
#   FILLER_K default 350 (~21K tokens, crosses --kv-offload-high 20000).
#
# Outputs (all under /tmp/kv_hole_YYYYmmdd_HHMMSS/):
#   on.json / off.json          probe results
#   on_server.log / off_server.log   full llama-server stderr
#   on_journal.log / off_journal.log evict/hole grep of the server log
#   compare.txt                 on-vs-off comparison
#   summary.txt                 the printed report (also echoed to stdout)

set -u

FILLER_K="${1:-350}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE="$HERE/kv_offload_hole_probe.py"
COMPARE="$HERE/kv_hole_compare.py"
LAUNCH="$HERE/kv_hole_launch.sh"
BIN=/home/edwardyoon/focus-llama/build/bin/llama-server
PORT=8080
BASE="http://127.0.0.1:$PORT"
UNIT="${KV_HOLE_UNIT:-qwen4-focus.service}"

STAMP="$(date '+%Y%m%d_%H%M%S')"
OUT="/tmp/kv_hole_$STAMP"
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"

# source the launch line for COMMON + KV_HOLE_EVICT_ON/OFF (sets vars, no exec)
# shellcheck disable=SC1090
source "$LAUNCH"

SERVER_PID=""

log() { echo "$@" | tee -a "$SUMMARY"; }

# tear down whatever server we launched; safe to call multiple times
shutdown_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    log ">> shutting down server pid $SERVER_PID"
    kill "$SERVER_PID" 2>/dev/null
    # give it a moment, then force
    for _ in 1 2 3 4 5; do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
  # wait for the port to be released before the next arm launches - llama-server
  # holds :8080 until the socket fully closes, and a rapid relaunch hits
  # "couldn't bind HTTP server socket". Up to 10s, then give up (the preflight
  # check at the top already caught a stuck port).
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    ss -ltn 2>/dev/null | grep -q ":$PORT " || break
    sleep 1
  done
}
trap shutdown_server EXIT INT TERM

# wait until the server has FINISHED LOADING the model and is listening.
# /health alone is NOT enough: llama-server answers /health 200 while the model
# is still loading, so a probe that fires then gets 503. We require BOTH the
# "model loaded" + "listening on" log lines AND a 200 from /health.
wait_ready() {
  local logf="$1" tries=150
  while [ "$tries" -gt 0 ]; do
    # bail early on a hard failure the server logged
    if grep -aqE "couldn't bind HTTP server socket|GGML_ABORT|error:.*load_model|failed to load" "$logf" 2>/dev/null; then
      return 1
    fi
    # bail early if the server process died
    if [ -n "$SERVER_PID" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      return 1
    fi
    # model load complete + listening
    if grep -aq "model loaded" "$logf" 2>/dev/null \
       && grep -aq "listening on" "$logf" 2>/dev/null \
       && curl -s -m 3 "$BASE/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
    tries=$((tries - 1))
  done
  return 1
}

# launch one arm in the background, logging stderr to $OUT/<arm>_server.log
launch_arm() {
  local arm="$1" evict="$2"
  log ""
  log "=== launching $arm arm ==="
  log "   evict flags: $evict"
  # print the full launch line so the options are visible in the report
  log "   launch line:"
  # shellcheck disable=SC2086
  log "     FOCUS_SPARSE_DEBUG=1 $BIN $COMMON $evict"
  # FOCUS_SPARSE_DEBUG=1 gates the holes-mode journal (SLT_INF_DBG/SLT_WRN_DBG):
  # "progressive cut completed", "kv-recut", "seq_rm no-op", "kv-offload-holes:
  # applied" only print when this is set. Without it the cut may still fire but
  # leaves NO trace in the log, so the run looks like "holes never applied".
  # Set inline (not via inherited env) so the arm always logs holes events.
  # shellcheck disable=SC2086
  FOCUS_SPARSE_DEBUG=1 "$BIN" $COMMON $evict >"$OUT/${arm}_server.log" 2>&1 &
  SERVER_PID=$!
  log "   pid=$SERVER_PID  log=$OUT/${arm}_server.log"
  if ! wait_ready "$OUT/${arm}_server.log"; then
    log "!! server did not become ready - check $OUT/${arm}_server.log"
    tail -20 "$OUT/${arm}_server.log" | tee -a "$SUMMARY"
    # even on failure, capture whatever the server logged into the journal so the
    # run is diagnosable (model-load errors, port-bind failures, etc.)
    grep_arm "$arm"
    shutdown_server
    return 1
  fi
  log "   ready (model loaded + listening)"
  return 0
}

# grep the arm's server log for evict/hole events.
# Requires FOCUS_SPARSE_DEBUG=1 (set inline in launch_arm) or the holes-mode
# journal (progressive cut / kv-recut / seq_rm no-op / kv-offload-holes: applied)
# never prints and this grep finds nothing.
grep_arm() {
  local arm="$1"
  grep -aiE 'progressive cut|kpool gap|holes_applied|evict plan|evict boundary|GGML_ABORT|kv_offload: (gate|watermark|evict)|kv-recut|seq_rm no-op|kv-offload-holes|PUT failed|PUT exception|no eviction planned|wiping sequence|truncate seq_rm failed|SRV_ERR|SRV_WRN' \
    "$OUT/${arm}_server.log" 2>/dev/null | grep -avE 'da_wire|tail=' | tail -60 \
    >"$OUT/${arm}_journal.log"
  log "   evict/hole events ($arm): $(wc -l <"$OUT/${arm}_journal.log") line(s)"
}

log "=== kv_hole_run self-contained ==="
log "filler_k : $FILLER_K"
log "base     : $BASE"
log "outdir   : $OUT"
log "started  : $(date '+%Y-%m-%d %H:%M:%S')"
log "NOTE: production unit ($UNIT) must be STOPPED before this (port $PORT free)."

# preflight: port must be free
if ss -ltnp 2>/dev/null | grep -q ":$PORT "; then
  log "!! port $PORT is still in use by:"
  ss -ltnp 2>/dev/null | grep ":$PORT " | tee -a "$SUMMARY"
  log "   stop the production unit first:  sudo systemctl stop $UNIT"
  exit 1
fi

# ---- ON arm: evict + holes ----
# Repeat the probe N times to catch退化 (ECHO-9. 9. ECHO-9.) and other_codeword
# leakage. Each run gets --run $i so the JSON files do not overwrite each other.
# NOTE: repeating on the SAME server means run 2+ sees the prefix cache and the
# holes already applied from run 1 - the conditions differ from run 1. For
# independent samples, restart the server between runs or erase the slot
# (POST /slots/0?action=erase, requires --slot-save-path).
ON_REPEAT="${KV_HOLE_ON_REPEAT:-1}"
if launch_arm on "$KV_HOLE_EVICT_ON"; then
  for i in $(seq 1 "$ON_REPEAT"); do
    log ""
    log ">>> probe --tag on --filler-k $FILLER_K --run $i"
    python3 "$PROBE" "$BASE" --tag on --filler-k "$FILLER_K" --run "$i" 2>&1 | tee -a "$SUMMARY"
    cp "/tmp/kv_offload_hole_probe_on_r${i}.json" "$OUT/on_r${i}.json" 2>/dev/null
  done
  grep_arm on
  shutdown_server
fi

# ---- OFF arm: baseline, eviction never fires ----
if launch_arm off "$KV_HOLE_EVICT_OFF"; then
  log ""
  log ">>> probe --tag off --filler-k $FILLER_K --run 1"
  python3 "$PROBE" "$BASE" --tag off --filler-k "$FILLER_K" --run 1 2>&1 | tee -a "$SUMMARY"
  cp /tmp/kv_offload_hole_probe_off_r1.json "$OUT/off_r1.json" 2>/dev/null
  grep_arm off
  shutdown_server
fi

# ---- comparison ----
# only compare if BOTH arms actually produced probe output this run; a stale
# /tmp/kv_offload_hole_probe_*_r*.json from a previous run would otherwise be
# reported as if it were this run's result.
log ""
log "=== comparison (on vs off) ==="
if [ -f "$OUT/on_r1.json" ] && [ -f "$OUT/off_r1.json" ]; then
  python3 "$COMPARE" on off --run 1 2>&1 | tee -a "$SUMMARY" | tee "$OUT/compare.txt"
else
  log "!! skipping comparison - on_r1.json/off_r1.json missing (one or both arms failed)"
  log "   on_r1.json : $([ -f "$OUT/on_r1.json" ] && echo present || echo MISSING)"
  log "   off_r1.json: $([ -f "$OUT/off_r1.json" ] && echo present || echo MISSING)"
fi

log ""
log "=== done. server stopped. outputs in $OUT ==="
log "  on_r1.json off_r1.json on_server.log off_server.log on_journal.log off_journal.log compare.txt"