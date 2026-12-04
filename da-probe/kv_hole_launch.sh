#!/usr/bin/env bash
# qwen4 :8080 launch lines for the kv-hole probe.
#
# The CURRENT production unit (qwen4-focus.service) runs with
#   --kv-offload-threshold 92000 --kv-offload-high 120000 --da-tail-keep 40960
# which the 18-22K probe prompt NEVER crosses, so no evict/hole fires.
#
# For the probe you need the evict watermark LOW. Two variants below:
#   ON  arm : threshold/high low enough that the probe prompt evicts + punches holes
#   OFF arm : threshold set very high so eviction never fires (true baseline)
#
# 3GB VRAM headroom means you cannot run both at once on the same GPU: stop the
# production unit, run one variant, probe it, then switch. The probe's --tag is
# just a label; the REAL on/off distinction is which server config you launched.
#
# IMPORTANT: this is a TEST instance. Do not run it as the production unit.
# Start it manually (foreground or a throwaway unit), probe, then tear down.

set -u

MODEL=/home/edwardyoon/my_model/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
MMPROJ=/home/edwardyoon/my_model/qwen4/mmproj-BF16.gguf
SCAFFOLD=/home/edwardyoon/da-scaffold.txt

# Common flags (everything except the evict watermark, which differs per arm).
COMMON="\
-m $MODEL \
--mmproj $MMPROJ --mmproj-device CUDA1 --device CUDA0 \
--alias qwen4 -ot per_layer_token_embd=CPU -ngl 99 -b 1024 -ub 1024 -c 500000 \
--host 0.0.0.0 --port 8080 --numa numactl --jinja --cont-batching --timeout 600 \
--parallel 1 --flash-attn on --cache-reuse 128 --cache-type-k q5_0 --cache-type-v q5_0 \
--no-webui --metrics --no-context-shift \
--da-auto --da-scaffold-file $SCAFFOLD --kv-unified --da-min-ctx 2048 --da-chunk-tokens 4096 \
--fm-offload --kv-offload-holes --kv-cache-size 194960 --kv-retain-tokens 2048 \
--sparse-gate-threshold 80 --focus-memory-host http://127.0.0.1:3900 \
--focus-memory-token focus-memory-local \
--sigma-strip on --sigma-strip-threshold 0.75 --sigma-strip-target 0.17 \
--sigma-strip-min-keep-tokens 30960 --sigma-strip-keep-recent 3 \
--sigma-sum llm --sigma-sum-timeout-ms 300000 \
--spec-type draft-mtp-adaptive --spec-draft-sampling probabilistic --spec-draft-n-max 10 \
--spec-draft-ngl all --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 \
--cache-ram 22000 --temperature 0.9 --top-k 30 --top-p 0.90 --min-p 0.0 \
--presence_penalty 0.0 --repeat-penalty 1.0 --repeat-last-n 64 --reasoning on --no-reasoning-preserve"

# Evict flags per arm. Sourced by kv_hole_run.sh for the self-launch; also
# usable standalone (execs the server in the foreground).
#
# ON : threshold 12000 / high 20000 - the probe (~21.7K tokens) crosses high,
#      so the server evicts the middle turn and punches holes. tail-keep 8192
#      keeps the late chunk (turn 2) resident.
# OFF: high 30000 (> the ~21.7K probe, so resident stays below high = idle, no
#      eviction) and threshold 25000 (so threshold + 16384 headroom = 41384
#      stays under the 194960 cache buffer - 999999 made the server refuse to
#      start: "buffer < threshold + headroom"). This is the true no-evict
#      baseline; off vs off2 is the noise floor.
KV_HOLE_EVICT_ON="--kv-offload-threshold 12000 --kv-offload-high 20000 --da-tail-keep 8192"
KV_HOLE_EVICT_OFF="--kv-offload-threshold 25000 --kv-offload-high 30000 --da-tail-keep 40960"

# Standalone use: exec the server for the given arm. Sourced use: just sets the
# COMMON / KV_HOLE_EVICT_* variables above and returns.
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  ARM="${1:-on}"
  case "$ARM" in
    on)  EVICT="$KV_HOLE_EVICT_ON" ;;
    off) EVICT="$KV_HOLE_EVICT_OFF" ;;
    *) echo "usage: $0 on|off" >&2; exit 1 ;;
  esac
  echo "=== qwen4 :8080 launch ARM=$ARM ==="
  echo "evict flags: $EVICT"
  echo
  # shellcheck disable=SC2086
  exec /home/edwardyoon/focus-llama/build/bin/llama-server $COMMON $EVICT
fi