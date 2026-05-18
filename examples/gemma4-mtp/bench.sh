#!/usr/bin/env bash
# Sweep F16/Q4 backbone × {baseline, MTP k=1, k=2, k=4} for llama-gemma4-mtp.
#
# Override paths via env vars. The bin defaults to the in-tree build output.
#
#   BB_F16=/path/to/gemma-4-E4B-it-F16.gguf \
#   BB_Q4=/path/to/gemma-4-E4B-it-Q4_K_M.gguf \
#   DR=/path/to/gemma-4-E4B-it-assistant-F16.gguf \
#   ./bench.sh
#
# Optional:
#   BIN=path/to/llama-gemma4-mtp
#   PROMPT="..."        (default: short code prompt)
#   N=128               (predict tokens)
#   KS="1 2 4"          (k values to sweep)

set -e

# Resolve build dir relative to this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BIN="${BIN:-$REPO_ROOT/build/bin/llama-gemma4-mtp}"

BB_F16="${BB_F16:-}"
BB_Q4="${BB_Q4:-}"
DR="${DR:-}"
PROMPT="${PROMPT:-def quicksort(arr):}"
N="${N:-128}"
KS="${KS:-1 2 4}"

if [[ -z "$BB_F16" && -z "$BB_Q4" ]]; then
    echo "error: set BB_F16 and/or BB_Q4 to point at backbone GGUF files" >&2
    exit 1
fi
if [[ -z "$DR" ]]; then
    echo "error: set DR to point at the assistant (drafter) GGUF file" >&2
    exit 1
fi
if [[ ! -x "$BIN" ]]; then
    echo "error: BIN '$BIN' not executable - build llama-gemma4-mtp first" >&2
    exit 1
fi

run() {
    local label="$1"; shift
    echo "=========================================="
    echo "$label"
    echo "=========================================="
    "$BIN" "$@" 2>&1 | tail -25
    echo
}

bench_backbone() {
    local label_prefix="$1"
    local bb="$2"
    [[ -z "$bb" ]] && return 0
    run "$label_prefix baseline (no MTP)" -mb "$bb" --no-mtp -p "$PROMPT" -n "$N"
    for k in $KS; do
        run "$label_prefix MTP k=$k" -mb "$bb" -md "$DR" -p "$PROMPT" -n "$N" -k "$k"
    done
}

bench_backbone "F16" "$BB_F16"
bench_backbone "Q4 " "$BB_Q4"
