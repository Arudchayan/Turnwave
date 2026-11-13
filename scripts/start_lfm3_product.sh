#!/bin/bash
# Start the local LFM3-Omni-2B voice server for Turnwave.
# Product path: 1280-token default context, q8 KV, FlashAttention, one slot,
# and projector offload disabled for the measured 4 GB configuration.
# 1280 is the 4 GB default for both the direct and JARVIS paths; 1536 is the
# validated direct-audio context and can be selected explicitly. 1024 is
# debug-only and must not ship (higher measured peak, stopped at 19/20).
set -euo pipefail
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)"
cd "$ROOT"
export LOCALVOICE_LFM3_VARIANT="${LOCALVOICE_LFM3_VARIANT:-standard}"
export LOCALVOICE_LFM3_PORT="${LOCALVOICE_LFM3_PORT:-8090}"
export NGL=99
export LOCALVOICE_CONTEXT_SIZE="${LOCALVOICE_CONTEXT_SIZE:-${CTX:-1280}}"
export LOCALVOICE_PARALLEL=1
export LOCALVOICE_FLASH_ATTN=on
export LOCALVOICE_KV_TYPE=q8_0
export LOCALVOICE_TEMP=0
# The measured 4 GB profile keeps the multimodal projector in system memory.
# Without this, the model and projector can exceed the 4 GB card.
export MMOFFLOAD=0
exec bash src/server_lfm3_wsl.sh
