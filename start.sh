#!/usr/bin/env bash
set -e
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
cd "$root/../ComfyUI"
exec "$root/.venv/bin/python" main.py \
    --base-directory "$root" --listen 127.0.0.1 --port "${COMFY_PORT:-8188}" \
    --disable-dynamic-vram --disable-all-custom-nodes --offline "$@"
