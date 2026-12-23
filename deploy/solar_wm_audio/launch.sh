#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
backend=standard
if [[ "${1:-}" == --backend ]]; then
  backend="${2:?choose standard or memory}"
  shift 2
fi
case "$backend" in standard|memory) ;; *) exit 2 ;; esac
export PYTHON="${SOLARWM_PYTHON:-${PYTHON:-python}}"
case "${1:-}" in
  configure|prepare|check|serve|smoke)
    exec "$PYTHON" -B -m deploy.solar_wm_audio.web.deployment --backend "$backend" "$@" ;;
esac
if [[ "$backend" == memory ]]; then exec bash deploy/solar_wm_audio/launch_memory.sh "$@"; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
cache="${LITE_CACHE:-$PWD/.lite-cache}"
mkdir -p "$cache"
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export CUDA_CACHE_PATH="$cache/cuda" FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="$cache/flash"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node=8 \
  --module deploy.solar_wm_audio.backends.standard "$@"
