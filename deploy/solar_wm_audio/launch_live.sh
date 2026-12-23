#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
cache="${LITE_CACHE:-$PWD/.lite-live-cache}"
mkdir -p "$cache"
export GLOO_SOCKET_IFNAME=lo
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export CUDA_CACHE_PATH="$cache/cuda" FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="$cache/flash"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --max-restarts=0 --nproc_per_node=8 \
  --module deploy.solar_wm_audio.web.live "$@"
