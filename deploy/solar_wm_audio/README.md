# SolarWM-Lite H3 Realtime Interaction

| Backend (8 GPUs, StreamRender VAE) | End-to-end generation FPS |
| --- | ---: |
| Standard (without Memory) | ~40.9 |
| Memory | ~32.6 |

## Setup

Follow steps 1–3 of the [SolarWM environment setup](../solar_wm/README.md#3-install-the-python-environment-once),
using [Lite's requirements](requirements.txt) in step 3. Run the commands below
from the repository root.

Place the [H3 base model and Lite Stage 2 SGF checkpoint](../../docs/solar_wm_audio/README.md#download-the-model)
in `$SOLARWM_WEIGHTS`. For the speeds above, also download the
[StreamRender decoder](../solar_wm/README.md#4-download-the-required-model-files).

## Start the web app

Set `BACKEND` to `standard` or `memory`. Memory also needs the Stage 1 audio/video
Memory checkpoint in `$SOLARWM_WEIGHTS/SolarWM-Lite-h3-33B-memory-stage1-158f/`.

```bash
BACKEND=standard
DATA="$SOLARWM_WORKDIR/lite-$BACKEND"
LAUNCH=deploy/solar_wm_audio/launch.sh

# Run once per backend.
bash "$LAUNCH" --backend "$BACKEND" configure --weights "$SOLARWM_WEIGHTS" --output "$DATA"

# Reuse the same configuration on later starts.
bash "$LAUNCH" --backend "$BACKEND" serve --config "$DATA/deployment.json"
```

Open [http://127.0.0.1:8916](http://127.0.0.1:8916). For remote access, forward
both ports: `ssh -N -L 8916:127.0.0.1:8916 -L 8917:127.0.0.1:8917 user@server`.

## Notice

1. Lite significantly reduces first-start compilation time. With an empty compiler
   cache, it took **about 3 minutes** from loading weights to the web app being ready.

2. The live preview is silent. The full MP4 you download after generation includes
   the generated stereo audio.
