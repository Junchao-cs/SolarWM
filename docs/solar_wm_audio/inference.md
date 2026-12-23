# SolarWM-Lite H3 inference

Both modes generate video and stereo audio at 24 fps. Use the [H3 environment](../solar_wm/environments.md) and follow [Download the model](README.md#download-the-model) to set `H3_BASE`. Run from the repository root.

| Mode | Input and sampling | EMA checkpoint | Camera | Launch config |
| --- | --- | --- | --- | --- |
| **Bidirectional (BID)** | Preencoded 158-frame clip, 30 steps | [Stage 0.5 CFG · step 4000](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B/tree/main/SolarWM-Lite-h3-33B-bid-stage0p5-158f-cfg) | `logd4` | [2 GPUs, SP2](../../configs/solar_wm_audio/minimax_h3/infer-stage0p5-158f-audio.yaml) |
| **4-step autoregressive (AR)** | First frame, caption and camera trajectory. Generates to source length with 4 steps per chunk | [Stage 2 SGF · step 3400](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B/tree/main/SolarWM-Lite-h3-33B-sgf-stage2-158f) | `linear_d32` | [4 GPUs, SP4](../../configs/solar_wm_audio/minimax_h3/infer-stage2-source-length-audio-sp4.yaml) |

<details>
<summary>Run BID on one preencoded clip</summary>

Follow the [Lite data setup](README.md#download-the-data) to set `DATA` and `RECIPE` and download the test index and latent shards.

```bash
BID=SolarWM-Lite-h3-33B-bid-stage0p5-158f-cfg
hf download junchaoh-cs/SolarWM-Lite-H3-33B --include "$BID/*" --local-dir checkpoints
torchrun --standalone --nproc-per-node=2 -m solar infer \
  --config configs/solar_wm_audio/minimax_h3/infer-stage0p5-158f-audio.yaml \
  --set model.checkpoint_path="$H3_BASE" \
  --set data.index_root="$RECIPE" --set data.transport.root="$DATA/latent-wds" \
  --set data.encoder_contract_path="$RECIPE/encoder-contract.json" \
  --set data.silence_latents_path="$RECIPE/silence/h3-silence-158f.safetensors"
```

</details>

<details>
<summary>Run 4-step AR on one camera trajectory</summary>

Follow the [standalone test set setup](../solar_wm/data-access.md#standalone-test-set) to set `SOLAR_TEST_ROOT`. Select one complete raw test-index row for the inference plan.

```bash
AR=SolarWM-Lite-h3-33B-sgf-stage2-158f
hf download junchaoh-cs/SolarWM-Lite-H3-33B --include "$AR/*" --local-dir checkpoints
mkdir -p outputs/lite-ar
python - "$SOLAR_TEST_ROOT/indexes/all.jsonl.gz" <<'PY' > outputs/lite-ar/plan.json
import gzip, json, sys
with gzip.open(sys.argv[1], "rt") as rows:
    print(json.dumps([json.loads(next(rows))]))
PY
torchrun --standalone --nproc-per-node=4 -m solar infer \
  --config configs/solar_wm_audio/minimax_h3/infer-stage2-source-length-audio-sp4.yaml \
  --set model.checkpoint_path="$H3_BASE" --set checkpoint.resume_from="checkpoints/$AR" \
  --set checkpoint.weight_source=ema --set inference.expected_step=3400 \
  --set inference.dataset_root="$SOLAR_TEST_ROOT" --set inference.plan=outputs/lite-ar/plan.json \
  --set inference.work_dir=outputs/lite-ar/conditions --set runtime.output_dir=outputs/lite-ar
```

</details>
