# SolarWM-Lite H3

SolarWM-Lite trains MiniMax-H3 33B to generate camera-conditioned video and stereo audio. Use the [H3 environment](../solar_wm/environments.md) from SolarWM v1 and run the commands below from the repository root. For BID or 4-step AR generation, see the [Lite inference guide](inference.md).

## Download the model

All five EMA LoRA checkpoints are available in [SolarWM-Lite-H3-33B](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B). Choose the checkpoint for your task.

| Stage | Checkpoint directory | Use |
| --- | --- | --- |
| 0.5 · Bidirectional | [`SolarWM-Lite-h3-33B-bid-stage0p5-158f`](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B/tree/main/SolarWM-Lite-h3-33B-bid-stage0p5-158f) | Initialize Stage 1 training and the Stage 2 teacher and critic |
| 0.5 · Bidirectional (CFG) | [`SolarWM-Lite-h3-33B-bid-stage0p5-158f-cfg`](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B/tree/main/SolarWM-Lite-h3-33B-bid-stage0p5-158f-cfg) | **Recommended for BID inference** (`logd4` camera transform) |
| 1 · Teacher forcing | [`SolarWM-Lite-h3-33B-tf-stage1-158f`](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B/tree/main/SolarWM-Lite-h3-33B-tf-stage1-158f) | Initialize Stage 1.5 training |
| 1.5 · Resampling forcing | [`SolarWM-Lite-h3-33B-rf-stage1p5-158f`](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B/tree/main/SolarWM-Lite-h3-33B-rf-stage1p5-158f) | Initialize the Stage 2 student |
| 2 · Self-gradient forcing | [`SolarWM-Lite-h3-33B-sgf-stage2-158f`](https://huggingface.co/junchaoh-cs/SolarWM-Lite-H3-33B/tree/main/SolarWM-Lite-h3-33B-sgf-stage2-158f) | **4-step AR inference** (`linear_d32` camera transform) |

All stages share the [H3 base model](https://huggingface.co/junchaoh-cs/SolarWM-H3-33B/tree/main/SolarWM-h3-33B-base), including the video and audio VAEs. Accept the access terms on Hugging Face and sign in with `hf auth login`. Download the base once, or set `H3_BASE` to your existing copy.

```bash
hf download junchaoh-cs/SolarWM-H3-33B --include 'SolarWM-h3-33B-base/**' --local-dir checkpoints
export H3_BASE="$PWD/checkpoints/SolarWM-h3-33B-base"
```

Set `CKPT` to a directory from the table. This example downloads the BID inference weights.

```bash
CKPT=SolarWM-Lite-h3-33B-bid-stage0p5-158f-cfg
hf download junchaoh-cs/SolarWM-Lite-H3-33B --include "$CKPT/*" --local-dir checkpoints
```

## Download the data

| Source | Contents |
| --- | --- |
| [Hugging Face](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Lite-Data) | H3 recipes with train/test indexes, encoder contracts and silence latents |
| [ModelScope International](https://modelscope.ai/datasets/Junchao-cs/SolarWM-Lite-Data) | Video clips, preencoded H3 WebDataset shards and recipes |
| [ModelScope China](https://modelscope.cn/datasets/junchao2003/SolarWM-Lite-Data) | Domestic mirror for clips, H3 latent shards and recipes |

For camera-conditioned training, download the `solarwm-audio-v1` recipe and its preencoded latents to the same local directory using the Hugging Face and ModelScope CLIs (install with `python -m pip install huggingface_hub modelscope-hub`). The latent shards hold 158-frame clips at 1344 × 768 and 24 fps, with 32 kHz stereo audio. Keep the shard tar files intact. Raw clips are available separately under `clips/`.

```bash
export DATA="$PWD/SolarWM-Lite-Data"
export RECIPE="$DATA/recipes-h3/solarwm-audio-v1"
hf download junchaoh-cs/SolarWM-Lite-Data --repo-type dataset \
  --include 'recipes-h3/solarwm-audio-v1/**' --local-dir "$DATA"

# International mirror
export MODELSCOPE_ENDPOINT=https://www.modelscope.ai
export MS_DATASET=Junchao-cs/SolarWM-Lite-Data
# For the China mirror, use both values below.
# export MODELSCOPE_ENDPOINT=https://www.modelscope.cn
# export MS_DATASET=junchao2003/SolarWM-Lite-Data

modelscope download "$MS_DATASET" --repo-type dataset \
  --include 'latent-wds/**' --local-dir "$DATA"
```

## Training stages

| Stage | Training recipe | Initialize from |
| --- | --- | --- |
| 0.5 · Bidirectional | [Inverse CFG, SP2](../../configs/solar_wm_audio/minimax_h3/stage0p5-inversecfg-158f-audio-lora384-sp2.yaml) | H3 base, fresh LoRA |
| 1 · Teacher forcing | [9-chunk window, SP2](../../configs/solar_wm_audio/minimax_h3/stage1-inversecfg-158f-audio-lora384-sp2.yaml) | Student from Stage 0.5 EMA |
| 1.5 · Resampling forcing | [9-chunk window, SP2](../../configs/solar_wm_audio/minimax_h3/stage1p5-rf-inversecfg-158f-audio-lora384-sp2.yaml) | Student from Stage 1 EMA |
| 2 · Self-gradient forcing | [6-chunk window, 3 sink latents, SP4](../../configs/solar_wm_audio/minimax_h3/stage2-158f-audio-lora384-sp4.yaml) | Student from Stage 1.5 EMA, teacher and critic from Stage 0.5 EMA |
| Optional · Stage 2 long tuning | [2, 4 or 6 rollout segments, SP4](../../configs/solar_wm_audio/minimax_h3/stage2-long-158f-audio-lora384-sp4.yaml) | Student from Stage 2 EMA, teacher from Stage 0.5 EMA, live critic from the Stage 2 training checkpoint (`critic.pt`) |

The example launches Stage 0.5 on one 8-GPU node with the public training index. The recipe directory supplies the indexes and codec metadata. Each index row's `shard` path resolves under `$DATA/latent-wds`.

```bash
CFG=configs/solar_wm_audio/minimax_h3/stage0p5-inversecfg-158f-audio-lora384-sp2.yaml
torchrun --standalone --nproc-per-node=8 -m solar train --config "$CFG" \
  --set model.checkpoint_path="$H3_BASE" \
  --set data.index_root="$RECIPE" \
  --set data.transport.root="$DATA/latent-wds" \
  --set data.train_index=index.train.jsonl.gz \
  --set data.silence_latents_path="$RECIPE/silence/h3-silence-158f.safetensors" \
  --set data.encoder_contract_path="$RECIPE/encoder-contract.json" \
  --set distributed.world_size=8 --set train.global_batch_size=4
```

For each later stage, select its YAML and point `checkpoint.initialization.student.path` to the preceding EMA checkpoint directory. Stage 2 also takes `checkpoint.initialization.teacher.path` and `checkpoint.initialization.critic.path`. On the same 8-GPU node, use global batch 4 for SP2 or 2 for SP4.

All training recipes in the table use the `linear_d32` camera transform.

## Event and Memory training

Both variants train a new adapter on top of a frozen Stage 1 adapter. Use the matching data recipe below with the [preencoded H3 latents](#download-the-data).

| Adapter | Training code | Training config | Data recipe and split indexes |
| --- | --- | --- | --- |
| Event | [Event conditioning](../../solar/backends/minimax_h3/event_modules.py) · [Stage 1 training](../../solar/backends/minimax_h3/stage1_audio.py) | [Event YAML](../../configs/solar_wm_audio/minimax_h3/event-stage1-inversecfg-158f-audio-lora384-sp2.yaml) | [`solarwm-audio-event-v1`](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Lite-Data/tree/main/recipes-h3/solarwm-audio-event-v1) |
| Memory | [Stage 1 memory training](../../solar/backends/minimax_h3/stage1_memory.py) | [Memory YAML](../../configs/solar_wm_audio/minimax_h3/memory-stage1-inversecfg-158f-audio-lora384-sp2.yaml) | [`solarwm-audio-memory-v1`](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Lite-Data/tree/main/recipes-h3/solarwm-audio-memory-v1) |
