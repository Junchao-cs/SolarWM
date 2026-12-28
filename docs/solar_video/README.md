# solar_video training

Train a MiniMax-H3 LoRA on variable-length video and stereo audio without camera
inputs. The [seven MiniMax-H3 recipes](../../configs/solar_video_audio/minimax_h3/) use preencoded
WebDataset samples. They share the Solar CLI, run manifests and output layout.
The backend accepts training runs only.

## Choose a recipe

Start with Stage 0.5. Choose one Stage 1 recipe that matches its guidance method.
For Stage 1.5, initialize from the Stage 1 diffusion forcing run with inverse
classifier-free guidance (CFG). SP is the number of sequence-parallel ranks per pack.

| Stage | Method | Guidance | SP |
| --- | --- | --- | --- |
| 0.5 | [Bidirectional flow matching](../../configs/solar_video_audio/minimax_h3/stage0p5-varlen-cfg-audio-lora384-sp2.yaml) | Frozen CFG adapter | 2 |
| 0.5 | [Bidirectional flow matching](../../configs/solar_video_audio/minimax_h3/stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml) | Inverse CFG | 2 |
| 1 | [Diffusion forcing](../../configs/solar_video_audio/minimax_h3/stage1-varlen-df-cfg-audio-lora384-sp2.yaml) | Frozen CFG adapter | 2 |
| 1 | [Diffusion forcing](../../configs/solar_video_audio/minimax_h3/stage1-varlen-df-inversecfg-audio-lora384-sp2.yaml) | Inverse CFG | 2 |
| 1 | [Single-chunk teacher forcing](../../configs/solar_video_audio/minimax_h3/stage1-varlen-sctf-inversecfg-audio-lora384-sp1.yaml) | Inverse CFG | 1 |
| 1 | [Parallel teacher forcing](../../configs/solar_video_audio/minimax_h3/stage1-varlen-ptf-inversecfg-audio-lora384-sp4.yaml) | Inverse CFG | 4 |
| 1.5 | [Resampling forcing with diffusion forcing](../../configs/solar_video_audio/minimax_h3/stage1p5-varlen-rf-df-inversecfg-audio-lora384-sp2.yaml) | Inverse CFG | 2 |

## Install and check the configuration

Use Python 3.10–3.12 in a dedicated environment. Install a CUDA build of
PyTorch compatible with your GPU and driver before installing the training extra.
The extra uses the H3 implementation in Diffusers. The base package alone
supports configuration and index inspection on CPU.

```bash
python -m pip install -e '.[solar_video]'
recipe=configs/solar_video_audio/minimax_h3/stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml
python -m solar config resolve --config "$recipe"
```

## Prepare inputs

All paths in the examples are relative to the launch directory. Supply your own
inputs or override each relevant field with `--set key=value`.

- Set `model.checkpoint_path` to a local Diffusers model directory with a
  `transformer` subdirectory. The loader checks the backbone keys and LoRA
  target counts. For CFG recipes, provide a frozen adapter in safetensors
  format at `model.training_assistant.path`.
- Set `data.transport.root` to the shard directory and `data.index_root` to the
  directory containing the train and test JSONL indexes. Relative shard names
  are resolved under the shard directory. The indexes may use gzip compression.
  Each row identifies a sample by `sample_id`, `shard` and `key`. Include
  `encoded_latents`, `audio_steps` and `prompt_tokens` for accurate packing estimates.
- Point `data.encoder_contract_path` at the JSON geometry metadata and
  `data.silence_latents_path` at a safetensors file containing stereo silence
  latents of shape `[2, 32, 263]`. The Stage 0.5 inverse CFG recipe also reads
  `train.inverse_cfg.uncond_cache_path` for the empty prompt embeddings.
- For each key, store a safetensors payload in the tar shard. Include
  `prompt_embeds`, `text_token_tags`, `anchor_latents` and `target_latents`.
  The Stage 0.5 recipes mix image and text conditioning, so include
  `t2va_embeds` and `t2va_tags` for the text-only prompt. Include
  `audio_latents` of shape `[2, 32, A]` for samples with audio, where
  `A` follows the clip duration. Set `has_audio` to false for silent samples.

The target shape is `[24, T, 48, 84]`. A clip of `17n + 5` frames has
`T = 5n + 2` video latents. Stage 0.5 permits `T >= 2`. The causal stages
require `T >= 7`. The 158-frame and 47-latent values describe reference
geometry. Training reads each sample's length, packs clips under a token
budget, and crops oversized samples at chunk boundaries. Validation follows
each sample's latent length.

Estimate packing before launching the Stage 0.5 recipe.

```bash
python -m solar data inspect-video data/solar_video/index.train.jsonl.gz \
  --stage stage0p5 --max-tokens-per-rank 50176 --sp-size 2
```

## Launch and resume

The examples use a world size of 256. For a different launch size, set
`distributed.world_size` to the total number of processes. The global batch
counts packs per update and equals
`micro_batch_size × gradient_accumulation_steps × (world_size / SP)`.
The hybrid shard group size must divide the world size.

For a single node, set `LOCAL_PROCESSES` to the number of GPUs to use.
The following command assumes SP 2 and one pack per update per data replica.
Choose an even process count and ensure the model fits the shard group.

```bash
torchrun --standalone --nproc_per_node="$LOCAL_PROCESSES" -m solar train \
  --config "$recipe" \
  --set distributed.world_size="$LOCAL_PROCESSES" \
  --set train.global_batch_size="$((LOCAL_PROCESSES / 2))" \
  --set train.fsdp.frozen_base_shard_size="$LOCAL_PROCESSES" \
  --set runtime.output_dir=outputs/solar_video
```

Monitor `metrics.jsonl` for loss, pack utilization and throughput. Validation
writes a summary for live and exponential moving average (EMA) weights.
A completed checkpoint contains `COMPLETE.json`.

To start the next stage, set `checkpoint.initialization.student.path` to
the preceding run directory or one of its completed checkpoints. To resume
the same stage, set `checkpoint.resume_from` and retain the original data,
packing and distributed settings. Resume restores the optimizer and scheduler
when saved, along with the model, EMA and data stream state.
