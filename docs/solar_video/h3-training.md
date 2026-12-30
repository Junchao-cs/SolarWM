# MiniMax-H3 video and audio training

Install the `solar_video` extra and supply the local H3 model package, the training
and test indexes, the encoder contract and the matching silence latents. The
[recipes](../../configs/solar_video_audio/minimax_h3/) use relative paths. The
long-history recipe needs full-length audio and video latents, a global caption
and timestamped shot captions. A short preencoded clip can only supply the
history it contains.

## Choose a recipe

| Stage 1 recipe | Conditioning | Training objective |
| --- | --- | --- |
| [Full DF](../../configs/solar_video_audio/minimax_h3/stage1-varlen-df-inversecfg-audio-full-sp2.yaml) | Mixed text and image inputs | Diffusion forcing with the existing rotating windows |
| [Whole-group SCTF](../../configs/solar_video_audio/minimax_h3/stage1-varlen-sctf-whole-group-audio-full-sp8.yaml) | Text | Single-chunk teacher forcing over the full prefix |

The whole-group recipe defaults to constant guidance at scale 3.5 for both
modalities above the 0.15 threshold, with no text dropout. To enable sigma
guidance at scale 4.0 and 10% text dropout, append these options to the same
training command. Choose a separate output directory when comparing runs.

```bash
--set train.inverse_cfg.schedule=sigma \
  --set train.inverse_cfg.scale=4.0 \
  --set train.inverse_cfg.drop_text_prob=0.1
```

In this recipe, `audio_scale: null` inherits `scale`. Set
`train.inverse_cfg.audio_scale` to override it independently. Under the
sigma settings above, each modality uses its own shifted noise level and
effective scale `1 + 3 * sigma`. The empty prompt prediction is detached.
A dropped example uses empty prompts for all segments and bypasses the
inverse guidance correction. Track the fraction in `text_dropout_ratio`.

`model.training_mode=full` trains all H3 transformer parameters, starting from
the backbone in both recipes. The text encoder and VAEs remain frozen.
Distributed full runs use FSDP FULL_SHARD, original parameter views, FP32
reduction and local FP32 AdamW and EMA state. Choose a LoRA recipe for adapter
training. The default mode is `lora`. Changing modes requires matching
initialization weights or a fresh start from the backbone.

### Temporal visibility

SCTF samples a zero-based target and retains the real history in the input
window. The LoRA SCTF recipe uses fixed five-second groups and can rotate
the window when the clip exceeds the token budget. Its windowed attention
can read up to eight preceding media groups directly. The whole-group recipe
selects `window_sampling: prefix`, `causal_training_history: full` and
`oversize_policy: error` so the history always starts at the beginning of the clip.

Its variable segment boundaries prefer shot cuts that yield 15–20 seconds. A segment can
contain any positive number of shots. Short clips and long indivisible shots
can fall outside that duration range. For each draw with N segments, the target
k is uniform over 0 through N−1. The input contains true audio and video for
segments 0 through k−1 and a single noisy target k. Only k contributes to the
loss. At k=0 the history is empty. Oversized prefixes fail explicitly.

Within a document, all text, video and stereo audio rows of group i attend to
every row of groups 0 through i. Each prompt is refined independently before
joint attention. Future groups and other packed documents are invisible. The
global caption is still a supplied condition, so it may describe future events.
For parallel teacher forcing, clean and noisy copies can share text. A text row
that reads the clean target could relay it to the noisy copy in a later layer.
That mode keeps its original restricted mask and rejects whole-group attention.

## Run the largest-window check

Use the same topology, precision, checkpointing and data as the intended run.
Set the number of nodes and the rendezvous options for your launcher. The
example uses eight local processes per node. Each H3 SP group has eight ranks.
The global process count must match the recipe or its override.

```bash
cfg=configs/solar_video_audio/minimax_h3/stage1-varlen-sctf-whole-group-audio-full-sp8.yaml
python -m solar config resolve --config "$cfg" --set train.smoke_largest_window=true
```

Append the following options to the normal training launch. Use a fresh output
directory for the check.

```bash
torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node=8 \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m solar train --config "$cfg" --set distributed.world_size="$((8 * NNODES))" \
  --set train.smoke_largest_window=true --set runtime.output_dir=outputs/h3-probe
```

The scan partitions the entire eligible training index across ranks, reads each
source, counts prompts and scores the last target for each enabled condition.
It reports any budget overflow. Every rank then trains on the largest prefix
by active token count with text dropout disabled for one optimizer update.
The result in `largest-window-smoke/metrics.jsonl` includes the sample, zero-based
target, window count, token count, budget, loss, gradient norm and maximum
allocated GPU memory across ranks. This run publishes no training checkpoint.
A single update tests capacity for this input. It cannot establish convergence
or guarantee the maximum memory use of every attention kernel.

## Train and resume

Omit the two smoke-specific overrides to train. Keep world size, SP size,
data indexes, model sources and training settings fixed. To test interruption
without shortening the learning-rate schedule, set `checkpoint.stop_after_step=2`
on the first launch. For the next launch, remove that override and supply
`--set checkpoint.resume_from=outputs/my-run/checkpoints/step-0000002`, replacing
the path with the completed checkpoint. A run directory selects its latest
completed step. An unfinished schedule keeps its original `train.max_steps`.

All ranks write to a shared filesystem. A completed v2 directory contains a
manifest and a completion marker, per-rank random state, per-DP sampler and
packing state, and the model, optimizer, scheduler and enabled EMA. Full
checkpoints keep a separate model and optimizer shard for each rank. Restore
checks topology, the training contract, source index and encoder-contract
digests, file inventory, sizes, SHA-256 and step consistency. Keep underlying
model and shard contents immutable. They are not copied into the checkpoint.
Legacy adapter weights and checkpoints without optimizer state can be used
through explicit weight initialization. They cannot resume an optimizer step.
Use the same topology for full-model initialization.

Gradient accumulation weights packs by their share of the global supervised
sample count, or by supervised video tokens for `token_mean`. Audio retains
its own sample denominator. The SP gather backward already sums shard
contributions. The world average supplies the remaining normalization.
Any non-finite loss stops all ranks before backward. A non-finite gradient norm
stops the update before optimizer, scheduler or EMA advancement.

## Inspect validation

Each configured pass generates the same seeded examples. The shipped recipes
export up to two movies per conditioning mode and pass. Set
`validation.media_samples_per_mode=0` for latent-only validation. The first
rank loads both VAEs, streams decoded frames to H.264, muxes stereo AAC and
decodes the MP4 to check frame count, timestamps, dimensions, channel layout,
32 kHz rate and A/V duration within one AAC frame. Successful movies appear
under `validation/step-0000020/live/t2va/` and the equivalent EMA or image
directories. The step's `summary.json` records relative paths, sample IDs,
seeds, latent RMS, decoded audio RMS and duration skew. Review visual quality
and lip sync separately.

Run the CPU regressions in a Diffusers environment with H3 support.

```bash
python -m pytest -q tests/solar_video tests/solar_video/h3_training.py
python -m pytest -q -s tests/solar_video/test_h3_integrity.py
```
