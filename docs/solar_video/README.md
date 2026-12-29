# solar_video training

Train a MiniMax-H3 LoRA on variable-length video and stereo audio without camera
inputs. The [seven MiniMax-H3 recipes](../../configs/solar_video_audio/minimax_h3/) read
preencoded audio and video from WebDataset shards and encode text online. They share the Solar CLI, run manifests and output layout.
The backend accepts training runs only.

## Choose a recipe

Start with Stage 0.5. Choose one Stage 1 recipe that matches its guidance method.
For Stage 1.5, initialize from the Stage 1 diffusion forcing run with inverse
classifier-free guidance (CFG). SP is the number of sequence-parallel ranks per pack.
The filename suffix records the single-shot SP. All seven recipes default to
SP 8 when `data.shot_mode=multi`, for both fixed and variable segments.

| Stage | Method | Guidance | Single-shot SP |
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

- Set `model.checkpoint_path` to the local H3 directory with `transformer`,
  `text_encoder`, `processor` and `tokenizer` subdirectories. The frozen Qwen3-VL
  encoder runs on each training process and supplies layer 50 features. Budget
  memory for a full encoder per process. CFG adapter recipes also require the
  frozen weights at `model.training_assistant.path`.
- Set `data.transport.root` to the shard directory and `data.index_root` to the
  directory with train and test JSONL indexes. The indexes may use gzip.
  Each row identifies a unique `sample_id`, relative `shard` and `key`.
  Store one source per row, or set `source_group` on rows that provide alternative
  windows of one source. The reader selects one row per group per epoch before
  data-parallel sharding. The default group is `sample_id`. Supply at least one
  source per data replica.
- Set `data.encoder_contract_path` to the JSON geometry metadata and
  `data.silence_latents_path` to the stereo silence safetensors file
  with shape `[2, 32, 263]`.

Each key has a `.safetensors` payload and a `.json` metadata object.
All seven recipes draw text-to-video-and-audio (T2VA) with probability 0.7.
The remaining samples use image-to-video-and-audio (I2VA). Each source drawn
in a different epoch can use a different mode. Mixed training requires both
forms of conditioning to be available for every source.

| Tensor | Shape and purpose |
| --- | --- |
| `target_latents` | Video latents `[24, T, 48, 84]` |
| `audio_latents` | Stereo latents `[2, 32, A]` when audio is present. Set `has_audio` to false in JSON for silent samples. |
| `audio_valid_fraction` | Optional weights `[A]` for partially valid audio |
| `first_frame` | I2VA only. RGB uint8 pixels in HWC or CHW order |
| `anchor_latents` | I2VA only. VisualVAE encoding of the same first frame, `[24, 1, 48, 84]` |

The video encoder maps `17n + 5` frames to `T = 5n + 2` latents. At 24 fps,
`A = round((17n + 5) × 40 / 24)`. Stage 0.5 accepts `T >= 2` and the causal
recipes require `T >= 7`. The 158-frame reference uses all 47 video latents
and 263 audio steps. For right-padded clips, set `clip_frame_count` to the
original frame count. The reader can also infer the original duration from
the final cut when padding it yields the encoded length.

## Choose prompts and segment lengths

The two settings are independent. The defaults share one prompt across a
clip and split at five-second intervals.

```yaml
data:
  input_mode: preencoded
  text_encoding: online
  t2va_prob: 0.7
  shot_mode: single
  window_sampling: rotate
  chunking:
    mode: fixed
    duration_sec: 5.0
    min_duration_sec: 10.0
    max_duration_sec: 15.0
```

For `single`, provide a JSON `caption`. With `variable`, also provide
`shot_cuts_sec` including both endpoints, or a `shots` array.

```json
{"caption":"Waves break against a pier.", "clip_frame_count":480, "shot_cuts_sec":[0,4,10,20]}
```

For `multi`, provide a shared description and contiguous shot annotations.
Use clip-relative seconds from zero to the original end. Each shot can have
a unique `id`, otherwise the reader numbers shots from one. Keep the shared
description limited to stable details. Put actions, dialogue and sounds in
the corresponding shot.

```json
{
  "clip_frame_count": 480,
  "global_caption": "A ferry terminal at dusk. The same traveler wears a red coat.",
  "shots": [
    {"id": 1, "start_sec": 0, "end_sec": 4, "caption": "Wide view of the pier. Waves break."},
    {"id": 2, "start_sec": 4, "end_sec": 10, "caption": "The traveler asks, 'Is it here?'"},
    {"id": 3, "start_sec": 10, "end_sec": 20, "caption": "The ferry arrives with a low horn."}
  ]
}
```

- `fixed` uses `duration_sec`. If a shot spans a boundary, each overlapping
  segment includes its description and the time interval within that segment.
- `variable` groups consecutive whole shots without a shot-count limit.
  It prefers durations between `min_duration_sec` and `max_duration_sec`.
  A long uncut shot can exceed the maximum. A short source can stay below
  the minimum. The example above groups shots 1 and 2, then uses shot 3.
- Each cut maps from its absolute timestamp to the nearest video latent
  boundary and 40 Hz audio step. Empty intervals merge into a neighbor.
  The last segment includes the full encoded tail.
- In multi-shot mode, Qwen encodes each segment independently with the
  shared description, shot IDs and times. I2VA includes the image only in
  the first prompt. Each prompt ends immediately before its segment's audio
  start in the rotary positions. Later text leaves earlier media positions
  unchanged. The text refiner keeps segments separate.

Stage 0.5 trains the selected window bidirectionally. In the causal stages,
diffusion forcing (DF) draws a uniform split and supervises the noisy suffix.
Single-chunk teacher forcing (SCTF) draws one uniform target. Both can start
at index zero with no history. Parallel teacher forcing (PTF) supervises every
segment with only earlier clean media visible. Causal predictions cannot read
later prompts. Stage 1.5 resamples history only.

## Rotate training windows across epochs

All seven recipes set `data.window_sampling: rotate`. A source that fits the
budget stays intact. For a longer source the online reader finds the longest
contiguous run of complete segments at each legal start, including the text
and anchor cost. PTF reserves both media copies. SCTF reserves the cost of
the last possible target, then samples a target inside the selected window.
An individual segment that cannot fit raises an error. Increase the budget
or adjust the segmentation before training.

For stable cuts, prompt costs and available starts, the reader shuffles a
cover of the clip first, then visits overlapping windows that span its seams.
For example, six 10-second segments under a two-segment budget give three
visits covering 0–20, 20–40 and 40–60 seconds in a seeded order. The next
two visits cover 10–30 and 30–50 seconds. Changing the conditioning mode can
change the budget available to media. Coverage describes inputs. DF and
SCTF still choose which segments contribute to the loss. The context limit
for a single forward pass stays in effect.

Each source contributes one row per sampler epoch before data-parallel
sharding. Alternate rows within a resolution cycle without replacement.
The inner window advances by the selected row's visit count. This prevents
alternating resolutions from repeatedly skipping the same window. For a
full resume keep the seed, ordered indexes, shard contents, geometry, mode,
budgets and parallel layout unchanged. Buffered entries preserve their visit
and conditioning mode even when lookahead crosses an epoch. To resume an
older single-resolution stream, use the original config. Omitting both
`window_sampling` and `resolutions` keeps the old sampling behavior.

### Prepare image conditions for later windows

Keep the full source latents and original cuts. Windowed examples slice
the two latent grids at their respective boundaries, keep the VisualVAE
phase and rebase prompt times to the window start. A slice retains the
source encoder's temporal context. Independently encoding a trimmed clip
can produce different boundary latents.

T2VA can start at any segment. I2VA needs a raw image and a separately
encoded still-image anchor for each possible start. The original
`first_frame` and `anchor_latents` supply frame zero. With only that pair,
oversized I2VA examples warn and retain the prefix. A partial cache permits
only its listed starts plus zero. Generate the additional tensors during
preencoding with the same cuts and frame transforms as the training data.

```python
from solar.backends.solar_video.data.anchors import encode_window_anchors

# frames is a zero-based sequence of 24 fps, resized and padded RGB images.
# codec is the OfficialH3Codec instance used for the source.
tensors.update(encode_window_anchors(
    meta,
    data_cfg=config["data"],
    num_latents=tensors["target_latents"].shape[-3],
    read_frame=lambda i: frames[i],
    encode_frame=codec.encode_rgb_anchor,
))
```

The helper writes `window_start_frames` (int64 frame indices),
`window_first_frames` (uint8 RGB images) and `window_anchor_latents`
(`[N, C, 1, H/16, W/16]`). A one-segment clip needs no additional
tensors. If the original shard contains only a short prefix, provide the
remaining video and audio latents or additional indexed windows.

## Mix resolutions

Mixing is opt-in. Add the following fields to the existing `data` section of
a DF recipe. The example uses two preencoded canvases with a common transport
root. A 1280×720 image can be padded to 1280×736 for the 32-pixel grid.
The caps are illustrative. Profile the model, attention backend and hardware
before increasing sequence length.

```yaml
data:
  shot_mode: multi
  window_sampling: rotate
  chunking:
    mode: variable
    min_duration_sec: 10.0
    max_duration_sec: 15.0
  resolutions:
    - height: 480
      width: 864
      weight: 1
      train_index: 480p/index.train.jsonl.gz
      shard_prefix: 480p
      encoder_contract_path: data/solar_video/480p/encoder-contract.json
      max_tokens_per_rank: 24576
    - height: 736
      width: 1280
      weight: 1
      train_index: 720p/index.train.jsonl.gz
      shard_prefix: 720p
      encoder_contract_path: data/solar_video/720p/encoder-contract.json
      max_tokens_per_rank: 20480
```

- Each entry uses an index under `data.index_root`. Its optional
  `shard_prefix` is prepended to each shard name under the shared transport
  root. Omit it if the index already includes the directory. The optional
  encoder contract is checked separately for each resolution.
- Match the same source across indexes by `source_group` or a common
  `sample_id`. IDs must be unique within each resolution. Positive integer
  weights default to 1 and control relative visits among the resolutions
  available for that source. A source present at only one size always uses
  that size. A 2:1 ratio gives two visits at the first size per three visits
  for a paired source. Global token and loss shares can differ.
- Each pack uses one canvas and its own token cap multiplied by SP. An
  omitted cap inherits `train.sequence_packing.max_tokens_per_rank`. The
  same optimizer, model and SP size serve all packs. The sampler requires
  online text, enabled packing and a single shared source index per size.
  The legacy `data.long` stream runs separately.
- Keep top-level geometry, `test_index` and `encoder_contract_path` for
  validation. Validation uses full examples at that reference size. Check
  `global_samples_864x480` and `global_samples_1280x736` in `metrics.jsonl`
  for actual sample counts per step with SP duplicates removed.

## Guidance and packing

Inverse CFG recipes default to `train.inverse_cfg.schedule=constant`, with
scale 3.5 at or above `sigma_min=0.15` and scale 1 below it. The optional
`sigma` schedule uses `1 + (scale - 1) × sigma` across the full range. Video
and audio use their own shifted noise levels and scales. The online encoder
caches the empty text once per process. The two frozen adapter recipes keep
inverse CFG disabled.

Try these overrides with the inverse CFG recipe defined above.

```bash
python -m solar config resolve --config "$recipe" \
  --set data.shot_mode=multi --set data.chunking.mode=variable \
  --set train.inverse_cfg.schedule=sigma
```

Training uses the actual prompt, anchor and media lengths for packing.
The pack budget equals `max_tokens_per_rank × sequence_parallel_size`. At
the reference resolution, one padded 10-second clip uses 73,386 media tokens
and a 15-second clip uses 109,062, before text and any 1,008-token anchor.
PTF duplicates media. SCTF includes history through the selected target.
Check budgets against full windows before launching. The single-shot SCTF
recipe uses SP 1, so a 10-second segment exceeds its 50,176-token budget.
Increasing SP distributes a longer sequence over more ranks. The configured
token limit alone does not guarantee that the pack fits in GPU memory.
With `data.window_sampling=prefix`, the `crop_chunks` policy retains a prefix of complete segments and fails if
even the first segment cannot fit. The `error` policy rejects oversized
samples. The index-only `solar data inspect-video` simulation uses legacy
geometry and cannot predict online prompt lengths.

### Migrating older shards

The new recipes require raw captions and I2VA first-frame pixels in addition
to the existing media latents. A cached prompt alone cannot provide these
inputs. For legacy single-prompt runs, keep the original configuration with
`data.text_encoding` omitted or set to `preencoded`, no `data.chunking` or `data.window_sampling`, and
the original five-latent causal blocks (45 targets for the 47-latent reference).
Legacy inverse CFG with T2VA or `cached_empty` requires
`train.inverse_cfg.uncond_cache_path`. Start a fresh stream when changing
the encoding or segmentation settings.

## Launch and resume

Set `distributed.world_size` to the total number of processes. The example
recipes use 256. SP must divide the world size and the 56 MiniMax-H3 attention
heads. The hybrid shard group size must also divide the world size.

The recipes select SP after applying overrides. For example, the diffusion
forcing recipe uses these defaults.

```yaml
distributed:
  sequence_parallel_size:
    single: 2
    multi: 8
train:
  global_batch_size: auto
```

Use `--set distributed.sequence_parallel_size=4` to fix SP for a run, or
edit `distributed.sequence_parallel_size.multi` to change only the multi-shot
default. With `auto`, the global batch counts packs per update and equals
`micro_batch_size × gradient_accumulation_steps × (world_size / SP)`.
At 256 ranks, SP 8 and one pack per replica yield 32 packs per update.
Explicit integer batch sizes must match this formula. The resolved config
records both values as integers. Reuse the original resolved config and
parallel layout when resuming a run to preserve data order.

For a single node, set `LOCAL_PROCESSES` to the number of GPUs to use.
The following command assumes SP 2 and one pack per update per data replica.
Choose an even process count and ensure the model fits the shard group.

```bash
torchrun --standalone --nproc_per_node="$LOCAL_PROCESSES" -m solar train \
  --config "$recipe" \
  --set distributed.world_size="$LOCAL_PROCESSES" \
  --set train.fsdp.frozen_base_shard_size="$LOCAL_PROCESSES" \
  --set runtime.output_dir=outputs/solar_video
```

Monitor `metrics.jsonl` for loss, `t2va_ratio`, pack utilization and throughput.
Mixed online validation evaluates the same fixed sources in both modes.
Each live and exponential moving average (EMA) summary reports `by_mode`
metrics, with up to `validation.sample_count` sources per mode.
A completed checkpoint contains `COMPLETE.json`.

To start the next stage, set `checkpoint.initialization.student.path` to
the preceding run directory or one of its completed checkpoints. To resume
the same stage, set `checkpoint.resume_from` and retain the original data,
packing and distributed settings. Resume restores the optimizer and scheduler
when saved, along with the model, EMA and data stream state.
