# MAGI-2 joint audio and video training

This experimental Stage 1 backend trains all transformer parameters, including the
routers, routed and shared experts, attention sinks and adapters. It expects
preencoded media. The VAEs and text encoder are outside the optimizer. It uses
the existing SolarVideo training CLI and rotating window sampler.

## Inputs

Install SolarWM and provide the [MAGI-2 source](https://github.com/SandAI-org/MAGI-2)
on PYTHONPATH, with its dependencies, model architecture JSON and unmodified
sharded safetensors checkpoint. The adapter targets the native implementation
at revision `7d76568cc97cae2c9788b4173a9a31cbf7e2f91c`. Obtain weights and source
separately under their respective terms. CUDA, NCCL, PyTorch with FSDP2 and
differentiable grouped matrix multiplication, and FlashAttention are required.

The dataset root contains a complete `magi2-raw-v1` READY.json, split-v1.json
and samples.jsonl.gz with checksums. Each sample indexes a pair of TAR members,
`<id>.magi2.safetensors` and `<id>.json`, with payload offsets, lengths and
SHA-256 digests. Only the training partition is sampled. The latent contract is
BF16 video [48,T,H,W], audio [A,64] and causal text features [N,5120] from
layer 61. Each shot_tokens entry gives the start and end in seconds and the
first token index. Also supply the native empty-prompt embedding as the
`text` tensor in a separate safetensors file. It can be generated once by
passing an empty string and an empty list of references to JointTextEncoder.encode.

## Launch

Set the model and dataset paths in the recipe or override them with
`--set`. All ranks must see the same index. Each data-parallel replica needs
the checkpoint files at its zero-based positions in the sorted list of
unique filenames, strided by DP size. A shared, complete directory works too.
Set the torchrun rendezvous variables for each node before launching.

```bash
torchrun --nnodes="$NNODES" --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m solar train \
  --config configs/solar_video_audio/magi_2/stage1-varlen-ar-inversecfg-audio-fullparam-sp8.yaml \
  --set distributed.world_size="$((NNODES * 8))"
```

Sequence and expert parallelism share eight ranks. DP shards each head-local
model before weight materialization. Each replica samples one source per update.
Layer checkpoint inputs use pinned host memory. Size host RAM for the
residual streams of every local GPU. Routed experts are computed in tiles.
Choose a token budget that fits at least a full chunk. A 5-second fixed grid is
the default. Variable chunks use consecutive original cuts and configurable
preferred durations. The first plane represents one frame, then four frames
per latent. All media retain absolute times in the window. Each chunk sees
the caption prefix through the current shot, clean prior chunks and any
earlier noised chunks. Text is appended only once, and condition queries
can only read current and earlier text. The empty branch reserves its own
text budget and shares the same media span. Its future is masked. The first target is uniform
over the window, including index zero. SolarVideo upgraded DF supervises the entire
noisy suffix. Each chunk draws one time shared by video and audio before
applying the native shifts (7 and 3). Longer clips use the largest sequence of
whole chunks that fits at the selected start.

The velocity target is noise minus clean data. Inverse guidance uses scale
two for both modalities above their shifted noise threshold, with a detached
empty branch and identical media noise. Each loss is normalized by the
supervised rows across the whole window before summing SP gradients.

Checkpoints store FP32 parameter and Adam shards by global rank. Resume only
with the same world, shard placement, configuration and dataset fingerprint.
Point `checkpoint.resume` at a completed step and select a fresh output
directory. The data cursor, per-sample randomness and learning rate follow
the restored step. Persist every rank's files when using node-local storage.
Validate a full optimizer update, checkpoint replay, memory headroom and
generation quality on the target hardware before relying on a long run.
This recipe does not provide a sampling pipeline or camera control.

## Long windows

The long-window recipe sets `train.stream_activations` to true. It keeps the
same attention function, routed top-k and loss mask. Token-local residual
operations use tiles with modality counts clipped to each tile. The sequence
branch receives the whole sequence. Each expert retains one weight-gradient
reduction. Only the weighted output sum is split along tokens. Checkpoint
recomputation keeps gradient paths through the clean history. Floating-point
sums for the residual mixing parameters may differ by rounding.

Budget for pinned memory on all local GPUs. For a transformer with 40 layers,
four residual streams and width 6144, a full allocation of 92,160 tokens per
rank costs about 169 GiB of BF16 checkpoint inputs per GPU, plus slab rounding,
host memory for two FP32 Adam moments and input data. The optimizer performs
the same fused GPU update, temporarily moving the moments back to the GPU.
The token cap is a capacity target, not a guarantee of available memory.

For a staged memory check, set `train.sequence_packing.initial_token_budgets`
to a list of per-rank limits. Entry zero applies to the first update. After
the last entry, the configured maximum applies. These are normal updates with
the usual sample cursor, and resume uses the restored global step. An empty
list uses the maximum immediately. Logs include peaks by rank, supervised
window boundaries, video frame counts, audio durations and gradients of
the loss with respect to the clean history input when streaming is enabled.
A full-length check requires multiple updates with the actual long windows.
