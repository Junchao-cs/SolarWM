# Configurations

| Directory | Task | Guide |
| --- | --- | --- |
| [`solar_video_audio/`](solar_video_audio/) | Train [MiniMax-H3](solar_video_audio/minimax_h3/) on variable-length video and stereo audio without camera inputs. | [solar_video training](../docs/solar_video/README.md) |
| [`solar_renderer/`](solar_renderer/) | Render a scene from a structure video and a prompt. | [SolarRenderer](../docs/solar_renderer/inference.md) |
| [`solar_wm/`](solar_wm/) | Generate camera-controlled video without audio. | [SolarWM](../docs/solar_wm/quickstart.md#5-run-stage2-inference) |
| [`solar_wm_audio/`](solar_wm_audio/) | Generate camera-controlled video with stereo audio. | [SolarWM-Lite](../docs/solar_wm_audio/inference.md) |

## Check a configuration

After [installation](../README.md#install), run this from the repository root to inspect
the SolarWM Stage 2 settings without starting inference.

```bash
python -m solar config resolve \
  --config configs/solar_wm/minimax_h3/infer-stage2-158f-sp4.yaml
```

The preset generates **158 frames** (`158f`) and uses **4 GPUs per sequence** (`sp4`).
With the default `world_size=8`, two sequences run in parallel.

Set model, data and output paths in a local copy or override them at launch with `--set key=value`.

## Browse configurations

<details>
<summary><strong>solar_video</strong> · Text and image conditioning with stereo audio</summary>

The [seven MiniMax-H3 recipes](solar_video_audio/minimax_h3/) use preencoded audio
and video with online text encoding. All three stages default to 70% text-only
conditioning and 30% first-frame conditioning. Set `data.shot_mode=multi` for
shot captions and `data.chunking.mode=variable` to group whole shots. The default
uses one prompt per clip and five-second segments. See the
[shard format and examples](../docs/solar_video/README.md#choose-prompts-and-segment-lengths)
before switching modes.

</details>

<details>
<summary><strong>SolarRenderer</strong> · Structure control and four-step sampling</summary>

All four YAMLs train MiniMax-H3 adapters. The control LoRA follows the structure video.
The four-step adapter speeds up sampling.

| Mode | Control LoRA | Four-step adapter |
| --- | --- | --- |
| Whole clip | [Bidirectional control](solar_renderer/control_lora.yaml) | [Bidirectional sampling](solar_renderer/structure_guided_4step.yaml) |
| Block by block | [Causal control](solar_renderer/causal_control_lora.yaml) | [Causal sampling](solar_renderer/causal_structure_guided_4step.yaml) |

For [training](../docs/solar_renderer/training.md#train-the-adapters), point `data.omni_root`
at the encoded samples and `data.omni_index` at their JSONL index. Use `--resolve` to check the settings.

```bash
python -m solar.renderer.training --config configs/solar_renderer/control_lora.yaml --resolve
```

To [render a clip](../docs/solar_renderer/inference.md#render-a-clip), use `python -m solar.renderer`
with matching `--control` and `--fewstep` weights. Add `--causal` for the causal pair.

</details>

<details>
<summary><strong>SolarWM</strong> · MiniMax-H3, Wan2.2 and LTX-2.5</summary>

**Stage 0.5** generates a whole clip bidirectionally. **Stage 1** trains on earlier
ground-truth chunks with teacher forcing. **Stage 2** uses self-gradient forcing for
few-step autoregressive generation.

| Backbone | Stage | Training | Inference |
| --- | --- | --- | --- |
| [MiniMax-H3](../docs/solar_wm/backends/minimax-h3.md) | 0.5 | [158f](solar_wm/minimax_h3/stage0p5-158f-lora384-sp2.yaml) | [158f](solar_wm/minimax_h3/infer-158f-lora384-sp2.yaml) |
| MiniMax-H3 | 1 | [158f](solar_wm/minimax_h3/stage1-158f-lora384-w6-sp2.yaml) · [Event](solar_wm/minimax_h3/event-stage1-158f-lora384-w6-sp2.yaml) | [158f](solar_wm/minimax_h3/infer-stage1-158f-sp2.yaml) |
| MiniMax-H3 | 2 | [158f](solar_wm/minimax_h3/stage2-158f-lora384-w6-sp4.yaml) | [158f](solar_wm/minimax_h3/infer-stage2-158f-sp4.yaml) · [Source length](solar_wm/minimax_h3/infer-stage2-source-length-sp8.yaml) · [Memory](solar_wm/minimax_h3/infer-memory-sp1.yaml) |
| [Wan2.2 TI2V-5B](../docs/solar_wm/backends/wan22-ti2v-5b.md) | 0.5 | [81f](solar_wm/wan22_ti2v_5b/train_stage0p5_fm_81f.yaml) · [153f](solar_wm/wan22_ti2v_5b/train_stage0p5_fm_153f.yaml) | [81f](solar_wm/wan22_ti2v_5b/infer_stage0p5_fm_81f.yaml) · [153f](solar_wm/wan22_ti2v_5b/infer_stage0p5_fm_153f.yaml) |
| Wan2.2 TI2V-5B | 1 | [81f AnyFlow](solar_wm/wan22_ti2v_5b/train_stage1_tf_anyflow_v1_5_81f.yaml) · [81f flow matching](solar_wm/wan22_ti2v_5b/train_stage1_tf_fm_81f.yaml) | [81f AnyFlow](solar_wm/wan22_ti2v_5b/infer_stage1_tf_anyflow_v1_5_81f.yaml) |
| Wan2.2 TI2V-5B | 2 | [81f](solar_wm/wan22_ti2v_5b/train_stage2_sgf_81f.yaml) | [81f](solar_wm/wan22_ti2v_5b/infer_stage2_sgf_81f.yaml) · [Camera length](solar_wm/wan22_ti2v_5b/infer_stage2_sgf_camera_length.yaml) |
| [Wan2.2 I2V-A14B](../docs/solar_wm/backends/wan22-i2v-a14b.md) | 0.5 | [81f](solar_wm/wan22_i2v_a14b/train_stage0p5_fm_81f.yaml) · [153f](solar_wm/wan22_i2v_a14b/train_stage0p5_fm_153f.yaml) | [81f](solar_wm/wan22_i2v_a14b/infer_stage0p5_fm_81f.yaml) |
| [LTX-2.5](../docs/solar_wm/backends/ltx25.md) | 0.5 | [153f preencoded](solar_wm/ltx25/stage0p5-train-153f-lora384-sp2.yaml) · [153f online](solar_wm/ltx25/stage0p5-train-online-153f-unpaired.yaml) | [153f](solar_wm/ltx25/stage0p5-infer-153f.yaml) |

**Preencoding** · [H3](solar_wm/minimax_h3/preencode-158f.yaml) · [Wan 5B](solar_wm/wan22_ti2v_5b/preencode_153f.yaml) · [Wan 14B](solar_wm/wan22_i2v_a14b/preencode_153f.yaml) · [LTX](solar_wm/ltx25/preencode-153f.yaml)

For fixed-length H3 inference, use preencoded clips. For [source-length inference](../docs/solar_wm/backends/minimax-h3.md#full-length-stage2-inference),
set `inference.plan` and `inference.dataset_root` to use full camera trajectories.
The video-only Memory template starts with retrieval disabled. To [enable it](../docs/solar_wm/backends/minimax-h3.md#enable-memory),
pass `--memory --memory-lora /path/to/memory`.

</details>

<details>
<summary><strong>SolarWM-Lite</strong> · Stereo audio, Event and Memory</summary>

Choose a MiniMax-H3 [inference mode](../docs/solar_wm_audio/inference.md) and match
`model.camera_translation_transform` to its checkpoint.

| Inference | Input | Sampling | Camera transform |
| --- | --- | --- | --- |
| [Stage 0.5](solar_wm_audio/minimax_h3/infer-stage0p5-158f-audio.yaml) | Preencoded clip | 30 steps per 158-frame clip | `logd4` |
| [Stage 2](solar_wm_audio/minimax_h3/infer-stage2-source-length-audio-sp4.yaml) | First frame, caption and camera path | 4 steps per chunk | `linear_d32` |
| [Stage 2 with Memory](solar_wm_audio/minimax_h3/infer-stage2-source-length-audio-memory-sp4.yaml) | Stage 2 inputs and a [Memory adapter](../docs/solar_wm/backends/minimax-h3.md#joint-audio-and-video-with-online-memory) | 4 steps per chunk | `linear_d32` |

Stage 0.5 uses the bidirectional CFG checkpoint and two GPUs. Both Stage 2 recipes
use four GPUs and follow the full camera path. The Memory variant enables retrieval
by default and reads the additional adapter from `inference.memory.path`.

**[Training stages](../docs/solar_wm_audio/README.md#training-stages)** ·
[0.5](solar_wm_audio/minimax_h3/stage0p5-inversecfg-158f-audio-lora384-sp2.yaml) →
[1](solar_wm_audio/minimax_h3/stage1-inversecfg-158f-audio-lora384-sp2.yaml) →
[1.5 (resampling forcing)](solar_wm_audio/minimax_h3/stage1p5-rf-inversecfg-158f-audio-lora384-sp2.yaml) →
[2](solar_wm_audio/minimax_h3/stage2-158f-audio-lora384-sp4.yaml) →
[optional long rollouts](solar_wm_audio/minimax_h3/stage2-long-158f-audio-lora384-sp4.yaml)

Train [Event](solar_wm_audio/minimax_h3/event-stage1-inversecfg-158f-audio-lora384-sp2.yaml) for timed prompts or
[Memory](solar_wm_audio/minimax_h3/memory-stage1-inversecfg-158f-audio-lora384-sp2.yaml) for revisiting earlier views.
Both use a frozen Stage 1 adapter.

</details>

<details>
<summary><strong>SolarWM and Lite settings</strong> · Weights, data paths and parallelism</summary>

| Inference | Base model | Trained checkpoint |
| --- | --- | --- |
| MiniMax-H3 | `model.checkpoint_path` | `checkpoint.resume_from` |
| Wan2.2 | `model.base_path` | `checkpoint.path` |
| LTX-2.5 | `model.checkpoint_path` | `model.adapter_checkpoint_path` |

- **Data** — Set `data.index_root` and `data.transport.root` to the index and shard roots.
  Choose a separate `runtime.output_dir` for each run.
- **Filenames** — `lora384` means LoRA rank 384. `w6` means a six-chunk attention window.
- **Training** — Match `distributed.world_size` to the total process count. For H3 with
  one sample per microbatch and no gradient accumulation, `train.global_batch_size`
  equals `world_size / sequence_parallel_size`.

Match the command to the YAML's `action` (`preencode`, `train` or `infer`). For example,
save the [Lite Stage 2 preset](solar_wm_audio/minimax_h3/infer-stage2-source-length-audio-sp4.yaml)
as `lite-stage2.yaml`, set the paths and launch on four GPUs.

```bash
torchrun --standalone --nproc-per-node=4 -m solar infer --config lite-stage2.yaml
```

</details>
