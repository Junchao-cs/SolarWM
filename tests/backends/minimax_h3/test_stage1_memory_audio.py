"""Memory causal isolation, AV replay parity and resumable source proportions."""

import numpy as np
import pytest

from solar.backends.minimax_h3.config import validate_h3_config
from solar.backends.minimax_h3.joint_layout import CLEAN, CONDITION, NOISY, build_joint_layout
from solar.backends.minimax_h3.memory_sampling import MemoryMixtureSampler
from solar.config import load_config
from solar.data import IndexRow
from solar.errors import ConfigurationError, DataContractError
from tests.backends.minimax_h3.audio_recipes import EVENT, legacy_stage1
from tests.backends.minimax_h3.audio_recipes import MEMORY as MEMORY_YAML
from tests.backends.minimax_h3.test_stage1_audio import fixture, mask

pytest.importorskip("torch")
from solar.backends.minimax_h3.stage1_memory import MEMORY, H3MemoryStage1Core, with_memory


def test_memory_config():
    config = load_config(MEMORY_YAML).mutable_copy()
    baseline = load_config(EVENT).values
    for section in ("model", "checkpoint", "distributed", "train"):
        assert config[section] == baseline[section]
    for key in ("num_workers", "shuffle_buffer", "av"):
        assert config["data"][key] == baseline["data"][key]
    assert config["data"]["test_index"] == "index.memory.validation.jsonl.gz"
    assert config["validation"] == {
        **baseline["validation"],
        "sample_count": 64,
        "allow_nonmemory_fill": True,
    }
    assert validate_h3_config(config).stage == "stage1"


@pytest.mark.parametrize("objective", ["flow_matching", "anyflow_forward_map"])
@pytest.mark.parametrize("assistant", ["enabled", "null", "absent"])
def test_memory_legacy_routes(objective, assistant):
    from solar.backends.minimax_h3.runtime import _validation_schedule
    from solar.runtime import Topology

    config = legacy_stage1(MEMORY_YAML, objective)
    if assistant == "null":
        config["model"]["training_assistant"] = None
    elif assistant == "absent":
        del config["model"]["training_assistant"]
    assert validate_h3_config(config).stage == "stage1"
    topology = Topology(config["distributed"]["world_size"], 0, 8, 0, sp_size=2)
    assert _validation_schedule(config["validation"], topology)[1] == 1
    for key, value in (("event", {"enabled": True}), ("av", {"enabled": False})):
        invalid = {**config, "data": {**config["data"], key: value}}
        with pytest.raises(ConfigurationError):
            validate_h3_config(invalid)


@pytest.mark.parametrize("path,steps", [(EVENT, 2), (MEMORY_YAML, 3)])
def test_accumulation_is_limited_to_memory_pairs(path, steps):
    cfg = load_config(path).mutable_copy()
    cfg["train"].update(gradient_accumulation_steps=steps, global_batch_size=64 * steps)
    with pytest.raises(ConfigurationError, match="gradient_accumulation_steps"):
        validate_h3_config(cfg)


def layout(chunks=9, current_only=False):
    base = build_joint_layout(
        [1, 0, 1], chunks=chunks, current_only=current_only, height=2, width=2
    )
    return with_memory(base, chunks=chunks, rows_per_frame=1)


def test_original_visual_memory_edges_and_no_future_leak():
    packed = layout()
    visible = mask(packed)
    video = packed.video_indices
    roles, chunks = packed.roles[video], packed.chunks[video]
    q, k, qc, kc = roles[:, None], roles[None], chunks[:, None], chunks[None]
    expected = (
        (k == CONDITION)
        | ((q == MEMORY) & (k == MEMORY) & (qc == kc))
        | ((q == MEMORY) & (k == CLEAN) & (qc - kc >= 1) & (qc - kc < 6))
        | ((q == CLEAN) & (k == CLEAN) & (kc <= qc))
        | (np.isin(q, [CLEAN, NOISY]) & (k == MEMORY) & (qc == kc))
        | ((q == NOISY) & (k == CLEAN) & (qc - kc >= 1) & (qc - kc < 6))
        | ((q == NOISY) & (k == NOISY) & (qc == kc))
    )
    np.testing.assert_array_equal(visible[np.ix_(video, video)], expected)
    assert not (visible & (packed.chunks[None] > packed.chunks[:, None])).any()
    assert not visible[np.ix_(packed.audio_indices, np.flatnonzero(packed.roles == MEMORY))].any()
    assert (packed.positions[packed.roles == MEMORY, 0] == -1).all()
    torch = pytest.importorskip("torch")
    gpu = packed.to("cpu")
    times, _, indices = gpu.times(torch.tensor(0.3), torch.tensor(0.4))
    expanded = times[indices]
    assert (expanded[gpu.roles == MEMORY] == 1).all()


@pytest.mark.parametrize("chunk", [0, 1, 5, 8, 9])
def test_sampling_preserves_teacher_forcing_context(chunk):
    full, prefix = layout(10), layout(chunk + 1, True)

    def rows(p):
        return np.flatnonzero((p.roles == NOISY) & (p.chunks == chunk))

    fi, pi = rows(full), rows(prefix)
    np.testing.assert_array_equal(full.positions[fi], prefix.positions[pi])
    for f, p in zip(fi, pi, strict=True):
        fk, pk = np.flatnonzero(mask(full)[f]), np.flatnonzero(mask(prefix)[p])
        np.testing.assert_array_equal(full.positions[fk], prefix.positions[pk])
        np.testing.assert_array_equal(full.roles[fk], prefix.roles[pk])


@pytest.mark.parametrize("objective", ["flow_matching", "anyflow_forward_map"])
def test_memory_uses_joint_loss_and_replay_is_exact(objective):
    from solar.backends.minimax_h3.memory_data import MemoryCondition

    torch, model, original, batch = fixture(objective)
    core = H3MemoryStage1Core(
        model, original.silence, "cpu", original.train, latent_height=2, latent_width=2
    )
    expected = original.forward_loss(batch, noise_seed=9)
    torch.testing.assert_close(core.forward_loss(batch, noise_seed=9), expected, rtol=0, atol=0)
    batch.memory = MemoryCondition(
        torch.randn(24, 45, 2, 2),
        torch.eye(4).repeat(93, 1, 1),
        torch.eye(3).repeat(93, 1, 1),
        "id",
    )
    loss = core.forward_loss(batch, noise_seed=9)
    assert loss.isfinite()
    loss.backward()
    assert model.scale.grad.isfinite() and model.scale.grad.abs() > 0
    generated = core.generate(
        batch, noise_seed=9, num_inference_steps=30 if objective == "flow_matching" else 4
    )
    assert generated.video.shape == (1, 24, 47, 2, 2)
    assert generated.audio_rows.shape == (1, 526, 32)


def sample_rows():
    names = ["pano-static-60s", "sekai2-panoramic-60s", "indomain-audio-24fps"]
    return [
        IndexRow.from_mapping(
            i,
            {
                "sample_id": f"{name}/{j}",
                "key": f"{name}/{j}",
                "shard": f"{name}.tar",
                "num_frames": 158,
                "fps": 24,
                "start_frame": 0,
                "memory": {} if name in names[:2] else None,
                "metadata": {"dataset": name},
            },
        )
        for i, (name, j) in enumerate((n, j) for n in names for j in range(8))
    ]


def test_mixture_is_global_balanced_and_resumes_exactly():
    rows = sample_rows()
    sampler = MemoryMixtureSampler(rows, seed=42, dp_world_size=4)
    sources, datasets = [], []
    for cursor in range(32):
        selected = [sampler.selection(cursor, rank) for rank in range(4)]
        assert len({s[0] for s in selected}) == 1
        sources.append(selected[0][0])
        if sources[-1] == "memory":
            datasets.append(selected[0][1].values["metadata"]["dataset"])
    assert all(set(sources[i : i + 2]) == {"memory", "nonmemory"} for i in range(0, 32, 2))
    assert all(datasets[i : i + 4].count("pano-static-60s") == 3 for i in range(0, 16, 4))
    sampler.cursor = 7
    restored = MemoryMixtureSampler(rows, seed=42, dp_world_size=4)
    restored.load_state_dict(sampler.state_dict())
    assert restored.selection(restored.cursor, 2) == sampler.selection(7, 2)
    changed = MemoryMixtureSampler(rows, seed=43, dp_world_size=4)
    with pytest.raises(DataContractError):
        changed.load_state_dict(sampler.state_dict())


def test_mixture_prefetch_and_camera_retries_preserve_source_and_cursor():
    from types import SimpleNamespace

    from solar.backends.minimax_h3.artifacts import H3ArtifactBatch, H3CameraFilterError
    from solar.backends.minimax_h3.memory_sampling import H3MemoryStream

    stream = object.__new__(H3MemoryStream)
    stream.fixed_validation = False
    stream.topology = SimpleNamespace(dp_rank=0)
    stream.mixture = MemoryMixtureSampler(sample_rows(), seed=42, dp_world_size=4)
    stream.mixture.cursor = 1
    scheduled, visited = [], []
    stream._prefetch_depth = 4
    stream._shard_prefetcher = SimpleNamespace(schedule_plans=scheduled.extend)

    def read(row, plan):
        visited.append(row)
        if len(visited) == 1:
            raise H3CameraFilterError("camera guard")
        return H3ArtifactBatch(row.sample_id, plan.start_frame, "", *([None] * 8))

    stream.read_artifact = read
    actual = stream.next()
    assert stream.mixture.cursor == 2
    assert actual.sample_id == visited[1].sample_id
    assert visited[0].sample_id != visited[1].sample_id
    assert visited[0].values["metadata"] == visited[1].values["metadata"]
    assert [p.sample_id for p in scheduled] == [
        stream.mixture.selection(i, 0)[1].sample_id for i in range(1, 5)
    ]


def memory_model_inputs(torch):
    packed = layout(2).to("cpu")
    generator = torch.Generator().manual_seed(17)
    times, _, indices = packed.times(torch.tensor(0.4), torch.tensor(0.6))
    return packed, dict(
        hidden_states=torch.randn(1, len(packed.video_indices), 96, generator=generator),
        audio_hidden_states=torch.randn(1, len(packed.audio_indices), 32, generator=generator),
        encoder_hidden_states=torch.randn(1, 3, 5120, generator=generator),
        timestep=times,
        timestep_indices=indices,
        attention_mask=packed.plan,
        return_dict=False,
        **packed.transformer_kwargs(),
    )


def test_real_transformer_memory_causality_and_av_gradients():
    from tests.backends.minimax_h3.test_event_stage1 import tiny_model

    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    model = tiny_model(torch)
    model.event_enabled = False
    packed, kwargs = memory_model_inputs(torch)
    outputs = model(**kwargs)
    altered = kwargs["hidden_states"].clone()
    selected = (packed.roles[packed.video_indices] == MEMORY) & (
        packed.chunks[packed.video_indices] == 1
    )
    altered[:, selected] += 10
    changed = model(**{**kwargs, "hidden_states": altered})
    for indices, first, second in zip(
        (packed.video_indices, packed.audio_indices), outputs, changed, strict=True
    ):
        early = packed.chunks[indices] < 1
        torch.testing.assert_close(first[:, early], second[:, early], rtol=0, atol=0)
        current = (packed.chunks[indices] == 1) & (packed.roles[indices] == NOISY)
        assert not torch.equal(first[:, current], second[:, current])
    sum(x.square().mean() for x in outputs).backward()
    assert model.proj_out.weight.grad.abs().sum() > 0
    assert model.audio_proj_out.weight.grad.abs().sum() > 0


def _memory_sp_worker(rank, rendezvous):
    from tests.backends.minimax_h3 import test_event_stage1 as harness

    original_inputs, original_model = harness.model_inputs, harness.tiny_model

    def inputs(torch, present=True):
        return memory_model_inputs(torch) if present else original_inputs(torch, False)

    def model(torch):
        value = original_model(torch)
        value.event_enabled = False
        return value

    harness.model_inputs, harness.tiny_model = inputs, model
    harness._sp_worker(rank, rendezvous)


def test_memory_and_replay_sp2_outputs_and_gradients_match_sp1(tmp_path):
    import torch

    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    if not torch.distributed.is_gloo_available():
        pytest.skip("CPU distributed backend unavailable")
    torch.multiprocessing.spawn(_memory_sp_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
