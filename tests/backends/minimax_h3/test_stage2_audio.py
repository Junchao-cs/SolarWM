"""Stage2 joint rollout/replay, score objectives, and isolated opt-in routing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from solar.config import load_config
from solar.errors import ConfigurationError
from tests.backends.minimax_h3.audio_recipes import cfg_adapter

EXAMPLE = Path(__file__).resolve().parents[3] / (
    "configs/solar_wm_audio/minimax_h3/stage2-158f-audio-lora384-sp4.yaml"
)


def configuration():
    return load_config(EXAMPLE).mutable_copy()


def fixture(*, attention=False):
    torch = pytest.importorskip("torch")
    from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.video_scale = torch.nn.Parameter(torch.tensor(0.01))
            self.audio_scale = torch.nn.Parameter(torch.tensor(0.02))
            self.calls = []

        @staticmethod
        def rope(positions):
            phase = positions.sum(-1)[:, None].float() * torch.linspace(0.001, 0.1, 64)
            return phase.cos(), phase.sin()

        @staticmethod
        def rotate(x, c, s):
            a, b = x[..., :64], x[..., 64:]
            c, s = c[None, :, None], s[None, :, None]
            return torch.cat((a * c - b * s, a * s + b * c), -1)

        def forward(self, **kw):
            video, audio = kw["hidden_states"], kw["audio_hidden_states"]
            self.calls.append((torch.is_grad_enabled(), kw))
            if not attention:
                return self.video_scale * video, self.audio_scale * audio
            control = kw["sgf_attention"].prepare_rotaries(self.rope)
            packed = torch.zeros(1, len(kw["token_tags"]), 128)
            packed[:, kw["video_indices"], :96] = video
            packed[:, kw["audio_indices"], :32] = audio
            packed[:, kw["text_indices"]] = kw["encoder_hidden_states"][..., :128].float()
            times = kw["timestep"][kw["timestep_indices"]]
            packed = packed * (0.5 + times[None, :, None])
            for layer in range(2):

                def attend(q, k, v):
                    return torch.nn.functional.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                    ).transpose(1, 2)

                output = control.attend(
                    packed[:, :, None] * 0.1,
                    packed[:, :, None] * 0.1,
                    packed[:, :, None],
                    layer=layer,
                    apply_rotary=self.rotate,
                    attend=attend,
                )
                packed = packed + output[:, :, 0] * 0.1
            return (
                self.video_scale * packed[:, kw["video_indices"], :96],
                self.audio_scale * packed[:, kw["audio_indices"], :32],
            )

    model = Model()
    config = configuration()
    core = H3JointSGFCore(
        model,
        torch.zeros(2, 32, 263),
        "cpu",
        config["train"],
        camera_translation_transform=config["model"]["camera_translation_transform"],
        latent_height=2,
        latent_width=2,
    )
    batch = SimpleNamespace(
        target_latents=torch.randn(24, 47, 2, 2),
        anchor_latents=torch.randn(24, 1, 2, 2),
        prompt_embeds=torch.zeros(3, 5120, dtype=torch.bfloat16),
        text_token_tags=torch.tensor([1, 0, 1]),
        camera_viewmats=torch.eye(4).repeat(47, 1, 1),
        camera_K=torch.eye(3).repeat(47, 1, 1),
        has_audio=True,
        audio_latents=torch.randn(2, 32, 263).to(torch.bfloat16),
        audio_valid_fraction=torch.ones(263),
    )
    batch.camera_viewmats[:, 0, 3] = torch.arange(47) * 0.01
    return torch, model, core, batch


@pytest.mark.parametrize("planned", [False, True])
def test_sgf_camera_translation_is_shared_by_rollout_replay_and_scores(monkeypatch, planned):
    from solar.backends.minimax_h3 import stage2_audio_attention as attention
    from solar.backends.minimax_h3.stage2_runtime import H3SGFTrainingRuntime

    torch, model, _, batch = fixture(attention=True)
    _, teacher, _, _ = fixture()
    _, critic, _, _ = fixture()
    runtime = H3SGFTrainingRuntime.__new__(H3SGFTrainingRuntime)
    runtime.config = configuration()
    runtime.train_cfg = runtime.config["train"]
    runtime.model, runtime.silence, runtime.device = model, torch.zeros(2, 32, 263), "cpu"
    core = runtime._make_core()
    assert core.camera_translation_transform == "linear_d32"
    core.latent_height = core.latent_width = 2
    monkeypatch.setattr(attention, "_PLAN_ENABLED", planned)
    if planned:
        fn, key = "prope_matrices", "translation_transform"
    else:
        fn, key = "prope_qkv_separate", "camera_translation_transform"
    seen = []
    original = getattr(attention, fn)

    def record(*args, **kwargs):
        seen.append(kwargs.get(key))
        return original(*args, **kwargs)

    monkeypatch.setattr(attention, fn, record)
    batch.camera_viewmats[:, 0, 3] = torch.linspace(0, 32, 47)
    inputs = core.prepare_inputs(batch)
    rollout = core.rollout(inputs, exit_index=2, generator=torch.Generator().manual_seed(8))
    assert set(seen) == {"linear_d32"}
    seen.clear()
    replay = core.replay(inputs, rollout)
    assert set(seen) == {"linear_d32"}
    for x, ref in zip(replay, rollout.clean, strict=True):
        torch.testing.assert_close(x, ref[:, :, : x.shape[2]], rtol=2e-5, atol=2e-6)
    core.student_loss(inputs, rollout, teacher, critic)[0].backward()
    core.critic_loss(inputs, rollout, critic)[0].backward()
    for score in (teacher, critic):
        assert score.calls
        for _, kwargs in score.calls:
            assert kwargs["prope_kwargs"]["camera_translation_transform"] == "linear_d32"


def test_audio_config_and_video_route_are_distinct():
    from solar.backends.minimax_h3.config import validate_h3_config
    from solar.backends.minimax_h3.runtime import H3TrainingRuntime
    from solar.backends.minimax_h3.stage2 import H3SGFCore
    from solar.backends.minimax_h3.stage2_audio import H3JointSGFCore
    from solar.backends.minimax_h3.stage2_runtime import H3SGFTrainingRuntime

    torch = pytest.importorskip("torch")
    config = configuration()
    assert validate_h3_config(config).stage == "stage2"
    assert config["distributed"]["world_size"] == 256
    assert config["distributed"]["sequence_parallel_size"] == 4
    assert config["train"]["global_batch_size"] == 64
    assert config["train"]["speedup"] is True
    assert config["train"]["audio_loss_weight"] == 1.0
    assert config["model"]["training_assistant"] is None
    assert config["model"]["critic_training_assistant"] is None
    assert config["train"]["critic_warmup_steps"] == 0
    assert config["train"]["critic_warmup_min"] == 25
    assert config["train"]["critic_warmup_max"] == 75
    assert config["train"]["audio_ramp_student_steps"] == 50
    assert config["train"]["gt_prefix_prob"] == 0.0
    assert config["train"]["local_window_camera"] is False
    assert "inverse_cfg" not in config["train"]
    assert config["validation"]["sample_count"] == 128
    assert config["validation"]["num_inference_steps"] == 4
    assert config["validation"]["validate_every_steps"] == 200
    assert config["validation"]["smoke_step"] == 20
    instance = H3SGFTrainingRuntime.__new__(H3SGFTrainingRuntime)
    instance.config, instance.train_cfg = config, config["train"]
    instance.model, instance.silence, instance.device = object(), torch.zeros(2, 32, 263), "cpu"
    core = instance._make_core()
    assert isinstance(core, H3JointSGFCore)
    assert core.camera_translation_transform == "linear_d32"
    assert core.student_sink_video_latents == 3
    assert core.local_window_camera is False
    # Existing configs without a sink still use the original W6 behavior.
    del config["train"]["student_sink_video_latents"]
    config["model"]["camera_translation_transform"] = "logd4"
    legacy = instance._make_core()
    assert legacy.student_sink_video_latents == 0
    assert legacy.camera_translation_transform == "logd4"
    config["data"]["av"]["enabled"] = False
    assert isinstance(instance._make_core(), H3SGFCore)
    assert H3SGFTrainingRuntime._make_core is not H3TrainingRuntime._make_core


@pytest.mark.parametrize(
    "change", ["assistant", "missing-role", "stage", "batch", "silence", "sp", "event"]
)
def test_invalid_joint_stage2_configuration_is_rejected(change):
    from solar.backends.minimax_h3.config import validate_h3_config

    config = configuration()
    if change == "assistant":
        config["model"]["training_assistant"] = cfg_adapter()
    elif change == "missing-role":
        del config["checkpoint"]["initialization"]["critic"]
    elif change == "stage":
        config["checkpoint"]["initialization"]["teacher"]["stage"] = "stage1"
    elif change == "batch":
        config["train"]["global_batch_size"] = 128
    elif change == "silence":
        config["train"]["audio_condition_policy"] = "fixed_noised_silence_per_rollout"
    elif change == "sp":
        config["distributed"]["sequence_parallel_size"] = 2
    else:
        config["data"]["event"] = {"enabled": True}
    with pytest.raises(ConfigurationError):
        validate_h3_config(config)


@pytest.mark.parametrize("exit_index", range(4))
def test_multilayer_raw_cache_matches_parallel_replay_and_has_gradients(exit_index):
    torch, model, core, batch = fixture(attention=True)
    inputs = core.prepare_inputs(batch)
    rollout = core.rollout(
        inputs, exit_index=exit_index, generator=torch.Generator().manual_seed(12)
    )
    assert [x.shape[2] for x in rollout.clean] == [50, 283]
    assert len(model.calls) == 50 and all(not grad for grad, _ in model.calls)
    # The no-grad commit carries both modalities at clean t=1, and cache is cleared.
    for _, kw in model.calls[4::5]:
        layout = kw["sgf_attention"].layout.packed
        assert bool((kw["timestep"][kw["timestep_indices"]][layout.audio_indices] == 1).all())
        assert kw["sgf_attention"].cache.layers == {}
        assert kw["sgf_attention"].cache.sink == {}
    replay = core.replay(inputs, rollout)
    torch.testing.assert_close(replay[0], rollout.clean[0][:, :, :47], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(replay[1], rollout.clean[1][:, :, :263], rtol=2e-5, atol=2e-6)
    assert not any(x.requires_grad for x in (*rollout.clean, *rollout.noisy))
    sum(x.square().mean() for x in replay).backward()
    assert model.video_scale.grad != 0 and model.audio_scale.grad != 0


def test_generation_does_not_read_ground_truth_audio_and_is_deterministic():
    torch, _, core, batch = fixture()
    for name in ("target_latents", "has_audio", "audio_latents", "audio_valid_fraction"):
        delattr(batch, name)
    first = core.generate(batch, noise_seed=7, num_inference_steps=4)
    second = core.generate(batch, noise_seed=7, num_inference_steps=4)
    assert first.video.shape == (1, 24, 47, 2, 2)
    assert first.audio_rows.shape == (1, 526, 32)
    torch.testing.assert_close(first.video, second.video, rtol=0, atol=0)
    torch.testing.assert_close(first.audio_rows, second.audio_rows, rtol=0, atol=0)
    with pytest.raises(ValueError, match="four"):
        core.generate(batch, noise_seed=7, num_inference_steps=30)


@pytest.mark.parametrize("present", [True, False])
def test_student_and_critic_losses_are_isolated_and_use_generated_audio(present):
    torch, student, core, batch = fixture()
    _, critic, _, _ = fixture()
    _, teacher, _, _ = fixture()
    with torch.no_grad():
        teacher.video_scale.fill_(0.04)
        teacher.audio_scale.fill_(0.06)
    teacher.requires_grad_(False)
    if not present:
        batch.has_audio, batch.audio_latents, batch.audio_valid_fraction = False, None, None
    valid = core.audio_validity(batch)
    inputs = core.prepare_inputs(batch)
    rollout = core.rollout(inputs, exit_index=2)
    losses = core.student_loss(inputs, rollout, teacher, critic, audio_valid=valid, audio_scale=2)
    torch.testing.assert_close(losses[0], losses[1] + 2.0 * losses[2])
    losses[0].backward()
    assert student.video_scale.grad != 0
    assert bool(student.audio_scale.grad != 0) == present
    assert all(p.grad is None for p in (*critic.parameters(), *teacher.parameters()))
    student.zero_grad(set_to_none=True)
    # A second view of the same generated sample must ignore recorded audio values.
    if present:
        batch.audio_latents.fill_(123)
    state = torch.get_rng_state()
    losses = core.critic_loss(inputs, rollout, critic, audio_valid=valid, audio_scale=2)
    torch.set_rng_state(state)
    clean = core.replay(inputs, rollout)
    noisy, noise, times = core.score_inputs(clean)
    velocity = core.score_forward(critic, inputs, noisy, times)
    torch.testing.assert_close(losses[1], (velocity[0] - (clean[0] - noise[0])).square().mean())
    expected_audio = (
        (velocity[1] - (clean[1] - noise[1])).square().mean() if present else torch.tensor(0.0)
    )
    torch.testing.assert_close(losses[2], expected_audio)
    losses[0].backward()
    assert critic.video_scale.grad != 0
    assert bool(critic.audio_scale.grad != 0) == present
    assert all(p.grad is None for p in (*student.parameters(), *teacher.parameters()))


def test_fractional_audio_validity_excludes_invalid_slots():
    torch, _, core, batch = fixture()
    _, critic, _, _ = fixture()
    batch.audio_valid_fraction[:] = 0
    batch.audio_valid_fraction[:2] = torch.tensor([0.25, 1.0])
    valid = core.audio_validity(batch)
    inputs = core.prepare_inputs(batch)
    rollout = core.rollout(inputs, exit_index=1)
    state = torch.get_rng_state()
    _, _, loss = core.critic_loss(inputs, rollout, critic, audio_valid=valid, audio_scale=1)
    torch.set_rng_state(state)
    clean = core.replay(inputs, rollout)
    noisy, noise, times = core.score_inputs(clean)
    pred = core.score_forward(critic, inputs, noisy, times)[1]
    residual = (pred - (clean[1] - noise[1])).square().mean((0, 1, 3))
    torch.testing.assert_close(loss, (residual[0] * 0.25 + residual[1]) / 1.25)


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("gt_chunks", [0, 2])
def test_video_sink_is_extra_only_after_eviction(monkeypatch, planned, gt_chunks):
    from solar.backends.minimax_h3 import stage2_audio_attention as attn
    from solar.backends.minimax_h3.joint_layout import audio_edge

    torch, model, core, batch = fixture(attention=True)
    monkeypatch.setattr(attn, "_PLAN_ENABLED", planned)
    monkeypatch.setattr(attn, "_KV_WINDOW", planned)
    monkeypatch.setattr(attn, "_PIECES", planned)
    inputs = core.prepare_inputs(batch)

    def run(n):
        core.student_sink_video_latents = n
        return core.rollout(
            inputs,
            exit_index=2,
            prefix_chunks=gt_chunks,
            generator=torch.Generator().manual_seed(130),
        )

    plain = run(0)
    retained = run(3)
    for a, b, end in zip(plain.clean, retained.clean, (30, audio_edge(6)), strict=True):
        torch.testing.assert_close(a[:, :, :end], b[:, :, :end], rtol=0, atol=0)
        assert (a[:, :, end:] - b[:, :, end:]).abs().max() > 0
    replay = core.replay(inputs, retained)
    for x, ref, skip in zip(
        replay, retained.clean, (gt_chunks * 5, audio_edge(gt_chunks)), strict=True
    ):
        torch.testing.assert_close(
            x[:, :, skip:], ref[:, :, skip : x.shape[2]], rtol=2e-5, atol=2e-6
        )
    if gt_chunks:
        torch.testing.assert_close(retained.clean[0][:, :, :3], batch.target_latents[None, :, :3])
    sum(x.float().sum() for x in replay).backward()
    assert model.video_scale.grad is not None


def test_sink_config_requires_explicit_video_latent_count():
    from solar.backends.minimax_h3.config import validate_h3_config

    config = configuration()
    for value in (0, 3):
        config["train"]["student_sink_video_latents"] = value
        validate_h3_config(config)
    for value in (True, "3", 4, -1):
        config["train"]["student_sink_video_latents"] = value
        with pytest.raises(ConfigurationError, match="student_sink_video_latents"):
            validate_h3_config(config)
