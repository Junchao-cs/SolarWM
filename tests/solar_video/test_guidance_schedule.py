"""Time-dependent guidance and segmented bidirectional flow matching."""

from dataclasses import replace

import pytest
import torch

from solar.backends.solar_video.modeling.layout import SegmentSpec
from solar.backends.solar_video.training import Stage0p5Core
from solar.backends.solar_video.training.objectives import (
    scheduled_inverse_cfg,
    unconditional_prompt,
)
from tests.solar_video.test_t2va_mixed_training import (
    _make_dual_samples,
    _make_fp32_stage0p5_model,
)


def test_constant_inverse_cfg_uses_legacy_threshold() -> None:
    cond = torch.tensor([6.0], dtype=torch.bfloat16)
    uc = torch.tensor([2.0], dtype=torch.bfloat16)
    levels = torch.tensor([0.0, 0.149, 0.15, 0.8])
    corrected = scheduled_inverse_cfg(cond, uc, levels, scale=4)
    torch.testing.assert_close(corrected, torch.tensor([6.0, 6.0, 3.0, 3.0]))
    torch.testing.assert_close(scheduled_inverse_cfg(cond, uc, 0.1, scale=4), cond.float())
    with pytest.raises(ValueError, match="schedule"):
        scheduled_inverse_cfg(cond, uc, 0.5, scale=2, schedule="unknown")


def test_dynamic_inverse_cfg_interpolates_independently_per_token() -> None:
    cond = torch.full((1, 4, 3), 6.0, requires_grad=True)
    uc = torch.full_like(cond, 2.0, requires_grad=True)
    levels = torch.tensor([0.0, 0.125, 0.5, 1.0]).view(1, 4, 1)
    scales = torch.tensor([1.0, 1.5, 3.0, 5.0]).view(1, 4, 1)
    out = scheduled_inverse_cfg(cond, uc, levels, scale=5, schedule="sigma")
    torch.testing.assert_close(out, 2 + 4 / scales.expand_as(cond))
    out.sum().backward()
    torch.testing.assert_close(cond.grad, scales.reciprocal().expand_as(cond))
    assert uc.grad is None
    off = scheduled_inverse_cfg(cond, uc, 1.0, scale=1, schedule="sigma")
    torch.testing.assert_close(off, cond)


@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("has_anchor", [True, False])
def test_unconditional_prompt_replaces_each_caption(batched: bool, has_anchor: bool) -> None:
    spec = SegmentSpec((3, 7, 10), (15, 37, 55), (4, 2, 1), has_anchor)
    prompt = torch.arange(14).view(7, 2).float()
    if batched:
        prompt = prompt.unsqueeze(0)
    tags = torch.tensor([1, 0, 0, 1, 1, 1, 1]) if has_anchor else torch.ones(7, dtype=torch.long)
    empty = torch.full((1, 2), -1.0)
    uc, uc_tags, uc_spec = unconditional_prompt(
        prompt, tags, spec, image_only=has_anchor, empty_prompt=empty, empty_tags=torch.tensor([1])
    )
    expected = (
        torch.cat((prompt.reshape(-1, 2)[:3], empty, empty)) if has_anchor else empty.repeat(3, 1)
    )
    assert uc.ndim == prompt.ndim
    torch.testing.assert_close(uc.reshape(-1, 2), expected)
    assert uc_tags.tolist() == ([1, 0, 0, 1, 1] if has_anchor else [1, 1, 1])
    assert uc_spec == replace(spec, text_lengths=(3 if has_anchor else 1, 1, 1))
    with pytest.raises(ValueError, match="cached empty"):
        unconditional_prompt(
            prompt, tags, spec, image_only=has_anchor, empty_prompt=None, empty_tags=None
        )


@pytest.mark.parametrize("drop_prob", [0.0, 1.0])
def test_stage0p5_mixed_segmented_packing_matches_separate_losses(drop_prob: float) -> None:
    model, lora = _make_fp32_stage0p5_model()
    core = Stage0p5Core(
        model,
        torch.zeros(2, 32, 263),
        torch.device("cpu"),
        latent_height=4,
        latent_width=4,
        inverse_cfg_enabled=True,
        inverse_cfg_audio_scale=2.0,
        inverse_cfg_schedule="sigma",
        inverse_cfg_drop_text_prob=drop_prob,
        uncond_prompt_embeds=torch.zeros(1, 32),
        uncond_text_token_tags=torch.ones(1, dtype=torch.long),
    )
    originals = _make_dual_samples()
    specs = [
        SegmentSpec((3, 7), (15, 37), (4, 1)),
        SegmentSpec((5, 12), (28, 65), (2, 2), False),
    ]
    samples = [replace(s, segments=spec) for s, spec in zip(originals[:2], specs, strict=True)]
    seeds = [11, 22]
    separate = torch.stack(
        [core.forward_loss(s, noise_seed=seed) for s, seed in zip(samples, seeds, strict=True)]
    ).mean()
    separate.backward()
    grads = [p.grad.detach().clone() for p in lora.parameters]
    model.zero_grad(set_to_none=True)
    packed = core.forward_packed_loss(samples, sample_noise_seeds=seeds, pad_to_tokens=384)
    torch.testing.assert_close(packed, separate)
    packed.backward()
    for param, reference in zip(lora.parameters, grads, strict=True):
        torch.testing.assert_close(param.grad, reference, atol=1e-4, rtol=1e-4)
    for sample, spec in zip(samples, specs, strict=True):
        generated = core.generate(sample, num_inference_steps=1)
        assert generated.video.shape[2] == spec.video_ends[-1]
        assert generated.audio.shape[-1] == spec.audio_ends[-1]
    with pytest.raises(ValueError, match="decode_latents"):
        core.generate(samples[0], decode_latents=12)

    tags = samples[0].text_token_tags
    shifted = replace(specs[0], audio_ends=(17, 37))
    first = core.layout(tags, num_latents=7, audio_steps=37, segments=specs[0])
    second = core.layout(tags, num_latents=7, audio_steps=37, segments=shifted)
    assert first is not second
    assert core.packed_layout([(tags, 7, 37, True, specs[0])]) is not core.packed_layout(
        [(tags, 7, 37, True, shifted)]
    )


def test_inverse_cfg_config_and_stage1_schedule_validation() -> None:
    """Check schedule parsing, null audio scale and invalid numeric fields."""
    import copy

    import yaml

    from solar.backends.solar_video.config import validate_config
    from solar.backends.solar_video.training import Stage1Core
    from solar.backends.solar_video.training.trainer import _build_stage_core
    from solar.errors import ConfigurationError
    from tests.solar_video.recipes import H3_RECIPES

    model, _ = _make_fp32_stage0p5_model()
    silence = torch.zeros(2, 32, 263)

    # Stage1Core must reject invalid schedule at init and normalize casing/whitespace like Stage0p5:
    with pytest.raises(ValueError, match="schedule"):
        Stage1Core(
            model,
            silence,
            torch.device("cpu"),
            {
                "stage": "stage1",
                "inverse_cfg": {"enabled": True, "schedule": "bogus", "scale": 3.5},
            },
            latent_height=4,
            latent_width=4,
        )
    core = Stage1Core(
        model,
        silence,
        torch.device("cpu"),
        {
            "stage": "stage1",
            "inverse_cfg": {
                "enabled": True,
                "schedule": " SIGMA ",
                "scale": 3.5,
                "audio_scale": None,
            },
        },
        latent_height=4,
        latent_width=4,
    )
    assert core.inverse_cfg_schedule == "sigma"
    assert core.inverse_cfg_audio_scale == 3.5

    # Config validation and Stage 0.5 must inherit an omitted audio scale
    # and reject booleans / non-numeric values with ConfigurationError:
    base_cfg = yaml.safe_load(
        (H3_RECIPES / "stage0p5-varlen-inversecfg-audio-lora384-sp2.yaml").read_text(
            encoding="utf-8"
        )
    )
    cfg_null_audio = copy.deepcopy(base_cfg)
    cfg_null_audio["train"]["inverse_cfg"]["audio_scale"] = None
    validate_config(cfg_null_audio)
    built = _build_stage_core(
        cfg_null_audio,
        model=model,
        silence=silence,
        device=torch.device("cpu"),
        uncond_cache=(torch.zeros(1, 32), torch.ones(1, dtype=torch.long)),
    )
    assert built.inverse_cfg_audio_scale == float(cfg_null_audio["train"]["inverse_cfg"]["scale"])

    for field, bad_val in (
        ("audio_scale", True),
        ("audio_scale", "bad"),
        ("sigma_min", False),
        ("sigma_min", None),
        ("drop_text_prob", False),
        ("drop_text_prob", "bad"),
    ):
        bad_cfg = copy.deepcopy(base_cfg)
        bad_cfg["train"]["inverse_cfg"][field] = bad_val
        with pytest.raises(ConfigurationError):
            validate_config(bad_cfg)
