"""Model construction and shared, unpadded inputs for both backends."""

import torch
from safetensors.torch import load_file


def load(cfg, checkpoint, device):
    from solar.backends.minimax_h3.lora import inject_h3_lora
    from solar.backends.minimax_h3.optional import load_transformer
    from solar.backends.minimax_h3.runtime import _base_model_load_receipt
    from solar.backends.minimax_h3.stage_scope import set_stage
    from solar.backends.minimax_h3.weights import load_initial_weights

    set_stage("stage2")
    mc = cfg["model"]
    base = load_transformer(mc, device=device).transformer
    model, lora = inject_h3_lora(
        base, mc["adapter"], base_identity=_base_model_load_receipt(mc, base)
    )
    receipt = load_initial_weights(
        dict(
            path=str(checkpoint.resolve(strict=True)),
            stage="stage2",
            weight_source="ema",
            require_audio=True,
            student_sink_video_latents=3,
            local_window_camera=False,
        ),
        lora,
        expected_camera_translation_transform="linear_d32",
    )
    model.eval().requires_grad_(False)
    return model, receipt


def inputs(path, chunks, generator, device, step):
    from solar.backends.minimax_h3.distributed import broadcast_sp_tensor
    from solar.backends.minimax_h3.layout import patchify_video
    from solar.backends.minimax_h3.stage1_audio import JointInputs
    from solar.backends.minimax_h3.torch_flow import scale_noise

    data = load_file(str(path), device="cpu")
    prompt, tags = data["prompt_embeds"], data["text_token_tags"]
    if prompt.ndim == 2:
        prompt = prompt.unsqueeze(0)
    anchor = data["anchor_latents"]
    if anchor.ndim == 4:
        anchor = anchor.unsqueeze(0)
    if (
        prompt.shape != (1, len(tags), 5120)
        or tags.ndim != 1
        or not set(tags.tolist()) <= {0, 1}
        or anchor.shape != (1, 24, 1, 48, 84)
        or not all(torch.isfinite(x).all() for x in data.values())
    ):
        raise ValueError("Invalid H3 condition")
    n = 5 * chunks
    k = data["K"][:n].float()
    if "viewmats" in data:
        v = data["viewmats"][:n].float()
    else:
        if step is None:
            raise ValueError("Missing viewmats; supply --camera-step for a synthetic track")
        v = torch.eye(4).repeat(n, 1, 1)
        v[:, 2, 3] = -step * torch.arange(n)
    if v.shape != (n, 4, 4) or k.shape != (n, 3, 3):
        raise ValueError("Need one view and intrinsics matrix per generated latent")

    def with_anchor(t):
        return torch.cat((t[:1], t)).unsqueeze(0).to(device)

    noise = torch.randn(anchor.shape, device=device, generator=generator)
    broadcast_sp_tensor(noise)
    anchor = scale_noise(anchor.to(device).float(), noise, 0.999)
    return JointInputs(
        prompt.to(device, torch.bfloat16),
        tags.to(device, torch.long),
        patchify_video(anchor),
        with_anchor(v),
        with_anchor(k),
    )
