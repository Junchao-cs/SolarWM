"""Temporarily rebase only the active video window; never translate the image anchor."""
from contextlib import contextmanager


@contextmanager
def local_window(views, index):
    import torch
    if index <= 5:
        yield
        return
    start, stop = 1 + (index - 5) * 5, 1 + (index + 1) * 5
    if (views.ndim != 4 or views.shape[0] != 1 or tuple(views.shape[-2:]) != (4, 4)
            or views.dtype != torch.float32 or views.shape[1] < stop or views.requires_grad):
        raise ValueError("complete B1 FP32 inference camera table required")
    window = views[:, start:stop]
    first = window[:, 0]
    origin = -(first[:, :3, :3].transpose(-1, -2) @ first[:, :3, 3:4])
    translations = window[..., :3, 3]
    original = translations.clone()
    try:
        translations.add_((window[..., :3, :3] @ origin[:, None]).squeeze(-1))
        yield
    finally:
        translations.copy_(original)
