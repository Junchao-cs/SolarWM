"""Install the Standard DiT kernels once in the inference worker."""
_installed = False


def configure_worker():
    global _installed
    import torch
    if torch.cuda.get_device_capability()[0] != 10:
        raise ValueError("Standard acceleration requires the validated SM100 GPU family")
    if _installed:
        return
    from . import engine
    from ..acceleration.attention import fa4_backend
    from ..acceleration.graph import resident_prefix
    from ..acceleration.operators import (
        adaln, layout_variant, merged_ffn, output_schedule, qkvo_merge,
        refresh_variant, value_schedule,
    )
    fa4_backend.install()
    merged_ffn.install()
    original = resident_prefix.transform
    def layout(*args):
        return layout_variant.transform(original, *args)
    def refresh(*args):
        return refresh_variant.transform(layout, *args)
    resident_prefix.transform = refresh
    qkvo_merge.install()
    output_schedule.install()
    value_schedule.install()
    adaln.install()
    constructor = engine.Engine.__init__
    def initialize(self, *args, **kwargs):
        precision = torch.backends.cuda.matmul.fp32_precision
        try:
            constructor(self, *args, **kwargs)
        finally:
            torch.backends.cuda.matmul.fp32_precision = precision
    engine.Engine.__init__ = initialize
    _installed = True
