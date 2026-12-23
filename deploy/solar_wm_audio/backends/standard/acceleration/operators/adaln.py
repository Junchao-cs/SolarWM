"""Cache low-cardinality timestep projections, not noisy features."""

import torch

from solar.backends.minimax_h3.model import MINIMAX_H3_MODALITY_NUM, get_parameter_dtype


class TimeTable:
    def __init__(self, model):
        self.model = model
        self.steps = {}

    def lookup(self, step, layout, times):
        if step not in self.steps:
            t, _, ids = layout.times(*times)
            temb = self.model._time_condition(t, None, parameter_dtype=get_parameter_dtype)
            # Text, anchor, current video and audio occupy contiguous intervals.
            boundaries = [
                0,
                len(layout.text_indices),
                len(layout.text_indices) + 1008,
                len(layout.tags) - 2 * layout.noisy_audio_steps,
            ]
            channels = tuple(ids[j].item() for j in boundaries)
            mod = torch.stack(
                [torch.stack(b.adaln_proj(temb)) for b in self.model.transformer_blocks]
            )
            # Preserve each step's original embedding batch and rounding. Expose
            # two fixed modality groups even when their time values coincide.
            rows = [
                t * MINIMAX_H3_MODALITY_NUM + i
                for t in channels[2:]
                for i in range(MINIMAX_H3_MODALITY_NUM)
            ]
            suffix = mod.index_select(2, ids.new_tensor(rows).long())
            self.steps[step] = (temb, mod if step == 0 else None, channels, suffix)
        return self.steps[step]

    def for_rows(self, step, layout, times, prefix, local):
        temb, modulation, channels, suffix = self.lookup(step, layout, times)
        n = len(layout.text_indices)
        if prefix:
            sizes, tags, pair = (n, 1008), layout.tags[: n + 1008], channels[:2]
        else:
            sizes, tags, pair = (
                (5040, 2 * layout.noisy_audio_steps),
                layout.tags[n + 1008 :],
                channels[2:],
            )
        ids = torch.cat(
            [tags.new_full((count,), val) for count, val in zip(sizes, pair, strict=True)]
        )
        index = ids[local].long()
        if not prefix:
            modulation = suffix
            ids = torch.arange(len(tags), device=tags.device).ge(5040).long()
        return temb, modulation, index, ids[local] * MINIMAX_H3_MODALITY_NUM + tags[local]
