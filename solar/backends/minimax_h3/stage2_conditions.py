"""Stage1 Event and Memory visibility on the Stage2 joint AV sampler."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch

from .layout import patchify_video
from .memory_stage2_rollout import OnlineMemory
from .sgf_attention import _cat_rotary, _slice_rotary
from .stage1_audio import JointInputs
from .stage1_memory import MEMORY, H3MemoryStage1Core, MemoryInputs
from .stage2_audio import H3JointSGFCore
from .stage2_audio_attention import JointSGFAttention
from .torch_prope import prope_qkv_separate


@dataclass(frozen=True, kw_only=True)
class OnlineMemoryInputs(JointInputs):
    memory: OnlineMemory


class H3ConditionedSGFCore(H3MemoryStage1Core, H3JointSGFCore):
    """Use Stage1's per-sample conditions and Stage2's four-step generation and KV cache."""

    def student_forward(self, inputs, noisy, times, **kwargs):
        result = super().student_forward(inputs, noisy, times, **kwargs)
        if isinstance(inputs, OnlineMemoryInputs) and kwargs.get("commit_cache"):
            # The cache write replays the selected clean prediction at t=1.
            inputs.memory.commit(noisy[0], kwargs["chunk_index"], kwargs["cache"])
        return result

    def _condition_chunk(self, inputs, spec):
        _, chunk, _, stop = spec.segments[-1]
        layout = spec.packed
        rows = spec.rows_per_frame
        bank = None
        if isinstance(inputs, OnlineMemoryInputs):
            selected = inputs.memory.select(chunk)
            if not len(selected):
                return super()._condition_chunk(inputs, spec)
            bank = inputs.memory.bank.gather(selected, inputs.anchor)
            # Camera slot zero belongs to the anchor. Keep all rollout slots unchanged.
            ids = torch.as_tensor(selected, device=inputs.views.device) + 1

            def append_selected(table):
                return torch.cat((table, table.index_select(1, ids)), 1)

            inputs = replace(
                inputs,
                views=append_selected(inputs.views),
                intrinsics=append_selected(inputs.intrinsics),
            )
        elif isinstance(inputs, MemoryInputs):
            # Stage1 cameras are [anchor, 45 bank frames, 50 rollout frames].
            # Keep the SGF camera table intact and append only the current bank.
            start = chunk * 5
            count = 5 if chunk < 9 else 0

            def cameras(x):
                return torch.cat((x[:, :1], x[:, 46:], x[:, 1 + start : 1 + start + count]), 1)

            inputs = replace(
                inputs, views=cameras(inputs.views), intrinsics=cameras(inputs.intrinsics)
            )
            if not count:
                return super()._condition_chunk(inputs, spec)
            bank = inputs.bank[:, :, start : start + count]

        if bank is not None:
            count = bank.shape[2]
            inputs = replace(inputs, anchor=torch.cat((inputs.anchor, patchify_video(bank)), 1))
            anchor = layout.video_indices[:rows]
            length = count * rows
            extra = torch.arange(stop, stop + length, device=self.device)
            video = torch.cat((anchor, extra, layout.video_indices[rows:]))
            positions = layout.positions[anchor].repeat(count, 1)
            positions[:, 0] = -1
            tags = layout.tags[anchor].repeat(count)
            end = inputs.views.shape[1]
            frames = torch.arange(end - count, end, device=self.device).repeat_interleave(rows)
            layout = replace(
                layout,
                video_indices=video,
                camera_indices=video,
                camera_frames=torch.cat(
                    (layout.camera_frames[:rows], frames, layout.camera_frames[rows:])
                ),
                condition_video_rows=rows + length,
            )
            role = MEMORY
        elif inputs.event_hidden is not None and chunk >= inputs.event_chunk:
            # E has separate refinement, no type/time embedding, and starts at its onset.
            length = inputs.event_hidden.shape[1]
            extra = torch.arange(stop, stop + length, device=self.device)
            positions = layout.positions.new_zeros((length, 3))
            positions[:, 0] = extra - stop + len(layout.text_indices)
            tags = layout.tags.new_ones(length)
            layout = replace(layout, event_indices=extra)
            role = 3
        else:
            return super()._condition_chunk(inputs, spec)

        layout = replace(
            layout,
            positions=torch.cat((layout.positions, positions)),
            tags=torch.cat((layout.tags, tags)),
            roles=torch.cat((layout.roles, torch.full_like(extra, role))),
            chunks=torch.cat((layout.chunks, torch.full_like(extra, chunk))),
        )
        return inputs, replace(spec, packed=layout), ConditionedSGFAttention


@dataclass(frozen=True)
class ConditionedSGFAttention(JointSGFAttention):
    """Append the current condition after AV. Only the clean AV rows enter history."""

    query_rotary: Any = None
    key_rotary: Any = None
    query_cameras: Any = None
    key_cameras: Any = None
    condition_keys: Any = None

    def prepare_rotaries(self, rope):
        # Delegate the W6 clock and the three video sink positions to normal Stage2.
        control = super().prepare_rotaries(rope)
        layout = self.layout.packed
        _, chunk, prefix, stop = self.layout.segments[-1]
        first = max(0, chunk - 5)
        window = control.window_rotaries[chunk]
        history_rows = len(window[0]) - (stop - prefix)
        tail = rope(layout.positions[stop:])
        query_rotary = _cat_rotary(
            control.prefix_rotary, _slice_rotary(window, history_rows, len(window[0])), tail
        )
        key_rotary = _cat_rotary(control.prefix_rotary, window, tail)

        # The sink precedes the five historical chunks only once chunk zero is evicted.
        rows = self.layout.rows_per_frame
        spans = []
        offset = 0
        if first and self.sink_rows:
            spans.append((offset, self.sink_rows, 1))
            offset += self.sink_rows
        for index in range(first, chunk):
            spans.append((offset, 5 * rows, 1 + 5 * index))
            offset += len(self.layout.chunk_positions[index])
        if offset != history_rows:
            raise ValueError("conditioned SGF camera history differs from Stage2 positions")

        def cameras(table):
            dim = table.shape[-1]
            query = torch.eye(dim, device=table.device).repeat(
                table.shape[0], len(layout.tags), 1, 1
            )
            query[:, layout.camera_indices] = table[:, layout.camera_frames]
            history = torch.eye(dim, device=table.device).repeat(table.shape[0], history_rows, 1, 1)
            for start, length, frame in spans:
                history[:, start : start + length] = table[
                    :, frame : frame + length // rows
                ].repeat_interleave(rows, 1)
            return query, torch.cat((query[:, :prefix], history, query[:, prefix:]), 1)

        qv, kv = cameras(self.viewmats)
        qk, kk = cameras(self.intrinsics)
        # Event reads text and itself. Memory reads the prefix, past video and its own bank.
        if layout.event_indices is not None:
            visible = [layout.text_indices]
        else:
            visible = [torch.arange(prefix, device=qv.device)]
            for start, length, _ in spans:
                visible.append(
                    torch.arange(prefix + start, prefix + start + length, device=qv.device)
                )
        visible.append(
            torch.arange(stop + history_rows, len(layout.tags) + history_rows, device=qv.device)
        )
        return replace(
            control,
            plan=None,
            query_rotary=query_rotary,
            key_rotary=key_rotary,
            query_cameras=(qv, qk),
            key_cameras=(kv, kk),
            condition_keys=torch.cat(visible),
        )

    def attend(self, q, k, v, *, layer, apply_rotary, attend):
        _, chunk, prefix, stop = self.layout.segments[-1]
        history = self.cache.history(layer, chunk)
        keys, values = [item[1] for item in history], [item[2] for item in history]
        self._prepend_sink(layer, max(0, chunk - 5), keys, values)
        all_k = torch.cat((k[:, :prefix], *keys, k[:, prefix:]), 1)
        all_v = torch.cat((v[:, :prefix], *values, v[:, prefix:]), 1)
        query, key, value, basis = prope_qkv_separate(
            apply_rotary(q, *self.query_rotary).transpose(1, 2),
            apply_rotary(all_k, *self.key_rotary).transpose(1, 2),
            all_v.transpose(1, 2),
            query_viewmats=self.query_cameras[0],
            query_K=self.query_cameras[1],
            key_viewmats=self.key_cameras[0],
            key_K=self.key_cameras[1],
            camera_translation_transform=self.camera_translation_transform,
        )
        query, key, value = (x.transpose(1, 2) for x in (query, key, value))
        outputs = [attend(query[:, :prefix], key[:, :prefix], value[:, :prefix])]
        if self.layout.packed.event_indices is not None:
            outputs.append(attend(query[:, prefix:stop], key, value))
        else:
            # Only video queries may read Memory directly.
            video_end = prefix + 5 * self.layout.rows_per_frame
            av_end = key.shape[1] - (query.shape[1] - stop)
            outputs.append(attend(query[:, prefix:video_end], key, value))
            outputs.append(attend(query[:, video_end:stop], key[:, :av_end], value[:, :av_end]))
        outputs.append(
            attend(query[:, stop:], key[:, self.condition_keys], value[:, self.condition_keys])
        )
        if self.commit_cache:
            self.cache.commit(layer, chunk, k[:, prefix:stop], v[:, prefix:stop])
        return basis(torch.cat(outputs, 1).transpose(1, 2)).transpose(1, 2)
