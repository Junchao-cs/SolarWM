"""Joint AV raw-KV rollout and parallel SGF replay with sliding-local MM-RoPE.

Both clean and noisy chunks read conditions and at most five prior clean AV
chunks. Cached keys precede rotary/camera transforms, as in video-only SGF.
Rebasing both modalities by the same fractional clock preserves the native
28/28/29 audio cadence when the window slides.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np

from .camera import H3_CAMERA_TRANSLATION_TRANSFORM
from .joint_layout import (
    CLEAN,
    CONDITION,
    NOISY,
    JointLayout,
    _attention_plan,
    audio_edge,
    build_joint_layout,
)
from .layout import build_stage0p5_layout
from .sgf_attention import _cat_rotary, _slice_rotary
from .torch_prope import _project, prope_fused_enabled, prope_matrices, prope_qkv_separate

_PLAN_ENABLED = os.environ.get("SOLARWM_H3_SGF_PLAN", "0") == "1"
_KV_WINDOW = os.environ.get("SOLARWM_H3_SGF_KV_WINDOW", "0") == "1"
_PIECES = os.environ.get("SOLARWM_H3_SGF_PIECES", "0") == "1"
_WINDOW_LAYERS = 50
JOINT_PLAN_COUNTERS = {
    "built": 0,
    "reused": 0,
    "kv_window_built": 0,
    "kv_window_reused": 0,
    "replay_pieces": 0,
}


class _JointSGFPlan:
    """Per-forward memo of segment rotaries and PRoPE matrices (passed by reference)."""

    __slots__ = ("chunk_segs", "key", "prefix_seg")

    def __init__(self) -> None:
        self.key = None
        self.prefix_seg = None
        self.chunk_segs = None


@dataclass(frozen=True)
class JointSGFLayout:
    packed: Any
    chunk_positions: tuple[Any, ...]
    # (role, chunk, start, stop), in packed order; conditions are first.
    segments: tuple[tuple[int, int, int, int], ...]
    rows_per_frame: int


class JointSGFLayoutCache:
    def __init__(
        self,
        tags: Any,
        *,
        total_chunks: int = 10,
        height: int,
        width: int,
        device: Any,
    ) -> None:
        import torch

        if type(total_chunks) is not int or total_chunks < 1:
            raise ValueError("joint SGF requires at least one chunk")
        self.total_chunks = total_chunks
        self.rows_per_frame = height * width // 4
        steps = audio_edge(total_chunks)
        base = build_stage0p5_layout(tags, 5 * total_chunks, height, width, steps)
        self.base = base
        self.device = device
        self.native_audio = base.audio_indices.reshape(2, steps)
        self.cond_origin = np.concatenate((base.text_indices, base.condition_video_indices))
        self.n_text = len(base.text_indices)
        self.n_cond_video = len(base.condition_video_indices)
        self.prefix_len = len(self.cond_origin)
        rp = self.rows_per_frame
        self.chunk_positions = tuple(
            torch.as_tensor(
                base.position_ids[
                    np.concatenate(
                        (
                            base.noisy_video_indices[5 * k * rp : 5 * (k + 1) * rp],
                            self.native_audio[:, audio_edge(k) : audio_edge(k + 1)].reshape(-1),
                        )
                    )
                ],
                device=device,
            )
            for k in range(total_chunks)
        )
        self._cached: dict[int, JointSGFLayout] = {}

    def layout_for_chunk(self, chunk_index: int) -> JointSGFLayout:
        if type(chunk_index) is not int or not 0 <= chunk_index < self.total_chunks:
            raise ValueError(f"joint SGF chunk must lie in [0,{self.total_chunks})")
        hit = self._cached.get(chunk_index)
        if hit is not None:
            return hit
        rp = self.rows_per_frame
        a0, a1 = audio_edge(chunk_index), audio_edge(chunk_index + 1)
        a_steps = a1 - a0
        v_rows = self.base.noisy_video_indices[5 * chunk_index * rp : 5 * (chunk_index + 1) * rp]
        a_rows = self.native_audio[:, a0:a1].reshape(-1)
        origin = np.concatenate((self.cond_origin, v_rows, a_rows))
        n_total = len(origin)
        prefix = self.prefix_len
        n_v_chunk = 5 * rp
        roles = np.full(n_total, CONDITION, dtype=np.int64)
        chunks = np.full(n_total, -1, dtype=np.int64)
        roles[prefix:] = NOISY
        chunks[prefix:] = chunk_index
        text_indices = np.arange(0, self.n_text, dtype=np.int64)
        video_indices = np.concatenate(
            (
                np.arange(self.n_text, prefix, dtype=np.int64),
                np.arange(prefix, prefix + n_v_chunk, dtype=np.int64),
            )
        )
        audio_indices = np.arange(prefix + n_v_chunk, n_total, dtype=np.int64)
        camera_frames = np.concatenate(
            (
                np.zeros(rp, dtype=np.int64),
                np.repeat(
                    np.arange(chunk_index * 5, (chunk_index + 1) * 5, dtype=np.int64) + 1, rp
                ),
            )
        )
        packed = JointLayout(
            positions=self.base.position_ids[origin],
            tags=self.base.token_tags[origin],
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            roles=roles,
            chunks=chunks,
            plan=_attention_plan(roles, chunks),
            condition_video_rows=self.n_cond_video,
            clean_video_rows=0,
            clean_audio_rows=0,
            noisy_audio_steps=a_steps,
            camera_indices=video_indices,
            camera_frames=camera_frames,
        ).to(self.device)
        segments = ((CONDITION, -1, 0, prefix), (NOISY, chunk_index, prefix, n_total))
        spec = JointSGFLayout(packed, self.chunk_positions, segments, rp)
        if self.total_chunks <= 16:
            self._cached[chunk_index] = spec
        return spec


def _window_origin(viewmats: Any, first_chunk: int, *, device: Any) -> Any:
    import torch

    w0 = viewmats[:, 1 + 5 * first_chunk].to(device=device, dtype=torch.float64)
    return -torch.einsum("bij,bj->bi", w0[:, :3, :3].transpose(-1, -2), w0[:, :3, 3])


def _shift_viewmats_translation(views: Any, origin: Any) -> Any:
    import torch

    shifted = views.clone()
    rot64 = shifted[:, :, :3, :3].to(torch.float64)
    trans64 = shifted[:, :, :3, 3].to(torch.float64) + torch.einsum(
        "bnij,bj->bni", rot64, origin.to(torch.float64)
    )
    shifted[:, :, :3, 3] = trans64.to(shifted.dtype)
    return shifted


def build_joint_sgf_layout(
    tags: Any,
    *,
    chunk_index: int | None,
    height: int,
    width: int,
    device: Any,
    total_chunks: int = 10,
    chunk_offset: int = 0,
) -> JointSGFLayout:
    import torch

    if type(chunk_offset) is not int or chunk_offset < 0:
        raise ValueError("joint SGF chunk_offset must be nonnegative")
    if chunk_index is not None:
        if chunk_offset != 0:
            raise ValueError("single-chunk joint SGF layout uses global chunk_index directly")
        return JointSGFLayoutCache(
            tags, total_chunks=total_chunks, height=height, width=width, device=device
        ).layout_for_chunk(chunk_index)
    if chunk_offset == 0:
        if type(total_chunks) is not int or total_chunks != 10:
            raise ValueError("parallel joint SGF replay requires total_chunks=10")
    else:
        if chunk_offset % 3 != 0:
            raise ValueError("parallel joint SGF replay requires chunk_offset divisible by 3")
        if type(total_chunks) is not int or total_chunks != chunk_offset + 10:
            raise ValueError("parallel joint SGF replay requires total_chunks=chunk_offset+10")
    full = build_joint_layout(tags, chunks=10, current_only=False, height=height, width=width)
    rp = height * width // 4
    if chunk_offset == 0:
        positions = tuple(
            torch.as_tensor(
                full.positions[(full.roles == NOISY) & (full.chunks == k)], device=device
            )
            for k in range(10)
        )
    else:
        positions_arr = full.positions.copy()
        positions_arr[full.roles != CONDITION, 0] += chunk_offset * 85.0 / 3.0
        chunks_arr = np.where(full.chunks >= 0, full.chunks + chunk_offset, -1)
        cam_frames = full.camera_frames.copy()
        cam_frames[full.condition_video_rows :] += 5 * chunk_offset
        full = replace(full, positions=positions_arr, chunks=chunks_arr, camera_frames=cam_frames)
        positions = JointSGFLayoutCache(
            tags, total_chunks=total_chunks, height=height, width=width, device=device
        ).chunk_positions
    boundaries = np.r_[
        0,
        np.flatnonzero((np.diff(full.roles) != 0) | (np.diff(full.chunks) != 0)) + 1,
        len(full.roles),
    ].tolist()
    segments = tuple(
        (int(full.roles[a]), int(full.chunks[a]), a, b) for a, b in pairwise(boundaries)
    )
    return JointSGFLayout(full.to(device), positions, segments, rp)


@dataclass(frozen=True)
class JointSGFAttention:
    layout: JointSGFLayout
    viewmats: Any
    intrinsics: Any
    cache: Any = None
    commit_cache: bool = False
    local_window_camera: bool = False
    start_chunk: int = 0
    prior_cache: Any = None
    prefix_rotary: Any = None
    window_rotaries: Any = None
    plan: Any = None
    camera_translation_transform: str = H3_CAMERA_TRANSLATION_TRANSFORM

    sink_video_latents: int = 0

    @property
    def sink_rows(self) -> int:
        return self.sink_video_latents * self.layout.rows_per_frame

    def _prepend_sink(self, layer, first, keys, values, clean_zero=None):
        # Never duplicate chunk 0 while it is still part of the W6 history.
        if not (self.sink_rows and first > 0):
            return
        if clean_zero is not None:
            sk, sv = clean_zero
        else:
            store = self.cache if self.cache is not None else self.prior_cache
            if store is None or layer not in store.sink:
                raise RuntimeError(f"Missing raw video sink at layer {layer}")
            sk, sv = store.sink[layer]
        keys.insert(0, sk[:, : self.sink_rows])
        values.insert(0, sv[:, : self.sink_rows])

    def prepare_rotaries(self, rope: Any) -> JointSGFAttention:
        import torch

        prefix = self.layout.segments[0][3]
        windows = {}
        for _, chunk, _, _ in self.layout.segments[1:]:
            if chunk in windows:
                continue
            first = max(self.start_chunk, chunk - 5)
            positions = torch.cat(self.layout.chunk_positions[first : chunk + 1]).clone()
            positions[:, 0] -= first * 85.0 / 3.0
            if self.sink_rows and first > 0:
                # Assign the three positions immediately preceding W6 on its local
                # video clock. Preserve XY and the AV phase of the unmodified W6.
                initial = self.layout.chunk_positions[0]
                sink = initial[: self.sink_rows].clone()
                sink[:, 0] -= initial[self.sink_rows, 0] - initial[0, 0]
                positions = torch.cat((sink, positions))
            windows[chunk] = rope(positions)
        return replace(
            self,
            prefix_rotary=rope(self.layout.packed.positions[:prefix]),
            window_rotaries=windows,
            plan=_JointSGFPlan() if _PLAN_ENABLED else None,
        )

    def _prior_layer_map(self, layer: int) -> dict[int, tuple[Any, Any]]:
        if self.prior_cache is None:
            return {}
        return {cid: (ck, cv) for cid, ck, cv in self.prior_cache.layers.get(layer, [])}

    def _replay_history_kv(
        self,
        layer: int,
        first: int,
        chunk: int,
        k: Any,
        v: Any,
        clean_spans: dict[int, tuple[int, int]],
    ) -> tuple[list[Any], list[Any]]:
        prior = self._prior_layer_map(layer)
        keys, values = [], []
        for i in range(first, chunk):
            if i in clean_spans:
                a, b = clean_spans[i]
                keys.append(k[:, a:b])
                values.append(v[:, a:b])
            elif i in prior:
                ck, cv = prior[i]
                keys.append(ck.to(device=k.device, dtype=k.dtype))
                values.append(cv.to(device=v.device, dtype=v.dtype))
            else:
                raise RuntimeError(f"Missing Joint SGF replay history for layer={layer}, chunk={i}")
        return keys, values

    def _rebase_window_cameras(
        self,
        pv: Any,
        anchor: Any,
        raw_window: list[tuple[Any, Any]],
        *,
        first: int,
        rows: int,
        device: Any,
    ) -> tuple[Any, list[tuple[Any, Any]]]:
        sink = []
        if self.sink_rows and first > 0:
            import torch

            selection = slice(1, 1 + self.sink_video_latents)
            sv, sk = (
                x[:, selection].to(device=device, dtype=torch.float32).repeat_interleave(rows, 1)
                for x in (self.viewmats, self.intrinsics)
            )
            sink = [(sv, sk)]
        if not (self.local_window_camera and first > 0):
            return pv, sink + raw_window
        origin = _window_origin(self.viewmats, first, device=device)
        pv_win = pv.clone()
        pv_win[:, anchor] = _shift_viewmats_translation(pv[:, anchor], origin)
        shifted_window = [(_shift_viewmats_translation(sv, origin), sk) for sv, sk in sink]
        for idx, (v_i, k_i) in enumerate(raw_window):
            v_s = v_i.clone()
            v_s[:, : 5 * rows] = _shift_viewmats_translation(v_i[:, : 5 * rows], origin)
            if idx == 0:
                v_s[:, :rows, :3, 3] = 0.0
            shifted_window.append((v_s, k_i))
        return pv_win, shifted_window

    def _build_plan(self, dtype: Any, device: Any, batch: int) -> tuple[Any, tuple[Any, ...]]:
        import torch

        layout = self.layout.packed
        prefix = self.layout.segments[0][3]
        rows = self.layout.rows_per_frame
        pv = torch.eye(4, device=device, dtype=torch.float32).repeat(batch, prefix, 1, 1)
        pk = torch.eye(3, device=device, dtype=torch.float32).repeat(batch, prefix, 1, 1)
        anchor = layout.camera_indices[:rows]
        pv[:, anchor] = self.viewmats[:, 0:1].to(device=device, dtype=torch.float32)
        pk[:, anchor] = self.intrinsics[:, 0:1].to(device=device, dtype=torch.float32)

        chunk_cams: dict[int, tuple[Any, Any]] = {}

        def cameras(chunk: int) -> tuple[Any, Any]:
            hit = chunk_cams.get(chunk)
            if hit is not None:
                return hit
            n = len(self.layout.chunk_positions[chunk])
            v = torch.eye(4, device=device, dtype=torch.float32).repeat(batch, n, 1, 1)
            k = torch.eye(3, device=device, dtype=torch.float32).repeat(batch, n, 1, 1)
            v[:, : 5 * rows] = (
                self.viewmats[:, 1 + 5 * chunk : 1 + 5 * (chunk + 1)]
                .to(device=device, dtype=torch.float32)
                .repeat_interleave(rows, 1)
            )
            k[:, : 5 * rows] = (
                self.intrinsics[:, 1 + 5 * chunk : 1 + 5 * (chunk + 1)]
                .to(device=device, dtype=torch.float32)
                .repeat_interleave(rows, 1)
            )
            chunk_cams[chunk] = (v, k)
            return v, k

        def cast_rot(rot: Any) -> tuple[Any, ...]:
            return tuple(x.to(device=device, dtype=dtype) for x in rot)

        def matrices(v: Any, k: Any) -> tuple[Any, Any, Any]:
            # Preserve the legacy path. Scale linear camera translations before BF16 rounding.
            if self.camera_translation_transform == H3_CAMERA_TRANSLATION_TRANSFORM:
                return prope_matrices(v.to(dtype), k.to(dtype))
            return prope_matrices(
                v, k, translation_transform=self.camera_translation_transform, output_dtype=dtype
            )

        pq_m, pkv_m, pout_m = matrices(pv, pk)
        prefix_seg = (cast_rot(self.prefix_rotary), (pq_m, pkv_m, pout_m))

        chunk_segs = []
        for _, chunk, start, stop in self.layout.segments[1:]:
            first = max(self.start_chunk, chunk - 5)
            rotary = self.window_rotaries[chunk]
            pv_win, window_cameras = self._rebase_window_cameras(
                pv,
                anchor,
                [cameras(i) for i in range(first, chunk + 1)],
                first=first,
                rows=rows,
                device=device,
            )
            history_rows = sum(len(self.layout.chunk_positions[i]) for i in range(first, chunk))
            if first > 0:
                history_rows += self.sink_rows
            cur_rows = stop - start
            key_v = torch.cat((pv_win, *(c[0] for c in window_cameras)), 1)
            key_k = torch.cat((pk, *(c[1] for c in window_cameras)), 1)
            q_m, _, out_m = matrices(*window_cameras[-1])
            _, kv_m, _ = matrices(key_v, key_k)
            qr = cast_rot(_slice_rotary(rotary, history_rows, history_rows + cur_rows))
            kr = cast_rot(_cat_rotary(self.prefix_rotary, rotary))
            chunk_segs.append((chunk, start, stop, first, history_rows, qr, kr, (q_m, kv_m, out_m)))
        return prefix_seg, tuple(chunk_segs)

    def _attend_planned(
        self, q: Any, k: Any, v: Any, *, layer: int, apply_rotary: Any, attend: Any
    ):
        import torch

        prefix = self.layout.segments[0][3]
        plan = self.plan
        key = (
            q.dtype,
            q.device,
            int(q.shape[0]),
            self.camera_translation_transform,
            self.sink_rows,
        )
        if plan.prefix_seg is None:
            plan.prefix_seg, plan.chunk_segs = self._build_plan(q.dtype, q.device, int(q.shape[0]))
            plan.key = key
            JOINT_PLAN_COUNTERS["built"] += 1
        else:
            if plan.key != key:
                raise RuntimeError(
                    "Joint SGF forward plan reused with different dtype/device/batch"
                )
            JOINT_PLAN_COUNTERS["reused"] += 1

        fused = q.device.type == "cuda" and prope_fused_enabled()

        def apply_suffix(x: Any, m: Any) -> Any:
            x_bhsd = x.transpose(1, 2)
            out_bhsd = torch.cat(
                (x_bhsd[..., :96], _project(x_bhsd[..., 96:128], matrix=m)),
                dim=-1,
            )
            return out_bhsd.transpose(1, 2)

        def calculate(query: Any, key_: Any, value: Any, qr: Any, kr: Any, mats: Any) -> Any:
            q_m, kv_m, out_m = mats
            if fused:
                from .fused_prope import prope_project, rope_prope

                query = rope_prope(query, qr[0], qr[1], q_m)
                key_ = rope_prope(key_, kr[0], kr[1], kv_m)
                value = prope_project(value.transpose(1, 2), kv_m).transpose(1, 2)
                output = attend(query, key_, value)
                return prope_project(output.transpose(1, 2), out_m).transpose(1, 2)
            query = apply_suffix(apply_rotary(query, *qr), q_m)
            key_ = apply_suffix(apply_rotary(key_, *kr), kv_m)
            value = apply_suffix(value, kv_m)
            output = attend(query, key_, value)
            return apply_suffix(output, out_m)

        pr, pmats = plan.prefix_seg
        if _PIECES and self.cache is None and torch.is_grad_enabled():
            sizes = [b - a for _, _, a, b in self.layout.segments]
            qp, kp, vp = (tensor.split(sizes, dim=1) for tensor in (q, k, v))
            outputs = [calculate(qp[0], kp[0], vp[0], pr, pr, pmats)]
            clean_piece = {
                chunk: idx
                for idx, (role, chunk, _, _) in enumerate(self.layout.segments)
                if role == CLEAN
            }
            prior = self._prior_layer_map(layer)
            for idx, (chunk, _start, _stop, first, _hist, qr, kr, mats) in enumerate(
                plan.chunk_segs, start=1
            ):
                hist_k, hist_v = [], []
                for i in range(first, chunk):
                    if i in clean_piece:
                        hist_k.append(kp[clean_piece[i]])
                        hist_v.append(vp[clean_piece[i]])
                    elif i in prior:
                        ck, cv = prior[i]
                        hist_k.append(ck.to(device=k.device, dtype=k.dtype))
                        hist_v.append(cv.to(device=v.device, dtype=v.dtype))
                    else:
                        raise RuntimeError(
                            f"Missing Joint SGF replay history for layer={layer}, chunk={i}"
                        )
                if self.sink_rows and first > 0:
                    zero = clean_piece.get(0)
                    initial = None if zero is None else (kp[zero], vp[zero])
                    self._prepend_sink(layer, first, hist_k, hist_v, initial)
                keys = torch.cat((kp[0], *hist_k, kp[idx]), dim=1)
                values = torch.cat((vp[0], *hist_v, vp[idx]), dim=1)
                outputs.append(calculate(qp[idx], keys, values, qr, kr, mats))
            JOINT_PLAN_COUNTERS["replay_pieces"] += 1
            return torch.cat(outputs, 1)

        outputs = [calculate(q[:, :prefix], k[:, :prefix], v[:, :prefix], pr, pr, pmats)]

        if (
            _KV_WINDOW
            and self.cache is not None
            and not torch.is_grad_enabled()
            and len(plan.chunk_segs) == 1
        ):
            chunk, start, stop, _first, history_rows, qr, kr, mats = plan.chunk_segs[0]
            q_m, kv_m, out_m = mats
            cur_rows = stop - start
            kept = prefix + history_rows
            total = kept + cur_rows
            kv_window = getattr(self.cache, "kv_window", None)
            if kv_window is None:
                kv_window = {}
                self.cache.kv_window = kv_window
            entry = kv_window.get(layer)
            if entry is None or entry[0] != chunk:
                history = self.cache.history(layer, chunk)
                hist_k, hist_v = [x[1] for x in history], [x[2] for x in history]
                self._prepend_sink(layer, _first, hist_k, hist_v)
                if sum(x.shape[1] for x in hist_k) != history_rows:
                    raise RuntimeError("Joint SGF KV window history length mismatch")
                max_chunk_rows = max(len(p) for p in self.layout.chunk_positions)
                maximum = prefix + self.sink_rows + 6 * max_chunk_rows
                if total > maximum:
                    raise RuntimeError(f"Joint SGF KV window {total} exceeds capacity {maximum}")
                if entry is None:
                    shape = (k.shape[0], maximum, k.shape[2], k.shape[3])
                    storage = getattr(self.cache, "kv_storage", None)
                    if storage is None or storage.shape[0] <= layer:
                        num_layers = max(_WINDOW_LAYERS, layer + 1)
                        storage = torch.empty(
                            (num_layers, 2, *shape), device=k.device, dtype=k.dtype
                        )
                        self.cache.kv_storage = storage
                    keys_buf, vals_buf = storage[layer, 0], storage[layer, 1]
                else:
                    keys_buf, vals_buf = entry[1], entry[2]
                raw_k = torch.cat((k[:, :prefix], *hist_k), 1)
                raw_v = torch.cat((v[:, :prefix], *hist_v), 1)
                kept_kr = (kr[0][:kept], kr[1][:kept])
                kept_kvm = kv_m[:, :kept]
                if fused:
                    from .fused_prope import _launch, rope_prope

                    rope_prope(raw_k, kept_kr[0], kept_kr[1], kept_kvm, out=keys_buf[:, :kept])
                    _launch(
                        raw_v.transpose(1, 2),
                        kept_kvm,
                        False,
                        out=vals_buf[:, :kept].transpose(1, 2),
                    )
                else:
                    keys_buf[:, :kept].copy_(apply_suffix(apply_rotary(raw_k, *kept_kr), kept_kvm))
                    vals_buf[:, :kept].copy_(apply_suffix(raw_v, kept_kvm))
                kv_window[layer] = [chunk, keys_buf, vals_buf]
                JOINT_PLAN_COUNTERS["kv_window_built"] += 1
            else:
                keys_buf, vals_buf = entry[1], entry[2]
                JOINT_PLAN_COUNTERS["kv_window_reused"] += 1

            cur_kr = (kr[0][kept:total], kr[1][kept:total])
            cur_kvm = kv_m[:, kept:total]
            cur_q = q[:, start:stop]
            cur_k = k[:, start:stop]
            cur_v = v[:, start:stop]
            if fused:
                from .fused_prope import _launch, prope_project, rope_prope

                rope_prope(cur_k, cur_kr[0], cur_kr[1], cur_kvm, out=keys_buf[:, kept:total])
                _launch(
                    cur_v.transpose(1, 2),
                    cur_kvm,
                    False,
                    out=vals_buf[:, kept:total].transpose(1, 2),
                )
                query = rope_prope(cur_q, qr[0], qr[1], q_m)
                out = attend(query, keys_buf[:, :total], vals_buf[:, :total])
                outputs.append(prope_project(out.transpose(1, 2), out_m).transpose(1, 2))
            else:
                keys_buf[:, kept:total].copy_(apply_suffix(apply_rotary(cur_k, *cur_kr), cur_kvm))
                vals_buf[:, kept:total].copy_(apply_suffix(cur_v, cur_kvm))
                query = apply_suffix(apply_rotary(cur_q, *qr), q_m)
                out = attend(query, keys_buf[:, :total], vals_buf[:, :total])
                outputs.append(apply_suffix(out, out_m))
            if self.commit_cache:
                self.cache.commit(layer, chunk, cur_k, cur_v)
            return torch.cat(outputs, 1)

        clean_spans = {chunk: (a, b) for role, chunk, a, b in self.layout.segments if role == CLEAN}
        for chunk, start, stop, first, _history_rows, qr, kr, mats in plan.chunk_segs:
            if self.cache is None:
                keys, values = self._replay_history_kv(layer, first, chunk, k, v, clean_spans)
            else:
                history = self.cache.history(layer, chunk)
                keys, values = [x[1] for x in history], [x[2] for x in history]
            if self.sink_rows and first > 0:
                initial = None
                if 0 in clean_spans:
                    a, b = clean_spans[0]
                    initial = (k[:, a:b], v[:, a:b])
                self._prepend_sink(layer, first, keys, values, initial)
            outputs.append(
                calculate(
                    q[:, start:stop],
                    torch.cat((k[:, :prefix], *keys, k[:, start:stop]), 1),
                    torch.cat((v[:, :prefix], *values, v[:, start:stop]), 1),
                    qr,
                    kr,
                    mats,
                )
            )
            if self.commit_cache:
                if self.cache is None:
                    raise ValueError("joint SGF commits require a raw KV cache")
                self.cache.commit(layer, chunk, k[:, start:stop], v[:, start:stop])
        return torch.cat(outputs, 1)

    def attend(self, q: Any, k: Any, v: Any, *, layer: int, apply_rotary: Any, attend: Any) -> Any:
        import torch

        layout = self.layout.packed
        if q.shape[1] != len(layout.tags) or self.prefix_rotary is None:
            raise ValueError("joint SGF attention requires its prepared packed layout")
        if self.plan is not None:
            return self._attend_planned(
                q, k, v, layer=layer, apply_rotary=apply_rotary, attend=attend
            )
        prefix = self.layout.segments[0][3]
        rows = self.layout.rows_per_frame
        pv = torch.eye(4, device=q.device, dtype=torch.float32).repeat(q.shape[0], prefix, 1, 1)
        pk = torch.eye(3, device=q.device, dtype=torch.float32).repeat(q.shape[0], prefix, 1, 1)
        anchor = layout.camera_indices[:rows]
        pv[:, anchor] = self.viewmats[:, 0:1].to(device=q.device, dtype=torch.float32)
        pk[:, anchor] = self.intrinsics[:, 0:1].to(device=q.device, dtype=torch.float32)

        def cameras(chunk: int) -> tuple[Any, Any]:
            n = len(self.layout.chunk_positions[chunk])
            v = torch.eye(4, device=q.device, dtype=torch.float32).repeat(q.shape[0], n, 1, 1)
            k = torch.eye(3, device=q.device, dtype=torch.float32).repeat(q.shape[0], n, 1, 1)
            v[:, : 5 * rows] = (
                self.viewmats[:, 1 + 5 * chunk : 1 + 5 * (chunk + 1)]
                .to(device=q.device, dtype=torch.float32)
                .repeat_interleave(rows, 1)
            )
            k[:, : 5 * rows] = (
                self.intrinsics[:, 1 + 5 * chunk : 1 + 5 * (chunk + 1)]
                .to(device=q.device, dtype=torch.float32)
                .repeat_interleave(rows, 1)
            )
            return v, k

        def calculate(query, key, value, qr, kr, qc, kc):
            query, key, value, basis = prope_qkv_separate(
                apply_rotary(query, *qr).transpose(1, 2),
                apply_rotary(key, *kr).transpose(1, 2),
                value.transpose(1, 2),
                query_viewmats=qc[0],
                query_K=qc[1],
                key_viewmats=kc[0],
                key_K=kc[1],
                camera_translation_transform=self.camera_translation_transform,
            )
            output = attend(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
            return basis(output.transpose(1, 2)).transpose(1, 2)

        outputs = [
            calculate(
                q[:, :prefix],
                k[:, :prefix],
                v[:, :prefix],
                self.prefix_rotary,
                self.prefix_rotary,
                (pv, pk),
                (pv, pk),
            )
        ]
        clean_spans = {chunk: (a, b) for role, chunk, a, b in self.layout.segments if role == CLEAN}
        for _, chunk, start, stop in self.layout.segments[1:]:
            first = max(self.start_chunk, chunk - 5)
            if self.cache is None:
                keys, values = self._replay_history_kv(layer, first, chunk, k, v, clean_spans)
            else:
                history = self.cache.history(layer, chunk)
                keys, values = [x[1] for x in history], [x[2] for x in history]
            if self.sink_rows and first > 0:
                initial = None
                if 0 in clean_spans:
                    a, b = clean_spans[0]
                    initial = (k[:, a:b], v[:, a:b])
                self._prepend_sink(layer, first, keys, values, initial)
            rotary = self.window_rotaries[chunk]
            history_rows = sum(x.shape[1] for x in keys)
            pv_win, window_cameras = self._rebase_window_cameras(
                pv,
                anchor,
                [cameras(i) for i in range(first, chunk + 1)],
                first=first,
                rows=rows,
                device=q.device,
            )
            key_camera = tuple(
                torch.cat((p, *(c[axis] for c in window_cameras)), 1)
                for axis, p in enumerate((pv_win, pk))
            )
            outputs.append(
                calculate(
                    q[:, start:stop],
                    torch.cat((k[:, :prefix], *keys, k[:, start:stop]), 1),
                    torch.cat((v[:, :prefix], *values, v[:, start:stop]), 1),
                    _slice_rotary(rotary, history_rows, history_rows + stop - start),
                    _cat_rotary(self.prefix_rotary, rotary),
                    window_cameras[-1],
                    key_camera,
                )
            )
            if self.commit_cache:
                if self.cache is None:
                    raise ValueError("joint SGF commits require a raw KV cache")
                self.cache.commit(layer, chunk, k[:, start:stop], v[:, start:stop])
        return torch.cat(outputs, 1)
