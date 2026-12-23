"""Interactive chunk stepping for the Lite joint SGF solver (no GT prefix)."""

from dataclasses import replace

import numpy as np
import torch

from solar.backends.minimax_h3.joint_layout import audio_edge
from solar.backends.minimax_h3.sgf import h3_sgf_schedule
from solar.backends.minimax_h3.stage2_audio_attention import JointSGFLayoutCache
from solar.backends.minimax_h3.torch_flow import scale_noise

from .camera import KeyboardCameraConfig, KeyboardCameraState
from .navigation import NavigationCamera


class Session:
    def __init__(self, core, path, memory, seed):
        if memory:
            from ...backends.memory.runtime.engine import inputs
        else:
            from ...backends.standard.runtime.engine import inputs
        self.rng = torch.Generator(device=core.device).manual_seed(seed)
        self.limit = 16
        self.inputs = inputs(path, self.limit, self.rng, core.device, 0.0)
        self.memory = memory
        self.core = core
        self.index = 0
        self.camera = NavigationCamera(
            KeyboardCameraState(
                KeyboardCameraConfig(frames_per_second=24.0, move_speed_per_second=1.2)
            )
        )
        self.schedules = h3_sgf_schedule(
            video_shift=float(core.train["video_timestep_shift"]),
            audio_shift=float(core.train["audio_timestep_shift"]),
            device=core.device,
        )
        if core.step != 0:
            raise RuntimeError("Session started in an unfinished solver step")

    def extend(self):
        # Only the layout metadata grows. Never clear the rolling KV window.
        inp, old = self.inputs, self.limit
        self.limit *= 2

        def grow(t):
            return torch.cat((t, t[:, -1:].expand(-1, old * 5, -1, -1)), 1)

        self.inputs = replace(inp, views=grow(inp.views), intrinsics=grow(inp.intrinsics))
        if self.memory:
            bank = inp.memory
            for k in ("c2w", "K"):
                a = getattr(bank, k)
                setattr(bank, k, np.concatenate([a, np.repeat(a[-1:], old * 5, axis=0)]))
        self.core.layout = JointSGFLayoutCache(
            tuple(inp.tags.cpu().tolist()),
            total_chunks=self.limit,
            height=48,
            width=84,
            device=self.core.device,
        )

    def pose(self, action):
        i = self.index
        if i >= self.limit:
            self.extend()
        keys = action["actions"]
        self.camera.prepare(keys, i, action["move"], action["turn"])
        poses = [self.camera.c2w.copy()] if not i else []
        first = max(0, i * 5 - 1)
        for j, held in enumerate(keys):
            # prepare() already queued Q/E elevation; the native camera only handles WASD/IJKL.
            planar = [key for key in held if key not in ("q", "e")]
            for _ in range((1, 4, 4, 4, 4)[(first + j) % 5]):
                self.camera.step(planar)
            poses.append(self.camera.c2w.copy())
        world = np.stack(poses)
        views = torch.from_numpy(np.linalg.inv(world).astype(np.float32))
        self.inputs.views[0, 1 + 5 * i : 6 + 5 * i].copy_(views)
        if self.memory:
            self.inputs.memory.c2w[i * 5 : i * 5 + 5] = np.linalg.inv(
                views.numpy().astype(np.float64)
            )
        return world[-1].tolist()

    def step(self):
        core, i = self.core, self.index
        current = (
            core._noise((1, 24, 5, 48, 84), self.rng),
            core._noise((1, 2, audio_edge(i + 1) - audio_edge(i), 32), self.rng),
        )
        kwargs = dict(chunk_index=i, cache=None, total_chunks=self.limit, start_chunk=0)
        for step in range(4):
            times = tuple(s.timesteps[step] for s in self.schedules)
            clean = core.student_forward(self.inputs, current, times, **kwargs)
            if not all(bool(torch.isfinite(x).all()) for x in clean):
                raise FloatingPointError("Invalid AV prediction")
            if step < 3:
                current = tuple(
                    scale_noise(x, core._noise(x.shape, self.rng), schedule.timesteps[step + 1])
                    for x, schedule in zip(clean, self.schedules, strict=True)
                )
        chosen = tuple(x.detach().clone() for x in clean)
        core.student_forward(self.inputs, chosen, (1.0, 1.0), commit_cache=True, **kwargs)
        self.index += 1
        return chosen
