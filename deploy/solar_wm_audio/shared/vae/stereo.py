"""Bounded-context waveform pieces for the joint H3 BigVGAN decoder."""

from collections import deque

import torch


class Stereo:
    # The decoder convolutions are not causal. Keep both shoulders and publish
    # the center, never a separately zero-padded 28/29-step waveform.
    context = 2

    def __init__(self, model, device):
        model.set_attention_backend("native")
        self.model = model
        self.mean = torch.as_tensor(model.config.latents_mean, device=device).view(1, -1, 1)
        self.std = torch.as_tensor(model.config.latents_std, device=device).view(1, -1, 1)
        self.queue = deque()
        self.parts = []
        self.seen = 0

    def push(self, z):
        i = self.seen
        if z.shape != (1, 2, (i + 1) * 85 // 3 - i * 85 // 3, 32):
            raise ValueError("Misaligned stereo clock")
        self.queue.append((i, z))
        self.seen += 1
        if i >= self.context:
            self._emit()

    def _emit(self):
        i = len(self.parts)
        first = self.queue[0][0]
        latent = torch.cat([x for _, x in self.queue], dim=2)[0].transpose(1, 2)
        samples = self.model.decode(latent.float() * self.std + self.mean, return_dict=False)[
            0
        ].float()
        start = (i * 85 // 3 - first * 85 // 3) * 800
        stop = ((i + 1) * 85 // 3 - first * 85 // 3) * 800
        wav = samples[:, 0, start:stop].clamp(-1, 1).cpu().contiguous()
        if wav.shape != (2, stop - start) or not torch.isfinite(wav).all():
            raise FloatingPointError("Incomplete audio packet")
        self.parts.append(wav)
        if i - first >= self.context:
            self.queue.popleft()

    def finish(self):
        while len(self.parts) < self.seen:
            self._emit()
        return torch.cat(self.parts, dim=1)
