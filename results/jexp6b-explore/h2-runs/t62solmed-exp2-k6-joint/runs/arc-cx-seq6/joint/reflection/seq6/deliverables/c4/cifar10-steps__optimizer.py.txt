"""Orthogonalized momentum for convolution kernels and AdamW for other weights."""

import math

import torch

def orthogonalize(update):
    matrix = update.flatten(1)
    transpose = matrix.size(0) > matrix.size(1)
    if transpose:
        matrix = matrix.T
    matrix = matrix / matrix.norm().clamp_min(1e-7)
    if matrix.is_cuda and torch.cuda.is_bf16_supported():
        matrix = matrix.bfloat16()
    for _ in range(5):
        gram = matrix @ matrix.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        matrix = 3.4445 * matrix + polynomial @ matrix
    if transpose:
        matrix = matrix.T
    return matrix.reshape_as(update)

class ConvMuon(torch.optim.AdamW):
    def __init__(self, parameters, fused):
        trainable = [p for p in parameters if p.requires_grad]
        self.kernels = [p for p in trainable if p.ndim == 4]
        self.velocities = [torch.zeros_like(p) for p in self.kernels]
        self.conv_lr = 0.024
        super().__init__(
            [p for p in trainable if p.ndim != 4],
            lr=0.0045,
            weight_decay=0.01,
            fused=fused,
        )

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for kernel in self.kernels:
            if set_to_none:
                kernel.grad = None
            elif kernel.grad is not None:
                kernel.grad.zero_()

    @torch.no_grad()
    def step(self):
        for kernel, velocity in zip(self.kernels, self.velocities):
            gradient = kernel.grad
            if gradient is None:
                continue
            velocity.lerp_(gradient, 0.15)
            update = orthogonalize(gradient.lerp(velocity, 0.85))
            rows = kernel.size(0)
            cols = kernel.numel() // rows
            scale = 0.2 * math.sqrt(max(rows, cols))
            kernel.mul_(1 - 0.01 * self.conv_lr)
            kernel.add_(update, alpha=-self.conv_lr * scale)
        super().step()