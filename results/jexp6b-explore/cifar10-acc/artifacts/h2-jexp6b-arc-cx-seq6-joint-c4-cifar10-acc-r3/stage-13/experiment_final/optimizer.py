"""Approximate orthogonal momentum updates for convolution kernels."""
import math

import torch

class ConvMuon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.90, weight_decay=0.06):
        super().__init__(
            params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        )

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for kernel in group["params"]:
                grad = kernel.grad
                if grad is None:
                    continue
                state = self.state[kernel]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(kernel)
                moving_grad = state["momentum_buffer"]
                moving_grad.lerp_(grad, 1.0 - momentum)
                direction = torch.lerp(grad, moving_grad, momentum)

                # Keep one matrix row per output channel.
                layout = direction.permute(0, 2, 3, 1)
                matrix = layout.flatten(1)
                update = matrix / matrix.norm().clamp_min(1e-7)
                if update.is_cuda:
                    update = update.bfloat16()

                # These kernels have more columns than rows. Work with
                # the smaller output-channel Gram matrix.
                for _ in range(5):
                    gram = update @ update.T
                    polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
                    update = 3.4445 * update + polynomial @ update

                scale = 0.2 * math.sqrt(max(matrix.shape))
                update = update.reshape(layout.shape).permute(0, 3, 1, 2)
                kernel.mul_(1.0 - lr * group["weight_decay"])
                kernel.add_(update, alpha=-lr * scale)