"""Train one model on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

import json
import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
TARGET = 0.50
MISS_SCORE = 10**9

def load_split(device):
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    targets = torch.tensor(full.targets, dtype=torch.long)

    def materialize(subset):
        indices = torch.tensor(subset.indices)
        x = images[indices].to(device=device, dtype=torch.float32)
        return x.permute(0, 3, 1, 2), targets[indices].to(device)

    train_x, train_y = materialize(train)
    val_x, val_y = materialize(val)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    return train_x, train_y, val_x, val_y

def augment(x):
    n, _, height, width = x.shape
    shifts = torch.randint(-2, 3, (n, 2), device=x.device)
    rows = torch.arange(height, device=x.device)[None, :] + shifts[:, :1]
    cols = torch.arange(width, device=x.device)[None, :]
    flip = torch.rand((n, 1), device=x.device) < 0.5
    cols = torch.where(flip, width - 1 - cols, cols) + shifts[:, 1:]
    batch = torch.arange(n, device=x.device)[:, None, None]
    x = x.permute(0, 2, 3, 1)[
        batch, rows.clamp(0, height - 1)[:, :, None], cols.clamp(0, width - 1)[:, None, :]
    ]
    return x.permute(0, 3, 1, 2)

def stratified_order(targets, class_counts, class_offsets):
    shuffled = torch.randperm(targets.numel(), device=targets.device)
    grouped = shuffled[targets[shuffled].argsort(stable=True)]
    labels = targets[grouped]
    ranks = torch.arange(targets.numel(), device=targets.device) - class_offsets[labels]
    positions = (ranks + 0.5) / class_counts[labels]
    return grouped[positions.argsort(stable=True)]

def learning_rate(step):
    peak = 0.003
    if step <= 4:
        return peak * (0.2 + 0.8 * step / 4)
    progress = min(1.0, max(0.0, (step - 25) / 195))
    return 0.00035 + (peak - 0.00035) * (1 + math.cos(math.pi * progress)) / 2

def orthogonalize(direction):
    matrix = direction.flatten(1)
    transposed = matrix.shape[0] > matrix.shape[1]
    if transposed:
        matrix = matrix.T
    matrix = matrix / matrix.norm().clamp_min(1e-7)
    if matrix.is_cuda:
        matrix = matrix.to(torch.bfloat16)
    for _ in range(5):
        gram = matrix @ matrix.T
        matrix = 3.4445 * matrix + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ matrix
    if transposed:
        matrix = matrix.T
    return matrix.to(direction.dtype).reshape_as(direction)

class HybridOptimizer:
    """Apply one joint update with separate rules for kernels and other parameters."""

    def __init__(self, params):
        self.kernels = [p for p in params if p.ndim == 4]
        self.momenta = [torch.zeros_like(p) for p in self.kernels]
        self.scales = [
            0.2 * math.sqrt(max(p.shape[0], p[0].numel())) for p in self.kernels
        ]
        self.adam = torch.optim.AdamW(
            [p for p in params if p.ndim != 4],
            lr=learning_rate(1),
            betas=(0.9, 0.98),
            weight_decay=0.01,
        )

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=True)
        for kernel in self.kernels:
            kernel.grad = None

    @torch.no_grad()
    def step(self, lr):
        kernel_lr = 5.0 * lr
        for kernel, momentum, scale in zip(self.kernels, self.momenta, self.scales):
            momentum.lerp_(kernel.grad, 0.1)
            direction = kernel.grad.lerp(momentum, 0.9)
            kernel.mul_(1.0 - 0.01 * kernel_lr)
            kernel.add_(orthogonalize(direction), alpha=-kernel_lr * scale)
        self.adam.param_groups[0]["lr"] = lr
        self.adam.step()

@torch.inference_mode()
def accuracy(model, images, flipped_images, targets, use_cuda):
    model.eval()
    correct = torch.zeros(2, dtype=torch.long, device=images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        for x, flipped, y in zip(
            images.split(256), flipped_images.split(256), targets.split(256)
        ):
            logits = model(x).float()
            combined = logits + model(flipped).float()
            correct[0] += (combined.argmax(dim=1) == y).sum()
            correct[1] += (logits.argmax(dim=1) == y).sum()
    ensemble_correct, single_correct = correct.tolist()
    return ensemble_correct / targets.numel(), single_correct / targets.numel()

def train_once():
    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    train_x, train_y, val_x, val_y = load_split(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x)
    flipped_val = val_x.flip((3,)).contiguous(memory_format=torch.channels_last)
    averaged_model = deepcopy(model).requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    averaged_params = [
        avg for param, avg in zip(model.parameters(), averaged_model.parameters())
        if param.requires_grad
    ]
    optimizer = HybridOptimizer(params)

    class_counts = train_y.bincount(minlength=10)
    class_offsets = class_counts.cumsum(0) - class_counts
    last_step = EPOCHS * math.ceil(len(train_x) / BATCH_SIZE)
    step, next_eval = 0, 10
    for _ in range(EPOCHS):
        order = stratified_order(train_y, class_counts, class_offsets)
        for indices in order.split(BATCH_SIZE):
            step += 1
            optimizer.zero_grad()
            x = augment(train_x[indices])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(x), train_y[indices])
            loss.backward()
            optimizer.step(learning_rate(step))
            with torch.no_grad():
                torch._foreach_lerp_(averaged_params, params, 0.20)

            if step == next_eval or step == last_step:
                # The live batch statistics already average recent minibatches.
                for average, live in zip(averaged_model.buffers(), model.buffers()):
                    average.copy_(live)
                val_acc, single_acc = accuracy(
                    averaged_model, val_x, flipped_val, val_y, use_cuda
                )
                print(f"step {step} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    live_acc, _ = accuracy(model, val_x, flipped_val, val_y, use_cuda)
                    print(
                        f"step {step} ema_single_view_acc {single_acc:.4f} "
                        f"live_flip_average_acc {live_acc:.4f}"
                    )
                    return val_acc, step
                if step < 40:
                    next_eval = step + 5
                elif step < 100:
                    next_eval = step + 1
                elif step < 140:
                    next_eval = step + (1 if val_acc >= 0.46 else 2)
                else:
                    next_eval = step + 10

    return val_acc, MISS_SCORE

def main():
    val_acc, score = train_once()
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()