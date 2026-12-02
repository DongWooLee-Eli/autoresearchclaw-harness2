"""Train once on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""

import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN, whitening_filters

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
PAD = 2

def load_subset(subset, device):
    dataset = subset.dataset
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device, dtype=torch.float32)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augment(images, indices, pixels):
    batch_size = indices.numel()
    offsets = torch.randint(2 * PAD + 1, (2, batch_size, 1), device=images.device)
    flip = torch.rand((batch_size, 1), device=images.device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    crops = images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return crops.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, flipped, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=images.device)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        for start in range(0, len(labels), 256):
            end = start + 256
            logits = model(images[start:end]).float() + model(flipped[start:end]).float()
            correct += (logits.argmax(dim=1) == labels[start:end]).sum()
    return correct.item() / len(labels)

class HybridOptimizer(torch.optim.AdamW):
    """Use orthogonalized momentum for convolution kernels and AdamW elsewhere."""

    def __init__(self, model, lr):
        trainable = [param for param in model.parameters() if param.requires_grad]
        super().__init__(
            [param for param in trainable if param.ndim != 4],
            lr=lr,
            betas=(0.85, 0.98),
            weight_decay=0.01,
        )
        self.kernels = [
            (param, torch.zeros_like(param)) for param in trainable if param.ndim == 4
        ]

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for kernel, _ in self.kernels:
            if set_to_none:
                kernel.grad = None
            elif kernel.grad is not None:
                kernel.grad.zero_()

    @torch.no_grad()
    def step(self, step_number):
        lr = self.param_groups[0]["lr"]
        # Increase feature learning early, then return to the reference rate.
        progress = min(max((step_number - 20) / 45, 0.0), 1.0)
        kernel_lr = lr * (1.0 + 0.25 * (1 + math.cos(math.pi * progress)))
        for kernel, momentum in self.kernels:
            if kernel.grad is None:
                continue
            momentum.lerp_(kernel.grad, 0.1)
            direction = kernel.grad.lerp(momentum, 0.9).flatten(1)
            update = direction / direction.norm().clamp_min(1e-7)
            if update.is_cuda:
                update = update.to(torch.bfloat16)
            for _ in range(5):
                gram = update @ update.T
                correction = -4.7750 * gram + 2.0315 * (gram @ gram)
                update = 3.4445 * update + correction @ update
            scale = 0.2 * math.sqrt(max(direction.shape))
            kernel.mul_(1 - kernel_lr * 0.01).add_(
                update.reshape_as(kernel), alpha=-kernel_lr * scale
            )
        super().step()

def learning_rate(step):
    if step <= 8:
        return 0.001 + 0.003 * step / 8
    if step <= 100:
        progress = (step - 8) / 92
        return 0.001 + 0.0015 * (1 + math.cos(math.pi * progress))
    progress = min((step - 100) / 300, 1.0)
    return 0.0004 + 0.0003 * (1 + math.cos(math.pi * progress))

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(train, device)
    val_images, val_labels = load_subset(val, device)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    val_flipped = val_images.flip((3,)).contiguous(memory_format=torch.channels_last)

    model = CNN(whitening_filters(train_images).cpu()).to(
        device=device, memory_format=torch.channels_last
    )
    padded = F.pad(train_images, (PAD,) * 4, mode="reflect").permute(0, 2, 3, 1)
    padded = padded.contiguous()
    del train_images
    pixels = torch.arange(32, device=device)
    optimizer = HybridOptimizer(model, lr=learning_rate(1))

    steps = 0
    val_acc = 0.0
    last_check = -1
    next_check = 28
    reached = None
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            images = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss = F.cross_entropy(model(images), train_labels[indices])
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            loss.backward()
            optimizer.step(steps + 1)
            steps += 1
            if steps == next_check:
                last_check = steps
                val_acc = accuracy(model, val_images, val_flipped, val_labels)
                print(f"step {steps} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                if steps < 32 or 64 <= steps < 96:
                    next_check = steps + 2
                elif steps < 64:
                    next_check = steps + 1
                else:
                    next_check = steps + 8
                model.train()
        if reached is not None:
            break

    if reached is None and steps != last_check:
        val_acc = accuracy(model, val_images, val_flipped, val_labels)
        if val_acc >= 0.50:
            reached = steps
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()