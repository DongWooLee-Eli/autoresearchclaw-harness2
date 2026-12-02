"""Measure optimizer steps to 50% validation accuracy on CIFAR-10."""

import json
import math

import torch
from torch.nn import functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN


ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10


def tensors(subset, device):
    indices = torch.as_tensor(subset.indices)
    images = torch.from_numpy(subset.dataset.data)[indices].to(
        device=device, dtype=torch.float32
    )
    images = images.permute(0, 3, 1, 2).div_(255).sub_(0.5)
    labels = torch.as_tensor(subset.dataset.targets)[indices].to(device)
    return images, labels


def learning_rate(step):
    peak = 0.0025
    floor = 0.00055
    if step <= 8:
        return peak * (0.25 + 0.75 * step / 8)
    progress = min((step - 8) / 64, 1.0)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def stratified_order(class_indices, size, generator):
    device = class_indices[0].device
    positions = torch.empty(size, device=device)
    for indices in class_indices:
        count = indices.numel()
        permutation = torch.randperm(count, generator=generator, device=device)
        # Scatter each class across the epoch in proportion to its frequency.
        offsets = torch.rand(count, generator=generator, device=device)
        positions[indices[permutation]] = (torch.arange(count, device=device) + offsets) / count
    return positions.argsort()


@torch.inference_mode()
def accuracy(model, images, labels, amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=amp):
        for batch, targets in zip(images.split(512), labels.split(512)):
            logits = model(batch).float() + model(batch.flip((3,))).float()
            correct += (logits.argmax(dim=1) == targets).sum()
    model.train()
    return correct.item() / labels.numel()


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = tensors(train, device)
    val_images, val_labels = tensors(val, device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate(1),
        betas=(0.85, 0.95),
        weight_decay=0.02,
        fused=device.type == "cuda",
    )

    class_indices = [(train_labels == label).nonzero().flatten() for label in range(10)]
    sampler_rng = torch.Generator(device=device).manual_seed(0)
    steps = 0
    reached = None
    final_step = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    for _ in range(EPOCHS):
        order = stratified_order(class_indices, len(train), sampler_rng)
        for indices in order.split(BATCH_SIZE):
            images = train_images[indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            images = torch.where(flip, images.flip((3,)), images)
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(images), train_labels[indices])
            loss.backward()
            optimizer.step()
            steps += 1

            interval = 2 if 48 <= steps <= 110 else 10
            if (steps >= 20 and steps % interval == 0) or steps == final_step:
                val_acc = accuracy(model, val_images, val_labels, amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")


if __name__ == "__main__":
    main()