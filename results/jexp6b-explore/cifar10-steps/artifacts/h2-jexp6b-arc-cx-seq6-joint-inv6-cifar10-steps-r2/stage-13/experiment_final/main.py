"""Train on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

import json
import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import random_split

from model import CNN, fit_whitening

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def cache_split(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device, dtype=torch.float32)
    images.mul_(1 / 127.5).sub_(1)
    targets = torch.tensor(dataset.targets)[indices].to(device)
    return images, targets

def stratified_order(class_indices, priorities):
    shuffled = [
        indices[torch.randperm(indices.numel(), device=indices.device)]
        for indices in class_indices
    ]
    return torch.cat(shuffled)[priorities]

def augment(images, indices, pixels, radius):
    batch_size = indices.numel()
    offsets = torch.randint(
        2 - radius, 3 + radius, (2, batch_size, 1, 1), device=images.device
    )
    flip = torch.rand((batch_size, 1, 1), device=images.device) < 0.5
    rows = pixels[None, :, None] + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    return images[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

def learning_rate(step):
    if step <= 6:
        return 0.003 * (0.25 + 0.75 * step / 6)
    progress = min(max((step - 12) / 30, 0.0), 1.0)
    return 0.00065 + 0.00235 * (1 + math.cos(math.pi * progress)) / 2

@contextmanager
def use_averaged_weights(parameters, average):
    with torch.no_grad():
        original = [p.clone() for p in parameters]
        for p, value in zip(parameters, average):
            p.copy_(value)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, value in zip(parameters, original):
                p.copy_(value)

@contextmanager
def calibrated_statistics(model, images, mixed_precision):
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    saved = [
        (
            layer.running_mean.clone(),
            layer.running_var.clone(),
            layer.num_batches_tracked.clone(),
            layer.momentum,
        )
        for layer in norms
    ]
    try:
        model.train()
        for layer in norms:
            layer.reset_running_stats()
        with torch.inference_mode(), torch.autocast(
            images.device.type, dtype=torch.bfloat16, enabled=mixed_precision
        ):
            for count, batch in enumerate(images.split(128), start=1):
                for layer in norms:
                    layer.momentum = 1 / count
                model(batch)
        yield
    finally:
        for layer, (mean, var, count, momentum) in zip(norms, saved):
            layer.running_mean.copy_(mean)
            layer.running_var.copy_(var)
            layer.num_batches_tracked.copy_(count)
            layer.momentum = momentum
        model.train()

@torch.inference_mode()
def validation_views(images):
    images = images.permute(0, 3, 1, 2)
    padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
    views = [images, images.flip((3,))]
    for start in (0, 2):
        shifted = padded[:, :, start:start + 32, start:start + 32]
        shifted = shifted.contiguous(memory_format=torch.channels_last)
        views.extend((shifted, shifted.flip((3,))))
    return views

@torch.inference_mode()
def validate(model, views, targets, mixed_precision):
    model.train(False)
    correct = torch.zeros((), device=targets.device, dtype=torch.long)
    with torch.autocast(targets.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        for start in range(0, targets.numel(), 256):
            batch = slice(start, start + 256)
            labels = targets[batch]
            logits = torch.zeros((labels.numel(), 10), device=targets.device)
            for view, weight in zip(views, (0.25, 0.25, 0.125, 0.125, 0.125, 0.125)):
                combined = model(view[batch])
                logits.add_(combined.float(), alpha=weight)
            correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / targets.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_targets = cache_split(full, train, device)
    val_images, val_targets = cache_split(full, val, device)
    weight, bias = fit_whitening(train_images)
    model = CNN(weight.cpu(), bias.cpu()).to(device=device, memory_format=torch.channels_last)
    calibration_images = train_images[:1024].permute(0, 3, 1, 2).clone()
    train_images = F.pad(train_images.permute(0, 3, 1, 2), (2, 2, 2, 2), mode="reflect")
    train_images = train_images.permute(0, 2, 3, 1).contiguous()
    views = validation_views(val_images)
    pixels = torch.arange(32, device=device)
    class_indices = [(train_targets == label).nonzero().flatten() for label in range(10)]
    # Interleave classes by fractional progress through their independently shuffled lists.
    positions = [
        (torch.arange(indices.numel(), device=device) + 0.5) / indices.numel()
        for indices in class_indices
    ]
    priorities = torch.cat(positions).argsort(stable=True)

    parameters = [param for param in model.parameters() if param.requires_grad]
    average = [param.detach().clone() for param in parameters]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate(1),
        betas=(0.85, 0.95),
        weight_decay=0.01,
        fused=True if device.type == "cuda" else None,
    )
    steps, score = 0, 10**9
    val_acc = 0.0
    next_eval = 10
    last_step = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    for _ in range(EPOCHS):
        order = stratified_order(class_indices, priorities)
        for indices in order.split(BATCH_SIZE):
            inputs = augment(train_images, indices, pixels, radius=1 if steps < 64 else 2)
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                logits = model(inputs)
                loss = F.cross_entropy(logits, train_targets[indices])
            loss.backward()
            optimizer.step()
            steps += 1
            with torch.no_grad():
                torch._foreach_lerp_(average, parameters, 1.0 if steps == 1 else 0.55)

            if steps == next_eval or steps == last_step:
                with use_averaged_weights(parameters, average), calibrated_statistics(
                    model, calibration_images, mixed_precision
                ):
                    val_acc = validate(model, views, val_targets, mixed_precision)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                interval = 10
                if 26 <= steps < 52 or (steps < 120 and val_acc >= 0.48):
                    interval = 1
                elif steps < 150 and val_acc >= 0.44:
                    interval = 2
                next_eval = steps + interval
                if steps < 26:
                    next_eval = min(next_eval, 26)
        if score == steps:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()