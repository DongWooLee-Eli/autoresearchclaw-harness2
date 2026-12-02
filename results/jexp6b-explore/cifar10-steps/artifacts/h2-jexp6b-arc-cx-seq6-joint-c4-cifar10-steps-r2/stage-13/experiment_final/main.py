import json
import math

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 9
BATCH_SIZE = 64
SHIFT = 1

@torch.no_grad()
def update_convolutions(kernels, momentum_buffers, lr, beta):
    for weight, momentum in zip(kernels, momentum_buffers):
        gradient = weight.grad
        momentum.lerp_(gradient, 1 - beta)
        update = gradient.lerp(momentum, beta).flatten(1)
        fan_in = update.shape[1]
        # The flattened convolution has fewer rows than columns.
        update = update / update.norm().clamp_min(1e-7)
        if weight.is_cuda:
            update = update.to(torch.bfloat16)
        for _ in range(5):
            gram = update @ update.T
            polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
            update = 3.4445 * update + polynomial @ update
        # Scale the orthogonalized direction to a comparable per-weight RMS.
        scale = 0.2 * math.sqrt(fan_in)
        weight.mul_(1 - lr * 0.02)
        weight.add_(update.reshape_as(weight), alpha=-lr * scale)

def batch_order(labels, class_counts, class_starts):
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    grouped = shuffled[labels[shuffled].argsort(stable=True)]
    classes = labels[grouped]
    positions = torch.arange(labels.numel(), device=labels.device) - class_starts[classes]
    progress = (positions + 0.5) / class_counts[classes]
    return grouped[progress.argsort(stable=True)]

def augment(images, indices, pixels):
    device = images.device
    count = indices.numel()
    offsets = torch.randint(2 * SHIFT + 1, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    yy = offsets[0] + pixels[None, :, None]
    xx = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    return images[indices[:, None, None], yy, xx].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, calibration_batch=None):
    # Refresh running statistics with the updated weights on training images.
    # Keep this temporary so validation cadence cannot change later updates.
    norm_layers = []
    if calibration_batch is not None:
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                buffers = (layer.running_mean, layer.running_var, layer.num_batches_tracked)
                norm_layers.append((layer, layer.momentum, buffers, tuple(b.clone() for b in buffers)))
                layer.momentum = 0.5
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            model(calibration_batch)

    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip((-1,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    for layer, momentum, buffers, saved in norm_layers:
        layer.momentum = momentum
        for buffer, previous in zip(buffers, saved):
            buffer.copy_(previous)
    model.train()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))

    def load(split):
        images = torch.from_numpy(full.data[split.indices]).to(device=device, dtype=torch.float32)
        labels = torch.tensor([full.targets[i] for i in split.indices], device=device)
        return images / 255.0, labels

    train_images, train_labels = load(train)
    val_images, val_labels = load(val)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images = ((train_images - mean) / std).permute(0, 3, 1, 2)
    val_images = ((val_images - mean) / std).permute(0, 3, 1, 2)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[:512])
    train_images = F.pad(train_images, (SHIFT,) * 4, mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    kernels = [parameter for parameter in trainable if parameter.ndim == 4]
    momentum_buffers = [torch.zeros_like(weight) for weight in kernels]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in trainable if parameter.ndim != 4],
        lr=0.003, betas=(0.9, 0.98), weight_decay=0.02, fused=device.type == "cuda",
    )
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    class_counts = train_labels.bincount(minlength=10)
    class_starts = class_counts.cumsum(0) - class_counts
    steps = 0
    next_validation = 12
    val_acc = 0.0
    for _ in range(EPOCHS):
        order = batch_order(train_labels, class_counts, class_starts)
        for indices in order.split(BATCH_SIZE):
            steps += 1
            decay = max(0.15, 0.5 ** (max(0, steps - 64) / 120))
            schedule = min(1, (steps + 1) / 4) * decay
            optimizer.param_groups[0]["lr"] = 0.003 * schedule
            for weight in kernels:
                weight.grad = None
            optimizer.zero_grad(set_to_none=True)
            images = augment(train_images, indices, pixels)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(images), train_labels[indices])
            loss.backward()
            # Increase the initial update size while keeping momentum responsive.
            initial = max(0.0, 1 - (steps - 1) / 32)
            conv_lr = (0.009 + 0.003 * initial) * schedule
            beta = 0.9 - 0.12 * initial
            update_convolutions(kernels, momentum_buffers, lr=conv_lr, beta=beta)
            optimizer.step()

            if steps == next_validation or steps == total_steps:
                calibration_batch = images if steps <= 40 else None
                val_acc = accuracy(model, val_images, val_labels, calibration_batch)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    break
                if steps < 40:
                    interval = 1
                elif steps < 160:
                    interval = 4
                else:
                    interval = 10
                next_validation = steps + interval
        if val_acc >= 0.50:
            break

    reached = steps if val_acc >= 0.50 else None
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()