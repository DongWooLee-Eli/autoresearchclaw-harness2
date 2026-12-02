"""Train on the fixed CIFAR-100 subset and report final validation accuracy."""

import math
from copy import deepcopy

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 32
PEAK_LR = 0.0013

def load_split(subset, device):
    images = torch.from_numpy(subset.dataset.data[subset.indices]).to(device)
    labels = torch.tensor(subset.dataset.targets, dtype=torch.long)
    return images, labels[subset.indices].to(device)

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(1.0 / 64).sub_(2.0)

def augment(padded, indices, pixels, affine=False):
    size = indices.numel()
    device = padded.device
    offsets = torch.randint(0, 9, (2, size, 1, 1), device=device)
    flip = torch.rand(size, 1, 1, device=device) < 0.5
    rows = offsets[0] + pixels.view(1, 32, 1)
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    batch = normalize(padded[indices[:, None, None], rows, cols])

    gains = torch.rand(size, 1, 1, 1, device=device) * 0.30 + 0.85
    shifts = torch.rand(size, 3, 1, 1, device=device) * 0.24 - 0.12
    batch.mul_(gains).add_(shifts)

    if affine:
        angles = (torch.rand(size, device=device) - 0.5) * 0.42
        scales = 0.86 + 0.28 * torch.rand(size, device=device)
        cosine = scales * angles.cos()
        sine = scales * angles.sin()
        zeros = torch.zeros_like(cosine)
        theta = torch.stack((cosine, -sine, zeros, sine, cosine, zeros), dim=1)
        grid = F.affine_grid(theta.reshape(size, 2, 3), batch.shape, align_corners=False)
        batch = F.grid_sample(batch, grid, padding_mode="reflection", align_corners=False)
        batch = batch.contiguous(memory_format=torch.channels_last)

    centers = torch.randint(0, 32, (2, size, 1, 1), device=device)
    mask = (
        ((pixels.view(1, 32, 1) - centers[0]).abs() < 4)
        & ((pixels.view(1, 1, 32) - centers[1]).abs() < 4)
        & (torch.rand(size, 1, 1, device=device) < 0.35)
    )
    return batch.masked_fill_(mask[:, None], 0.0)

def prediction(model, images):
    logits, auxiliary = model(images, return_auxiliary=True)
    return logits.float() + 0.15 * auxiliary.float()

@torch.no_grad()
def accuracy(model, images, labels, amp):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = prediction(model, x) + prediction(model, x.flip(-1))
            for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
                view = padded[:, :, row:row + 32, col:col + 32]
                view = view.contiguous(memory_format=torch.channels_last)
                logits.add_(prediction(model, view), alpha=0.25)
                logits.add_(prediction(model, view.flip(-1)), alpha=0.25)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    full = torchvision.datasets.CIFAR100(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(train, device)
    val_images, val_labels = load_split(val, device)
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
    ).permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(normalize(train_images))
    averaged = deepcopy(model).requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    averaged_parameters = [averaged.get_parameter(name) for name in trainable_names]
    buffers = [buf for buf in model.buffers() if buf.is_floating_point()]
    averaged_buffers = [buf for buf in averaged.buffers() if buf.is_floating_point()]
    optimizer = torch.optim.AdamW(
        parameters, lr=PEAK_LR, weight_decay=0.025, fused=amp
    )

    steps_per_epoch = math.ceil(train_labels.numel() / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup = steps_per_epoch // 2
    decay_start = steps_per_epoch * 2
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup:
                multiplier = 0.1 + 0.9 * step / warmup
            elif step < decay_start:
                multiplier = 1.0
            else:
                progress = (step - decay_start) / (total_steps - decay_start - 1)
                multiplier = 0.05 + 0.475 * (1.0 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = PEAK_LR * multiplier

            x = augment(padded, indices, pixels, affine=epoch > 0 and step % 3 == 1)
            y = train_labels[indices]
            targets = F.one_hot(y, num_classes=100).float()
            if 2 <= epoch < 8 and step % 3 == 0:
                order_in_batch = torch.randperm(y.numel(), device=device)
                weight = 0.65 + 0.25 * torch.rand((), device=device)
                x = x[order_in_batch].lerp_(x, weight)
                x = x.contiguous(memory_format=torch.channels_last)
                targets = targets[order_in_batch].lerp_(targets, weight)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, auxiliary = model(x, return_auxiliary=True)
                loss = F.cross_entropy(
                    logits.float(), targets, label_smoothing=0.04
                )
                auxiliary_loss = F.cross_entropy(
                    auxiliary.float(), targets, label_smoothing=0.04
                )
                loss = loss + 0.2 * auxiliary_loss
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weight = max(0.02, 1.0 / (step + 1))
                torch._foreach_lerp_(averaged_parameters, parameters, weight)
                torch._foreach_lerp_(averaged_buffers, buffers, weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()