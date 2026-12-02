"""Train once on the fixed CIFAR-10 subset and score the full validation split."""
import math
from contextlib import nullcontext
from copy import deepcopy

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 8
PEAK_LR = 0.003 * math.sqrt(BATCH_SIZE / 64)
STEM_LR_SCALE = 0.15
PADDING = 3
EMA_START_EPOCH = 5
EMA_DECAY = 0.98 ** (BATCH_SIZE / 64)

def load_split(full, split, device):
    images = torch.from_numpy(full.data[split.indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().div_(255.0)
    labels = torch.tensor(full.targets, dtype=torch.long)[split.indices].to(device)
    return images, labels

def warp(x, angle, scale):
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    zero = torch.zeros_like(cosine)
    theta = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    grid = F.affine_grid(theta.reshape(-1, 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)

def augment(padded, indices, coordinates):
    device = padded.device
    count = indices.numel()
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1, 1), device=device)
    rows = offsets[0] + coordinates.view(1, 32, 1)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    cols = coordinates.view(1, 1, 32)
    cols = offsets[1] + torch.where(flip, 31 - cols, cols)
    x = padded[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

    # Preserve crisp integer crops for half the samples.
    jitter = torch.rand((count, 4), device=device)
    angle = (2 * jitter[:, 0] - 1) * math.radians(12)
    scale = 0.88 + 0.24 * jitter[:, 1]
    warped = warp(x, angle, scale)
    x = torch.where(jitter[:, 2, None, None, None] < 0.5, x, warped)

    contrast = 0.85 + 0.30 * jitter[:, 3, None, None, None]
    channel_shift = (torch.rand((count, 3, 1, 1), device=device) - 0.5) * 0.12
    x = ((x - 0.5) * contrast + 0.5 + channel_shift).clamp_(0, 1)
    return x.contiguous(memory_format=torch.channels_last)

@torch.no_grad()
def update_average(average, model):
    for target, source in zip(average.parameters(), model.parameters()):
        if source.requires_grad:
            target.lerp_(source, 1 - EMA_DECAY)
    for target, source in zip(average.buffers(), model.buffers()):
        if source.is_floating_point():
            target.lerp_(source, 1 - EMA_DECAY)
        else:
            target.copy_(source)

def precision(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()

def flip_logits(model, x):
    x = x.contiguous(memory_format=torch.channels_last)
    with precision(x.device):
        return (model(x).float() + model(x.flip((3,))).float()) * 0.5

@torch.inference_mode()
def accuracy(model, images, labels):
    model.train(False)
    flip_correct = torch.zeros((), dtype=torch.long, device=images.device)
    crop_correct = torch.zeros_like(flip_correct)
    correct = torch.zeros_like(flip_correct)
    for x, y in zip(images.split(256), labels.split(256)):
        center = flip_logits(model, x)
        padded = F.pad(x, (2,) * 4, mode="reflect")
        crops = torch.zeros_like(center)
        for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
            crops += flip_logits(model, padded[:, :, row:row + 32, col:col + 32])
        crops *= 0.25

        affine = torch.zeros_like(center)
        for degrees, scale in ((-8, 0.94), (-8, 1.06), (8, 0.94), (8, 1.06)):
            angle = x.new_full((x.size(0),), math.radians(degrees))
            affine += flip_logits(model, warp(x, angle, scale))
        affine *= 0.25

        crop_logits = (0.50 * center + 0.35 * crops) / 0.85
        logits = 0.85 * crop_logits + 0.15 * affine
        flip_correct += center.argmax(dim=1).eq(y).sum()
        crop_correct += crop_logits.argmax(dim=1).eq(y).sum()
        correct += logits.argmax(dim=1).eq(y).sum()

    print(f"flip_only_accuracy: {flip_correct.item() / labels.numel():.4f}")
    print(f"flip_and_crop_accuracy: {crop_correct.item() / labels.numel():.4f}")
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    coordinates = torch.arange(32, device=device)

    stem_params = list(model.whiten.parameters())
    stem_ids = {id(parameter) for parameter in stem_params}
    body_params = [parameter for parameter in model.parameters() if id(parameter) not in stem_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": body_params},
            {"params": stem_params, "lr": PEAK_LR * STEM_LR_SCALE, "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    warmup_steps = total_steps // 10
    step = 0
    average = None
    for epoch in range(EPOCHS):
        if epoch == EMA_START_EPOCH:
            average = deepcopy(model).requires_grad_(False)
        order = torch.randperm(len(train), device=device)
        epoch_loss = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                scale = 0.2 + 0.8 * step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                scale = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * scale
            optimizer.param_groups[1]["lr"] = PEAK_LR * scale * STEM_LR_SCALE

            x = augment(padded, indices, coordinates)
            optimizer.zero_grad(set_to_none=True)
            with precision(device):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            if average is not None:
                update_average(average, model)
            epoch_loss += loss.detach() * indices.numel()
            step += 1
        mean_loss = epoch_loss.item() / len(train)
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(average, val_images, val_labels)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()