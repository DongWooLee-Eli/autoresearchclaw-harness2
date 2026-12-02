"""Train on the fixed CIFAR-10 subset and report final validation accuracy."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 8
PAD = 4
PEAK_LR = 0.0008
MIN_LR = 0.00004

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    labels = torch.tensor([full.targets[i] for i in subset.indices], device=device)
    images = images.float().mul_(2 / 255).sub_(1).permute(0, 3, 1, 2)
    return images, labels

def resample(images, theta):
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(
        images, grid, mode="bicubic", padding_mode="reflection", align_corners=False
    )

def augment(images, pixels, use_cutout):
    batch_size = images.size(0)
    device = images.device
    noise = torch.rand((7, batch_size), device=device)
    affine = noise[0] < 0.65
    angle = (noise[1] - 0.5) * (math.pi / 7.5) * affine
    scale = 1 + (noise[2] - 0.5) * 0.40 * affine
    flip = torch.where(noise[3] < 0.5, -1.0, 1.0)
    offsets = (noise[4:6] * (2 * PAD + 1)).floor() - PAD
    aspect = 1 + (noise[6] - 0.5) * 0.16 * affine
    scale_x = scale * aspect
    scale_y = scale / aspect
    cos, sin = angle.cos(), angle.sin()
    theta = torch.stack(
        (
            cos * scale_x * flip, -sin * scale_y, offsets[0] / 16,
            sin * scale_x * flip, cos * scale_y, offsets[1] / 16,
        ),
        dim=1,
    ).reshape(batch_size, 2, 3)
    crops = resample(images, theta)
    contrast = 0.8 + 0.4 * torch.rand((batch_size, 1, 1, 1), device=device)
    color_offset = 0.14 * torch.rand((batch_size, 3, 1, 1), device=device) - 0.07
    crops = crops * contrast + color_offset
    if use_cutout:
        shape = (batch_size, 1, 1)
        centers = torch.randint(32, (2, *shape), device=device)
        mask_rows = (pixels[None, :, None] - centers[0]).abs() < 5
        mask_cols = (pixels[None, None, :] - centers[1]).abs() < 5
        erase = torch.rand(shape, device=device) < 0.5
        crops = crops.masked_fill((mask_rows & mask_cols & erase)[:, None], 0)
    return crops.contiguous(memory_format=torch.channels_last)

def learning_rate(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return PEAK_LR * (0.1 + 0.9 * (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return MIN_LR + (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * progress)) / 2

@torch.no_grad()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    shifts = ((-2, -2), (-2, 2), (2, -2), (2, 2))
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2,) * 4, mode="reflect")
        views = [(x, 4)]
        for dy, dx in shifts:
            views.append((padded[:, :, 2 + dy : 34 + dy, 2 + dx : 34 + dx], 1))
        for scale in (0.9, 1.1):
            theta = x.new_tensor([[scale, 0, 0], [0, scale, 0]])
            views.append((resample(x, theta.expand(x.size(0), -1, -1)), 2))
        logits = torch.zeros((x.size(0), 10), device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for crop, weight in views:
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits.add_(model(crop).float(), alpha=weight)
                logits.add_(model(crop.flip((3,))).float(), alpha=weight)
        correct += logits.argmax(dim=1).eq(y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    on_cuda = device.type == "cuda"
    use_amp = on_cuda and torch.cuda.is_bf16_supported()
    if on_cuda:
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_images)
    pixels = torch.arange(32, device=device)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=PEAK_LR,
        weight_decay=0.02,
        fused=on_cuda,
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch

    average = deepcopy(model).requires_grad_(False)
    average_state = list(average.parameters()) + [
        buf for buf in average.buffers() if buf.is_floating_point()
    ]
    model_state = list(model.parameters()) + [
        buf for buf in model.buffers() if buf.is_floating_point()
    ]
    step = 0
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(steps_per_epoch):
            x = augment(train_images[indices], pixels, use_cutout=epoch >= 1)
            y = train_labels[indices]
            optimizer.param_groups[0]["lr"] = learning_rate(step, total_steps, steps_per_epoch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                weight = max(0.00375, 1 / (step + 1))
                torch._foreach_lerp_(average_state, model_state, weight)
            step += 1

    val_acc = accuracy(average, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()