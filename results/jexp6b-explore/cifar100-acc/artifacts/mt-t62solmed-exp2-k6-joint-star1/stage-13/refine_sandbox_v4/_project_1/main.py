"""Train once on the fixed CIFAR-100 subset and report validation accuracy."""

import copy
import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR100

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 32
PEAK_LR = 0.0015

def load_split(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).contiguous()
    images = images.to(device, dtype=torch.float32).div_(255.0)
    labels = torch.tensor(dataset.targets, device=device)[subset.indices]
    return images, labels

def augment(images, grid):
    device = images.device
    n = images.shape[0]
    angle = torch.empty(n, device=device).uniform_(-0.18, 0.18)
    scale = torch.empty(n, device=device).uniform_(0.85, 1.12)
    shift = torch.empty(2, n, device=device).uniform_(-0.23, 0.23)
    flip = torch.randint(0, 2, (n,), device=device) * 2 - 1
    c = angle.cos() * scale
    s = angle.sin() * scale
    theta = torch.stack((c * flip, -s, shift[0], s * flip, c, shift[1]), dim=1)
    x = images.permute(0, 3, 1, 2)
    sample_grid = F.affine_grid(theta.reshape(n, 2, 3), x.shape, align_corners=False)
    images = F.grid_sample(
        x, sample_grid, padding_mode="reflection", align_corners=False
    ).permute(0, 2, 3, 1)

    centers = torch.randint(0, 32, (2, n, 1, 1), device=device)
    cutout = (
        ((grid[None, :, None] - centers[0]).abs() < 4)
        & ((grid[None, None, :] - centers[1]).abs() < 4)
        & (torch.rand(n, 1, 1, device=device) < 0.5)
    )
    contrast = torch.empty(n, 1, 1, 1, device=device).uniform_(0.8, 1.2)
    brightness = torch.empty(n, 1, 1, 1, device=device).uniform_(-0.2, 0.2)
    images = images * contrast + brightness
    return images.masked_fill(cutout[..., None], 0).permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float() + model(x.flip((3,))).float()
            for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
                view = padded[:, :, row:row + 32, col:col + 32]
                logits += 0.25 * (model(view).float() + model(view.flip((3,))).float())
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    mix_rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR100(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    std, mean = torch.std_mean(train_images, dim=(0, 1, 2), unbiased=False)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    grid = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).requires_grad_(False)
    average_parameters = list(averaged.parameters())
    parameters = list(model.parameters())
    average_stats = [b for b in averaged.buffers() if b.is_floating_point()]
    stats = [b for b in model.buffers() if b.is_floating_point()]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in parameters if p.ndim > 1]},
            {"params": [p for p in parameters if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    step = 0

    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = torch.zeros((), device=device)
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                factor = 0.1 + 0.9 * step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                factor = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = PEAK_LR * factor

            images = augment(train_images[indices], grid)
            labels = train_labels[indices]
            mix_weight = 0.0
            if epoch < EPOCHS - 2 and mix_rng.random() < 0.3:
                mix_weight = mix_rng.uniform(0.1, 0.3)
                images = images.lerp(images.flip((0,)), mix_weight)
            images = images.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
                if mix_weight:
                    mixed_loss = F.cross_entropy(
                        logits, labels.flip((0,)), label_smoothing=0.05
                    )
                    loss = loss.lerp(mixed_loss, mix_weight)
            epoch_loss += loss.detach() * indices.numel()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weight = max(0.015, 1.0 / (step + 1))
                torch._foreach_lerp_(average_parameters, parameters, weight)
                torch._foreach_lerp_(average_stats, stats, weight)
            step += 1

        mean_loss = epoch_loss.item() / len(train)
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()