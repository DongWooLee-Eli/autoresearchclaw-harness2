"""Train once on the prescribed CIFAR-10 split and report final accuracy."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PADDING = 4

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.max_pool2d(self.project(x), 2)
        x = F.gelu(self.norm(x))
        return F.gelu(x + self.refine_norm(self.refine(x)))

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        nn.init.constant_(self.norm2.weight, 0.1)

    def forward(self, x):
        residual = F.gelu(self.norm1(self.conv1(x)))
        return x + self.norm2(self.conv2(residual))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1, bias=False)
        self.stem.weight.requires_grad_(False)
        self.stem.bias = nn.Parameter(torch.zeros(24))
        self.features = nn.Sequential(
            Stage(24, 96),
            Stage(96, 192),
            ResidualBlock(192),
            Stage(192, 384),
            ResidualBlock(384),
            ResidualBlock(384),
        )
        self.classifier = nn.Linear(2 * 384, 10, bias=False)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images.contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T / (values.clamp_min(0) + 0.02).sqrt().unsqueeze(1)
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        peak = x.amax(dim=(2, 3))
        average = x.mean(dim=(2, 3))
        return self.classifier(torch.cat((peak, average), dim=1))

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().div_(255)
    labels = torch.as_tensor(full.targets)[subset.indices].to(device)
    return images, labels

def augment(padded, indices, grid):
    count = indices.numel()
    device = padded.device
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    rows = grid.view(1, 32, 1)
    cols = grid.view(1, 1, 32)
    crop_cols = torch.where(flip, 31 - cols, cols)
    images = padded[indices[:, None, None], rows + offsets[0], crop_cols + offsets[1]]

    centers = torch.randint(32, (2, count, 1, 1), device=device)
    erase = torch.rand((count, 1, 1), device=device) < 0.5
    erase = erase & ((rows - centers[0]).abs() < 4) & ((cols - centers[1]).abs() < 4)
    return images.masked_fill_(erase.unsqueeze(-1), 0).permute(0, 3, 1, 2)

def affine_jitter(images):
    count = images.size(0)
    samples = torch.rand((2, count), device=images.device)
    angle = (samples[0] - 0.5) * (math.pi / 7.5)
    scale = 0.85 + 0.30 * samples[1]
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    zero = torch.zeros_like(cosine)
    matrices = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    grid = F.affine_grid(matrices.reshape(count, 2, 3), images.shape, align_corners=False)
    warped = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
    return warped.contiguous(memory_format=torch.channels_last)

def learning_rate(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return 0.2 + 0.8 * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return 0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2

@torch.inference_mode()
def accuracy(model, images, labels, amp):
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = 2.0 * (model(x).float() + model(x.flip(-1)).float())
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
                crop = padded[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits += model(crop).float() + model(crop.flip(-1)).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Training requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    del train, val, _, full

    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_x[:512])
    padded = F.pad(train_x, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1).contiguous()
    del train_x
    grid = torch.arange(32, device=device)

    averaged = deepcopy(model).train(False).requires_grad_(False)
    decay, no_decay, head, stem_bias = [], [], [], []
    ema_sources, ema_targets = [], []
    for (name, parameter), target in zip(model.named_parameters(), averaged.parameters()):
        if not parameter.requires_grad:
            continue
        ema_sources.append(parameter)
        ema_targets.append(target)
        if name == "stem.bias":
            stem_bias.append(parameter)
        elif name == "classifier.weight":
            head.append(parameter)
        elif parameter.ndim > 1:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.018, "peak_lr": 0.0017},
            {"params": no_decay, "weight_decay": 0.0, "peak_lr": 0.0017},
            {"params": head, "weight_decay": 0.018, "peak_lr": 0.0023},
            {"params": stem_bias, "weight_decay": 0.0, "peak_lr": 0.003},
        ],
        fused=device.type == "cuda",
    )
    for source, target in zip(model.buffers(), averaged.buffers()):
        if source.is_floating_point():
            ema_sources.append(source)
            ema_targets.append(target)

    steps_per_epoch = math.ceil(train_y.numel() / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    stem_schedule_steps = 4 * steps_per_epoch
    step = 0
    for epoch in range(EPOCHS):
        order = torch.randperm(train_y.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            factor = learning_rate(step, total_steps, steps_per_epoch)
            for group in optimizer.param_groups:
                group["lr"] = factor * group["peak_lr"]
            stem_factor = learning_rate(
                min(step, stem_schedule_steps - 1), stem_schedule_steps, steps_per_epoch // 4
            )
            stem_group = optimizer.param_groups[-1]
            stem_group["lr"] = stem_factor * stem_group["peak_lr"]
            optimizer.zero_grad(set_to_none=True)
            x = augment(padded, indices, grid)
            if epoch < 8 and step % 2 == 0:
                x = affine_jitter(x)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_targets, ema_sources, max(0.01, 1 / (step + 1)))
            step += 1
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)

    val_acc = accuracy(averaged, val_x, val_y, amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()