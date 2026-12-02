import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PADDING = 4
PEAK_LR = 0.0015
MIN_LR = 0.00005

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.1)

    def forward(self, x):
        return F.gelu(x + self.residual(x))

class ConvGroup(nn.Sequential):
    def __init__(self, in_channels, out_channels, blocks):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels) for _ in range(blocks)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            ConvGroup(24, 128, blocks=2),
            ConvGroup(128, 256, blocks=2),
            ConvGroup(256, 512, blocks=2),
        )
        self.classifier = nn.Linear(512, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        centered = patches - patches.mean(dim=0)
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        features = self.features(self.whiten(x))
        pooled = 0.5 * (features.amax(dim=(2, 3)) + features.mean(dim=(2, 3)))
        return self.classifier(pooled)

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device=device, dtype=torch.float32)
    labels = torch.tensor([full.targets[i] for i in subset.indices], device=device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augment(padded, indices, pixels):
    device = padded.device
    shape = (len(indices), 1, 1)
    top = torch.randint(2 * PADDING + 1, shape, device=device)
    left = torch.randint(2 * PADDING + 1, shape, device=device)
    flip = torch.rand(shape, device=device) < 0.5
    rows = top + pixels.view(1, -1, 1)
    columns = pixels.view(1, 1, -1)
    columns = left + torch.where(flip, 31 - columns, columns)
    return padded[indices.view(-1, 1, 1), rows, columns].permute(0, 3, 1, 2)

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:
        raise RuntimeError("This experiment requires torchvision with CIFAR10 support.") from exc

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    padded = F.pad(train_x, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    averaged = deepcopy(model).requires_grad_(False).train(False)
    weights = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    biases = [p for p in model.parameters() if p.requires_grad and p.ndim == 1]
    optimizer = torch.optim.AdamW(
        [{"params": weights, "weight_decay": 0.02}, {"params": biases, "weight_decay": 0.0}],
        lr=PEAK_LR, betas=(0.9, 0.99), fused=device.type == "cuda",
    )
    current = [p for p in model.parameters() if p.requires_grad]
    average = [q for p, q in zip(model.parameters(), averaged.parameters()) if p.requires_grad]
    current += [b for b in model.buffers() if b.is_floating_point()]
    average += [b for b in averaged.buffers() if b.is_floating_point()]
    steps_per_epoch = math.ceil(len(train_y) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    average_start = 6 * steps_per_epoch
    step = 0

    for _ in range(EPOCHS):
        order = torch.randperm(len(train_y), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                lr = PEAK_LR * (0.2 + 0.8 * step / warmup_steps)
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                lr = MIN_LR + (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            images = augment(padded, indices, pixels)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                logits = model(images)
                loss = F.cross_entropy(logits.float(), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            if step >= average_start:
                with torch.no_grad():
                    torch._foreach_lerp_(average, current, 1.0 if step == average_start else 0.01)
            step += 1

    correct = torch.zeros((), dtype=torch.long, device=device)
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            for images, labels in zip(val_x.split(256), val_y.split(256)):
                logits = averaged(images).float() + averaged(images.flip(-1)).float()
                correct += (logits.argmax(dim=1) == labels).sum()
    print(f"val_acc: {correct.item() / len(val_y):.4f}")

if __name__ == "__main__":
    main()