"""Train once on the fixed CIFAR-100 subset and report validation accuracy."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 16
PEAK_LR = 0.001

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = conv_bn(channels, channels)
        self.conv2 = conv_bn(channels, channels)
        self.act = nn.GELU(approximate="tanh")
        nn.init.zeros_(self.conv2[1].weight)

    def forward(self, x):
        return self.act(x + self.conv2(self.act(self.conv1(x))))

def stage(in_channels, out_channels):
    return nn.Sequential(
        nn.MaxPool2d(2),
        conv_bn(in_channels, out_channels),
        nn.GELU(approximate="tanh"),
        ResidualBlock(out_channels),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 48),
            nn.GELU(approximate="tanh"),
            conv_bn(48, 64),
            nn.GELU(approximate="tanh"),
        )
        self.stage1 = stage(64, 128)
        self.stage2 = stage(128, 256)
        self.stage3 = stage(256, 384)
        self.pool = nn.AdaptiveAvgPool2d(2)
        features = (256 + 384) * 4
        self.classifier = nn.Sequential(
            nn.LayerNorm(features),
            nn.Dropout(0.15),
            nn.Linear(features, 100),
        )

    def forward(self, x):
        fine = self.stage2(self.stage1(self.stem(x)))
        coarse = self.stage3(fine)
        features = torch.cat(
            (self.pool(fine).flatten(1), self.pool(coarse).flatten(1)), dim=1
        )
        return self.classifier(features)

def load_split(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).contiguous()
    images = images.to(device, dtype=torch.float32).div_(255.0)
    labels = torch.tensor(dataset.targets, device=device)[subset.indices]
    return images, labels

def augment(padded, indices, grid):
    device = padded.device
    n = indices.numel()
    offsets = torch.randint(0, 9, (2, n, 1, 1), device=device)
    flip = torch.rand(n, 1, 1, device=device) < 0.5
    rows = grid[None, :, None] + offsets[0]
    columns = torch.where(flip, 31 - grid, grid) + offsets[1]
    images = padded[indices[:, None, None], rows, columns]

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

def consistency_loss(logits, teacher, labels):
    temperature = 2.0
    confidence = teacher.softmax(dim=1).gather(1, labels[:, None]).squeeze(1)
    targets = (teacher / temperature).softmax(dim=1)
    divergence = F.kl_div(
        (logits / temperature).log_softmax(dim=1), targets, reduction="none"
    ).sum(dim=1)
    return temperature**2 * (confidence * divergence).mean()

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float() + model(x.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR100
    except ImportError as error:
        raise RuntimeError("Training requires torchvision with CIFAR100 support.") from error

    torch.manual_seed(0)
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
    padded = F.pad(train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    grid = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).requires_grad_(False).train(False)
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
        betas=(0.9, 0.99),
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
        consistency = 0.1 * min(3, max(0, epoch - 2))
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                factor = 0.1 + 0.9 * step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                factor = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = PEAK_LR * factor

            images = augment(padded, indices, grid)
            labels = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images).float()
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
                if consistency > 0:
                    with torch.no_grad():
                        clean = train_images[indices].permute(0, 3, 1, 2)
                        teacher = averaged(clean).float()
                    loss = loss + consistency * consistency_loss(logits, teacher, labels)
            epoch_loss += loss.detach() * indices.numel()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weight = max(0.0075, 1.0 / (step + 1))
                torch._foreach_lerp_(average_parameters, parameters, weight)
                torch._foreach_lerp_(average_stats, stats, weight)
            step += 1

        mean_loss = epoch_loss.item() / len(train)
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()