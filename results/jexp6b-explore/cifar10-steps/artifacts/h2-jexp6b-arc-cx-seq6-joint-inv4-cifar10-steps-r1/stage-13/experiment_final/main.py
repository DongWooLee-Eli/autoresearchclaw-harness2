"""Train on the fixed CIFAR-10 subset until full validation reaches 50%."""

import json
import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        shortcut = self.downsample(x)
        return F.gelu(shortcut + 0.5 * self.refine(F.gelu(shortcut)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.weight.requires_grad_(False)
        nn.init.zeros_(self.stem.bias)
        self.features = nn.Sequential(
            ConvBlock(24, 80),
            ConvBlock(80, 160),
            ConvBlock(160, 224),
        )
        self.classifier = nn.Linear(224, 10, bias=False)
        self.spatial_classifier = nn.Linear(4 * (160 + 224), 10, bias=False)
        self.shallow_classifier = nn.Linear(16 * 80, 10, bias=False)
        nn.init.zeros_(self.shallow_classifier.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].float(), 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0).reshape_as(self.stem.weight)
        self.stem.weight.copy_(filters)

    def forward(self, x):
        x = self.features[0](F.gelu(self.stem(x)))
        middle = self.features[1](x)
        final = self.features[2](middle)
        spatial = torch.cat(
            (F.adaptive_avg_pool2d(middle, 2), F.adaptive_avg_pool2d(final, 2)),
            dim=1,
        )
        shallow = F.adaptive_avg_pool2d(x, 4).flatten(1)
        return 0.5 * (
            self.classifier(final.amax(dim=(2, 3)))
            + self.spatial_classifier(spatial.flatten(1))
            + 0.35 * self.shallow_classifier(shallow)
        )

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, torch.float32)
    labels = torch.tensor(full.targets, device=device)[subset.indices]
    return images.mul_(1 / 255), labels

def augment(images, shifts):
    offsets = torch.randint(5, (2, len(images)), device=images.device)
    rows = offsets[0, :, None] + shifts
    columns = offsets[1, :, None] + shifts
    flip = torch.rand((len(images), 1), device=images.device) < 0.5
    columns = torch.where(flip, columns.flip(1), columns)
    batch = torch.arange(len(images), device=images.device)
    return images[batch[:, None, None], rows[:, :, None], columns[:, None, :]]

@torch.inference_mode()
def accuracy(model, images, labels):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    crop_origins = [(row, col) for row in range(3) for col in range(3)]
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        for x, y in zip(images.split(256), labels.split(256)):
            scores = torch.zeros((len(x), 10), device=x.device)
            for row, col in crop_origins:
                crop = x[:, row : row + 32, col : col + 32]
                inputs = torch.cat((crop, crop.flip(2)), dim=0).permute(0, 3, 1, 2)
                logits, flipped_logits = model(inputs).float().chunk(2)
                weight = (2 - abs(row - 1)) * (2 - abs(col - 1))
                scores.add_(logits + flipped_logits, alpha=weight)
            correct += (scores.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def learning_rate(completed_steps, max_steps):
    warmup = min(1.0, (completed_steps + 3) / 12)
    early_decay = min(1.0, max(0.0, (completed_steps - 40) / 56))
    late_decay = max(0.0, (completed_steps - 96) / (max_steps - 96))
    return warmup * (0.002 - 0.0008 * (early_decay + late_decay))

def main():
    from torchvision.datasets import CIFAR10

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    val_images = F.pad(
        val_images.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="reflect"
    ).permute(0, 2, 3, 1)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images.permute(0, 3, 1, 2))
    averaged_model = deepcopy(model).requires_grad_(False).train(False)
    averaged_parameters = [
        (average, current)
        for average, current in zip(averaged_model.parameters(), model.parameters())
        if current.requires_grad
    ]
    batch_norm_buffers = list(zip(averaged_model.buffers(), model.buffers()))
    padded = F.pad(train_images.permute(0, 3, 1, 2), (2, 2, 2, 2), mode="reflect")
    padded = padded.permute(0, 2, 3, 1)
    if use_amp:
        padded = padded.bfloat16()
        val_images = val_images.bfloat16()
    shifts = torch.arange(32, device=device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=0.002,
        weight_decay=0.01,
    )
    max_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    steps = 0
    next_check = 26
    val_acc = 0.0
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(train), device=device).split(BATCH_SIZE):
            optimizer.param_groups[0]["lr"] = learning_rate(steps, max_steps)
            x = augment(padded[indices], shifts).permute(0, 3, 1, 2)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_labels[indices])
            loss.backward()
            optimizer.step()
            steps += 1
            with torch.no_grad():
                for average, current in averaged_parameters:
                    average.lerp_(current, 0.25)
            if steps == next_check or steps == max_steps:
                for average, current in batch_norm_buffers:
                    average.copy_(current)
                val_acc = accuracy(averaged_model, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    break
                next_check = steps + (1 if steps < 64 else 24)
        if val_acc >= 0.50:
            break

    score = steps if val_acc >= 0.50 else 10**9
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()