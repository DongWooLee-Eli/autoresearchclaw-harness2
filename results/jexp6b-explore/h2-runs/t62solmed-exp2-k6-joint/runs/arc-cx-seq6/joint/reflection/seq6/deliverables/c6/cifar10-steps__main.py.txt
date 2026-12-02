"""Train once on the fixed CIFAR-10 subset and report steps to 50%."""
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
TARGET = 0.50
MISS_SCORE = 10**9

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(
            in_channels, out_channels, 3, padding=1, bias=False
        )
        self.pool = nn.MaxPool2d(2)
        self.norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )

    def forward(self, x):
        x = F.gelu(self.norm(self.pool(self.project(x))))
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 54, 3, padding=1, padding_mode="replicate")
        self.whiten.requires_grad_(False)
        self.low = Block(54, 64)
        self.mid = Block(64, 128)
        self.high = Block(128, 192)
        feature_dim = 4 * (64 + 128 + 192)
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.classifier = nn.Linear(feature_dim, 10)
        self.interactions = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.GELU(),
            nn.Linear(256, 10),
        )

    @torch.no_grad()
    def fit_whitening(self, images):
        # Estimate the local color and edge covariance on training patches.
        kernel_size = self.whiten.kernel_size
        patches = F.unfold(images.cpu(), kernel_size=kernel_size)
        patches = patches.transpose(1, 2).flatten(0, 1)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / len(centered)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        low = self.low(F.relu(self.whiten(x)))
        mid = self.mid(low)
        high = self.high(mid)
        features = torch.cat(
            (
                F.avg_pool2d(low, 8).flatten(1),
                F.avg_pool2d(mid, 4).flatten(1),
                F.avg_pool2d(high, 2).flatten(1),
            ),
            dim=1,
        )
        features = self.feature_norm(features)
        return self.classifier(features) + 0.5 * self.interactions(features)

def learning_rate(step, total_steps):
    peak = 0.0025
    if step <= 8:
        return peak * (0.25 + 0.75 * step / 8)
    if step <= 40:
        return peak
    if step <= 140:
        progress = (step - 40) / 100
        return peak * (0.3 + 0.35 * (1 + math.cos(math.pi * progress)))
    progress = (step - 140) / (total_steps - 140)
    return peak * (0.08 + 0.11 * (1 + math.cos(math.pi * progress)))

def load_data(device):
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Training requires torchvision.datasets.CIFAR10.") from error

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    labels = torch.as_tensor(full.targets)

    def pack(subset):
        images = torch.from_numpy(full.data[subset.indices]).to(
            device=device, dtype=torch.float32
        )
        images = images.permute(0, 3, 1, 2).sub_(127.5).div_(64.0)
        return images, labels[subset.indices].to(device)

    return pack(train), pack(val)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    (train_x, train_y), (val_x, val_y) = load_data(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x[:BATCH_SIZE])
    averaged = deepcopy(model).requires_grad_(False).train(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    average_tensors = [
        q for p, q in zip(model.parameters(), averaged.parameters()) if p.requires_grad
    ]
    source_tensors = parameters + [b for b in model.buffers() if b.is_floating_point()]
    average_tensors += [b for b in averaged.buffers() if b.is_floating_point()]
    total_steps = EPOCHS * math.ceil(len(train_y) / BATCH_SIZE)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate(1, total_steps),
        weight_decay=0.01,
        fused=(device.type == "cuda"),
    )
    steps = 0
    score = MISS_SCORE
    val_acc = 0.0
    for _ in range(EPOCHS):
        order = torch.randperm(len(train_y), device=device)
        for indices in order.split(BATCH_SIZE):
            x = train_x[indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip((3,)), x).contiguous(
                memory_format=torch.channels_last
            )
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[indices])
            loss.backward()
            optimizer.step()
            steps += 1
            with torch.no_grad():
                torch._foreach_lerp_(average_tensors, source_tensors, max(0.2, 1 / steps))

            interval = 5 if steps < 25 else 1 if steps <= 100 else 10
            if steps % interval == 0 or steps == total_steps:
                val_acc = accuracy(averaged, val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    score = steps
                    break
        if score != MISS_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()