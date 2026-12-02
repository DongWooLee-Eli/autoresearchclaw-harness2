"""Train once on the fixed CIFAR-10 split and score the first 50% crossing."""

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

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels, momentum=0.2),
        nn.GELU(),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        patch_size = 4
        whitening_channels = 2 * 3 * patch_size**2
        self.whiten = nn.Conv2d(3, whitening_channels, patch_size, padding=1)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            conv_block(whitening_channels, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
            conv_block(128, 192),
            conv_block(192, 192),
            nn.MaxPool2d(2),
            nn.AvgPool2d(2),
        )
        self.classifier = nn.Linear(192 * 2 * 2, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=self.whiten.kernel_size, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, patches.size(1))
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        # An extra right and bottom pixel preserves the 32 x 32 stem output.
        x = F.pad(x, (0, 1, 0, 1))
        x = self.features(self.whiten(x))
        return self.classifier(x.flatten(1))

def load_split(device):
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:
        raise RuntimeError("This experiment requires torchvision with CIFAR10 support.") from exc

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.as_tensor(full.targets, dtype=torch.long)

    def subset_data(subset):
        indices = torch.as_tensor(subset.indices)
        x = images[indices].permute(0, 3, 1, 2).to(device)
        x = x.float().mul_(1 / 255).sub_(0.5).mul_(4)
        return x.contiguous(memory_format=torch.channels_last), labels[indices].to(device)

    return subset_data(train), subset_data(val)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float()
            flipped_logits = model(x.flip(-1)).float()
            correct += ((logits + flipped_logits).argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    (train_x, train_y), (val_x, val_y) = load_split(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = deepcopy(model).requires_grad_(False).train(False)
    training_state = model.state_dict()
    average_pairs = [
        (average, training_state[name])
        for name, average in averaged.state_dict().items()
        if average.is_floating_point()
    ]
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=0.003,
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    total_steps = EPOCHS * math.ceil(len(train_y) / BATCH_SIZE)
    steps = 0
    val_acc = 0.0

    for _ in range(EPOCHS):
        order = torch.randperm(len(train_y), device=device)
        for indices in order.split(BATCH_SIZE):
            x, y = train_x[indices], train_y[indices]
            if steps == 0:
                model.fit_whitening(x)
            flip = torch.rand((len(x), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x).contiguous(memory_format=torch.channels_last)

            step = steps + 1
            progress = max(0, step - 120) / (total_steps - 120)
            decay = 0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2
            opt.param_groups[0]["lr"] = 0.003 * min(1, step / 8) * decay
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            steps = step
            if steps == 1:
                averaged.load_state_dict(model.state_dict())
            else:
                # Smooth the trainable weights and BN running statistics together.
                with torch.no_grad():
                    for average, current in average_pairs:
                        average.lerp_(current, 0.25)

            dense_validation = 35 <= steps <= 80
            periodic_validation = steps >= 20 and steps % 5 == 0
            if dense_validation or periodic_validation or steps == total_steps:
                val_acc = accuracy(averaged, val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    return val_acc, steps

    return val_acc, 10**9

if __name__ == "__main__":
    val_acc, score = main()
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")