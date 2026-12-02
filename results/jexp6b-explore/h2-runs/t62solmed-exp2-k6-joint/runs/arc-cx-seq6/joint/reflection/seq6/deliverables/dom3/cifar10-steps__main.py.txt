"""Train on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""
import json
import math

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_subset(full, subset):
    images = torch.from_numpy(full.data[subset.indices]).permute(0, 3, 1, 2)
    labels = torch.tensor(full.targets, dtype=torch.long)[subset.indices]
    return images, labels

def normalize(images, device):
    return images.to(device, dtype=torch.float32).div_(255).sub_(0.5)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train)
    val_images, val_labels = load_subset(full, val)
    del train, val, full

    train_images = normalize(train_images, device)
    val_images = normalize(val_images, device)
    train_labels = train_labels.to(device)
    val_labels = val_labels.to(device)

    model = CNN(train_images).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features[0].parameters(), "lr": 0.0025},
            {
                "params": model.features[1:].parameters(),
                "lr": 0.0040,
                "betas": (0.8, 0.97),
            },
            {"params": model.head.parameters(), "lr": 0.0035, "betas": (0.75, 0.95)},
            {"params": [model.patch_bias], "lr": 0.012, "weight_decay": 0.0},
        ],
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    peak_rates = tuple(group["lr"] for group in optimizer.param_groups)
    warmup_steps = (8, 4, 8, 4)

    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    steps = 0
    reached = None
    val_acc = 0.0
    for _ in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            x = train_images[indices]
            y = train_labels[indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x).contiguous(memory_format=torch.channels_last)

            update = steps + 1
            progress = max(0, update - 8) / (total_steps - 8)
            decay = 0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2
            for group, peak, warmup in zip(optimizer.param_groups, peak_rates, warmup_steps):
                group["lr"] = peak * min(1.0, update / warmup) * decay

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps = update

            if 32 <= steps <= 96:
                interval = 1 if val_acc >= 0.46 else 2
            else:
                interval = 8
            if (steps >= 32 and steps % interval == 0) or steps == total_steps:
                val_acc = accuracy(model, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()