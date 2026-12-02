"""Train once on the fixed CIFAR-10 subset and report steps to 50%."""

import json
import math
from time import monotonic

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
TARGET = 0.50

def load_subset(full, subset, device):
    indices = torch.as_tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device=device, dtype=torch.float32)
    images = images.permute(0, 3, 1, 2).mul_(2 / 255).sub_(1)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images, labels

def augment(images, positions):
    batch_size = len(images)
    offsets = torch.randint(-2, 3, (2, batch_size, 1, 1), device=images.device)
    flip = torch.rand(batch_size, 1, 1, device=images.device) < 0.5
    rows = (positions[None, :, None] + offsets[0]).clamp(0, 31)
    columns = torch.where(flip, 31 - positions, positions) + offsets[1]
    columns = columns.clamp(0, 31)
    batch = torch.arange(batch_size, device=images.device)[:, None, None]
    images = images.permute(0, 2, 3, 1)[batch, rows, columns]
    return images.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def main():
    start = monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(0)

    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    classifier_params = list(model.classifier.parameters())
    classifier_ids = {id(p) for p in classifier_params}
    feature_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in classifier_ids
    ]
    optimizer = torch.optim.AdamW(
        [{"params": feature_params}, {"params": classifier_params}],
        lr=0.003,
        betas=(0.9, 0.99),
        weight_decay=0.02,
    )
    positions = torch.arange(32, device=device)
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    steps = 0
    val_acc = 0.0
    score = 10**9

    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            steps += 1
            warmup = min(1.0, steps / 8)
            decay = 0.5 * (1 + math.cos(math.pi * steps / total_steps))
            lr = warmup * (0.0003 + 0.0027 * decay)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = 0.5 * lr
            optimizer.zero_grad(set_to_none=True)
            images = augment(train_images[indices], positions)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(images).float(), train_labels[indices])
            loss.backward()
            optimizer.step()

            if steps >= 16:
                val_acc = accuracy(model, val_images, val_labels, mixed_precision)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    score = steps
                    break
                if monotonic() - start >= 270:
                    break
        if score < 10**9 or monotonic() - start >= 270:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()