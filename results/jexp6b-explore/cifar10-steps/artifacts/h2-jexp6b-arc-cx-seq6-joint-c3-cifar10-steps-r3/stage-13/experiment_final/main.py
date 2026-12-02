"""Measure the first optimizer step that reaches 50% CIFAR-10 validation accuracy."""

import json
import math

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_split(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device, dtype=torch.float32)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augmented_batch(padded_images, indices, pixels):
    device = padded_images.device
    count = len(indices)
    offsets = torch.randint(0, 5, (2, count, 1, 1), device=device)
    flip = torch.rand(count, 1, 1, device=device) < 0.5
    rows = pixels.view(1, 32, 1) + offsets[0]
    columns = pixels.view(1, 1, 32)
    columns = torch.where(flip, 31 - columns, columns) + offsets[1]
    return padded_images[indices[:, None, None], rows, columns].permute(0, 3, 1, 2)

def stratified_permutation(class_indices):
    # Interleave classes in proportion to their training-set frequencies.
    # Independent within-class shuffles keep every image once per epoch.
    shuffled = []
    positions = []
    device = class_indices[0].device
    phases = torch.rand(len(class_indices), device=device)
    for indices, phase in zip(class_indices, phases):
        count = len(indices)
        shuffled.append(indices[torch.randperm(count, device=device)])
        positions.append((torch.arange(count, device=device) + phase) / count)
    return torch.cat(shuffled)[torch.cat(positions).argsort()]

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=images.is_cuda):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x) + model(x.flip(-1))
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device, memory_format=torch.channels_last)
    model.init_whitening(train_images)
    padded_images = F.pad(train_images, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)
    fixed_readout = [*model.context_classifier.parameters(), *model.texture_classifier.parameters()]
    fixed_ids = {id(parameter) for parameter in fixed_readout}
    backbone = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in fixed_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "peak_lr": 0.003, "warmup_steps": 6},
            {"params": fixed_readout, "peak_lr": 0.0075, "warmup_steps": 2},
        ],
        lr=0.003,
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=True if device.type == "cuda" else None,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    class_indices = [(train_labels == label).nonzero(as_tuple=True)[0] for label in range(10)]
    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    steps = 0
    batches_seen = 0
    reached = None
    val_acc = 0.0

    for _ in range(EPOCHS):
        permutation = stratified_permutation(class_indices)
        for indices in permutation.split(BATCH_SIZE):
            batches_seen += 1
            decay_progress = min(max((steps - 14) / 52, 0.0), 1.0)
            decay = 0.25 + 0.75 * (1 + math.cos(math.pi * decay_progress)) / 2
            for group in optimizer.param_groups:
                warmup = min((steps + 1) / group["warmup_steps"], 1.0)
                group["lr"] = group["peak_lr"] * warmup * decay

            x = augmented_batch(padded_images, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(x), train_labels[indices])
            previous_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            updated = scaler.get_scale() >= previous_scale
            steps += int(updated)

            validate_now = 5 <= steps <= 70 or steps % 5 == 0
            if (updated and validate_now) or batches_seen == total_steps:
                val_acc = accuracy(model, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
        if reached is not None:
            break

    score = reached if reached is not None else 10**9
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()