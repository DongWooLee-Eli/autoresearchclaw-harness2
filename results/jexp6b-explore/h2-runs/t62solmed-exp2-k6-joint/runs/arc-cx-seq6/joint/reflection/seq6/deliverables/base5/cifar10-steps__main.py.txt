"""Train once on the fixed CIFAR-10 split and stop at the first 50% crossing."""

import json
import math
from contextlib import nullcontext
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
VAL_BATCH_SIZE = 512
EPOCHS = 10
FAILURE_SCORE = 10**9

def load_subset(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[indices].to(device)
    return images.permute(0, 3, 1, 2), labels

def normalize(images):
    return images.to(torch.float32).mul_(1.0 / 64.0).sub_(2.0)

def stratified_order(class_indices):
    """Shuffle each class and distribute its examples across the epoch."""
    shuffled_classes = []
    positions = []
    for indices in class_indices:
        count = indices.numel()
        device = indices.device
        shuffled_classes.append(indices[torch.randperm(count, device=device)])
        slots = torch.arange(count, device=device, dtype=torch.float32)
        positions.append((slots + torch.rand(count, device=device)) / max(count, 1))

    return torch.cat(shuffled_classes)[torch.cat(positions).argsort()]

def augment(padded, indices, coordinates):
    device = padded.device
    count = indices.numel()
    offsets = torch.randint(3, (2, count, 1, 1), device=device)
    flip = torch.rand(count, 1, 1, device=device) < 0.5

    rows = coordinates.view(1, 32, 1) + offsets[0]
    columns = coordinates.view(1, 1, 32)
    columns = torch.where(flip, 31 - columns, columns) + offsets[1]
    crops = padded[indices[:, None, None], rows, columns]
    return normalize(crops).permute(0, 3, 1, 2)

def precision_context(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()

@torch.no_grad()
def update_average(parameter_pairs, buffer_pairs, step):
    weight = max(0.25, 2.0 / (step + 1))
    for target, source in parameter_pairs:
        target.lerp_(source, weight)
    for target, source in buffer_pairs:
        target.lerp_(source, weight)

@torch.inference_mode()
def accuracy(model, images, flipped, targets):
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    batches = zip(
        images.split(VAL_BATCH_SIZE),
        flipped.split(VAL_BATCH_SIZE),
        targets.split(VAL_BATCH_SIZE),
    )
    with precision_context(images.device):
        for batch, flipped_batch, labels in batches:
            original_probs = model(batch).float().softmax(dim=1)
            flipped_probs = model(flipped_batch).float().softmax(dim=1)
            predictions = (original_probs + flipped_probs).argmax(dim=1)
            correct += (predictions == labels).sum()
    return correct.item() / targets.numel()

def learning_rate(step):
    peak = 0.0024
    floor = 0.0005
    if step <= 6:
        return peak * (0.25 + 0.75 * step / 6)
    progress = min((step - 6) / 155, 1.0)
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))

def should_validate(step, total_steps):
    if step == total_steps:
        return True
    if step < 24:
        return step in (16, 20)
    if step <= 100:
        return True
    return step % 8 == 0

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_targets = load_subset(full, train.indices, device)
    val_images, val_targets = load_subset(full, val.indices, device)
    val_images = normalize(val_images).contiguous(memory_format=torch.channels_last)
    val_flipped = val_images.flip(-1)

    class_indices = [
        (train_targets == label).nonzero(as_tuple=True)[0]
        for label in range(10)
    ]

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(normalize(train_images))
    averaged = deepcopy(model).requires_grad_(False).train(False)
    parameter_pairs = [
        (target, source)
        for target, source in zip(averaged.parameters(), model.parameters())
        if source.requires_grad
    ]
    buffer_pairs = [
        (target, source)
        for target, source in zip(averaged.buffers(), model.buffers())
        if source.is_floating_point()
    ]

    padded_train = F.pad(train_images, (1, 1, 1, 1), mode="reflect").permute(0, 2, 3, 1)
    coordinates = torch.arange(32, device=device)
    optimizer = torch.optim.AdamW(
        [source for _, source in parameter_pairs],
        lr=learning_rate(1),
        betas=(0.9, 0.99),
        weight_decay=0.01,
    )

    steps = 0
    score = FAILURE_SCORE
    val_acc = 0.0
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)

    for _ in range(EPOCHS):
        for indices in stratified_order(class_indices).split(BATCH_SIZE):
            images = augment(padded_train, indices, coordinates)
            optimizer.zero_grad(set_to_none=True)
            with precision_context(device):
                logits = model(images).float()
                loss = F.cross_entropy(logits, train_targets[indices], label_smoothing=0.05)
            loss.backward()

            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.step()
            steps += 1
            update_average(parameter_pairs, buffer_pairs, steps)

            if should_validate(steps, total_steps):
                val_acc = accuracy(averaged, val_images, val_flipped, val_targets)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
        if score != FAILURE_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()