import json
import math
import time

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
VALIDATION_BATCH_SIZE = 256
TARGET_ACCURACY = 0.50
FAILURE_SCORE = 1_000_000_000
FINAL_CHECK_AFTER_SECONDS = 265
VALIDATION_OFFSETS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))

def load_subset(dataset, subset, device):
    indices = torch.as_tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data).index_select(0, indices)
    images = images.permute(0, 3, 1, 2).to(
        device=device, dtype=torch.float32, memory_format=torch.channels_last
    )
    images.mul_(1.0 / 255.0)
    labels = torch.as_tensor(dataset.targets).index_select(0, indices).to(device)
    return images, labels

def interleave_classes(labels, class_sizes, class_starts):
    shuffled = torch.randperm(len(labels), device=labels.device)
    shuffled_labels = labels[shuffled]
    grouped = shuffled[shuffled_labels.argsort(stable=True)]
    classes = labels[grouped]
    ranks = torch.arange(len(labels), device=labels.device) - class_starts[classes]
    positions = (ranks + 0.5) / class_sizes[classes]
    return grouped[positions.argsort(stable=True)]

def learning_rate(step, max_steps):
    peak = 0.003
    settled = 0.001
    floor = 0.0003
    warmup = 8
    decay_start = 32
    decay_end = 88
    if step <= warmup:
        return peak * (0.25 + 0.75 * step / warmup)
    if step <= decay_start:
        return peak
    if step <= decay_end:
        progress = (step - decay_start) / (decay_end - decay_start)
        return settled + (peak - settled) * 0.5 * (1.0 + math.cos(math.pi * progress))
    progress = (step - decay_end) / (max_steps - decay_end)
    return floor + (settled - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

def validation_batches(images, labels):
    batches = []
    for x, y in zip(
        images.split(VALIDATION_BATCH_SIZE),
        labels.split(VALIDATION_BATCH_SIZE),
    ):
        height, width = x.shape[-2:]
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = []
        for dy, dx in VALIDATION_OFFSETS:
            top, left = 1 + dy, 1 + dx
            crop = padded[:, :, top : top + height, left : left + width]
            pair = torch.cat((crop, crop.flip(-1)), dim=0)
            views.append(pair.contiguous(memory_format=torch.channels_last))
        batches.append((views, y))
    return batches

@torch.inference_mode()
def accuracy(model, batches, labels, mixed_precision):
    model.train(False)
    correct = torch.zeros((), device=labels.device, dtype=torch.int64)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
        for views, targets in batches:
            logits = torch.zeros(
                (len(targets), 10), device=labels.device, dtype=torch.float32
            )
            for pair in views:
                original, flipped = model(pair).float().chunk(2, dim=0)
                logits.add_(original).add_(flipped)
            correct += (logits.argmax(dim=1) == targets).sum()
    model.train()
    return correct.item() / len(labels)

def main():
    started = time.monotonic()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    channel_mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(channel_mean)
    val_images.sub_(channel_mean)
    val_batches = validation_batches(val_images, val_labels)
    del val_images

    model = CNN(train_images[:512]).to(
        device=device, memory_format=torch.channels_last
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    class_sizes = torch.bincount(train_labels, minlength=10)
    class_starts = class_sizes.cumsum(dim=0) - class_sizes

    max_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    steps = 0
    score = FAILURE_SCORE
    val_acc = 0.0
    next_check = 20
    check_interval = 4
    finished = False

    for _ in range(EPOCHS):
        order = interleave_classes(train_labels, class_sizes, class_starts)
        for indices in order.split(BATCH_SIZE):
            x = train_images[indices]
            y = train_labels[indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x)
            x = x.contiguous(memory_format=torch.channels_last)

            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1, max_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1

            final_check = (
                steps == max_steps
                or time.monotonic() - started >= FINAL_CHECK_AFTER_SECONDS
            )
            if steps < next_check and not final_check:
                continue

            val_acc = accuracy(model, val_batches, val_labels, mixed_precision)
            print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
            if val_acc >= TARGET_ACCURACY:
                score = steps
                finished = True
                break
            if final_check or time.monotonic() - started >= FINAL_CHECK_AFTER_SECONDS:
                finished = True
                break
            if val_acc >= 0.44:
                check_interval = 1
            next_check = steps + check_interval
        if finished:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()