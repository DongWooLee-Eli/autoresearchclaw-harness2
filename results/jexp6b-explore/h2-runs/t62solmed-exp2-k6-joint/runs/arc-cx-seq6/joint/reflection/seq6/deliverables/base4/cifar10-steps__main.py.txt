"""Train once on the fixed CIFAR-10 split and score the first 50% validation result."""

import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
TARGET_CORRECT = 5000
FAILURE_SCORE = 10**9
HEAD_LR_MULTIPLIER = 1.35

def load_split(device):
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    def materialize(subset):
        images = torch.from_numpy(full.data[subset.indices]).to(
            device=device, dtype=torch.float32
        )
        images = images.permute(0, 3, 1, 2).mul_(1.0 / 255.0)
        labels = torch.tensor(
            [full.targets[index] for index in subset.indices], device=device
        )
        return images, labels

    train_images, train_labels = materialize(train)
    val_images, val_labels = materialize(val)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    return train_images, train_labels, val_images, val_labels

def augment(images, grid, radius):
    batch_size = images.size(0)
    device = images.device
    offsets = torch.randint(-radius, radius + 1, (2, batch_size, 1, 1), device=device)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    rows = grid[None, :, None] + offsets[0]
    columns = torch.where(flip, 31 - grid, grid) + offsets[1]
    rows = torch.minimum(rows.abs(), 62 - rows)
    columns = torch.minimum(columns.abs(), 62 - columns)
    batch = torch.arange(batch_size, device=device)[:, None, None]
    return images.permute(0, 2, 3, 1)[batch, rows, columns].permute(0, 3, 1, 2)

def learning_rate(step):
    peak, early_floor, final_floor = 0.0025, 0.00085, 0.0002
    if step <= 5:
        return peak * (0.2 + 0.8 * step / 5)
    if step <= 18:
        return peak
    if step <= 92:
        progress = (step - 18) / 74
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return early_floor + (peak - early_floor) * cosine
    return final_floor + (early_floor - final_floor) * math.exp(-(step - 92) / 240)

def validation_interval(step):
    if step < 28:
        return 4
    if step < 70:
        return 1
    if step < 160:
        return 3
    return 10

@torch.inference_mode()
def validation_correct(model, batches, device, mixed_precision):
    model.train(False)
    correct = torch.zeros((), dtype=torch.int32, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
        for images, flipped, labels in batches:
            logits = model(images).float() + model(flipped).float()
            correct += (logits.argmax(dim=1) == labels).sum(dtype=torch.int32)
    model.train()
    return correct.item()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    train_images, train_labels, val_images, val_labels = load_split(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[:1024])

    if mixed_precision:
        val_images = val_images.to(torch.bfloat16)
    val_flipped = val_images.flip((-1,))
    validation_batches = tuple(
        zip(val_images.split(512), val_flipped.split(512), val_labels.split(512))
    )

    feature_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and not name.startswith("classifier.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": feature_parameters},
            {"params": model.classifier.parameters()},
        ],
        lr=learning_rate(1),
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    last_step = EPOCHS * math.ceil(len(train_images) / BATCH_SIZE)
    grid = torch.arange(32, device=device)
    steps = 0
    next_validation = 20
    val_acc = 0.0
    score = FAILURE_SCORE

    for epoch in range(EPOCHS):
        radius = 1 if epoch == 0 else 2
        order = torch.randperm(len(train_images), device=device)
        for indices in order.split(BATCH_SIZE):
            images = augment(train_images[indices], grid, radius)
            lr = learning_rate(steps + 1)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = HEAD_LR_MULTIPLIER * lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(images), train_labels[indices])
            loss.backward()
            optimizer.step()
            steps += 1

            if steps == next_validation or steps == last_step:
                correct = validation_correct(model, validation_batches, device, mixed_precision)
                val_acc = correct / len(val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if correct >= TARGET_CORRECT:
                    score = steps
                    break
                next_validation = steps + validation_interval(steps)
        if score != FAILURE_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()