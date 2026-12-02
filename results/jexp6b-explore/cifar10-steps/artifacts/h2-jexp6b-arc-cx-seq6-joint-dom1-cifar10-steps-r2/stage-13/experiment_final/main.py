import json
import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
EMA_WEIGHT = 0.35
PEAK_LR = 0.003

def learning_rate(step, max_steps):
    if step <= 8:
        return PEAK_LR * step / 8
    if step <= 52:
        progress = max(0, step - 24) / 28
        return PEAK_LR * (0.75 + 0.25 * math.cos(math.pi * progress))
    progress = max(0, step - 100) / (max_steps - 100)
    return PEAK_LR * (0.30 + 0.20 * math.cos(math.pi * progress))

def images_for(full, subset, device):
    return (
        torch.from_numpy(full.data[subset.indices])
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        .div_(255.0)
    )

def whitening_filters(images):
    # Sample nonoverlapping 2x2 patches from every training image.
    patches = F.unfold(images, kernel_size=2, stride=2)
    patches = patches.transpose(0, 1).reshape(12, -1)
    cov = (patches @ patches.T) / patches.size(1)
    values, vectors = torch.linalg.eigh(cov.cpu())
    filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
    return filters.reshape(12, 3, 2, 2)

@torch.no_grad()
def update_average(average, model):
    for averaged, current in zip(average.parameters(), model.parameters()):
        averaged.lerp_(current, EMA_WEIGHT)
    for averaged, current in zip(average.features.buffers(), model.features.buffers()):
        if averaged.is_floating_point():
            averaged.lerp_(current, EMA_WEIGHT)

@torch.inference_mode()
def accuracy(model, images, targets, mixed_precision):
    correct = torch.zeros((), dtype=torch.int64, device=images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
        for x, y in zip(images.split(512), targets.split(512)):
            logits = model(x).float() + model(x.flip((-1,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(targets)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x = images_for(full, train, device)
    val_x = images_for(full, val, device)
    targets = torch.tensor(full.targets, device=device)
    train_y = targets[train.indices]
    val_y = targets[val.indices]

    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean)
    val_x.sub_(mean)

    model = CNN(whitening_filters(train_x)).to(
        device=device, memory_format=torch.channels_last
    )
    average = deepcopy(model).requires_grad_(False).train(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    max_steps = EPOCHS * steps_per_epoch
    steps, score = 0, 10**9

    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for batch in order.split(BATCH_SIZE):
            x = train_x[batch]
            flip = torch.rand((len(batch), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip((-1,)), x).contiguous(
                memory_format=torch.channels_last
            )

            step = steps + 1
            optimizer.param_groups[0]["lr"] = learning_rate(step, max_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(x), train_y[batch])
            loss.backward()
            optimizer.step()
            update_average(average, model)
            steps = step

            if (
                steps <= steps_per_epoch
                or (steps - steps_per_epoch) % 8 == 0
                or steps == max_steps
            ):
                val_acc = accuracy(average, val_x, val_y, mixed_precision)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
        if score == steps:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()