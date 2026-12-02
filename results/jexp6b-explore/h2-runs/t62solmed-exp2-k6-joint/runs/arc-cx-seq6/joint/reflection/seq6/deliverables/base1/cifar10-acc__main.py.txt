"""Train on the fixed CIFAR-10 subset and score its validation split."""

from copy import deepcopy
from math import cos, pi

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 40
PEAK_LR = 0.0025
PADDING = 4

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(full.data)[indices].to(device, dtype=torch.float32)
    labels = torch.tensor(full.targets, dtype=torch.long)[indices].to(device)
    return images.div_(255), labels

def augment(padded, indices, coordinates, cutout):
    count = indices.numel()
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1), device=padded.device)
    flip = torch.rand((count, 1), device=padded.device) < 0.5
    rows = offsets[0] + coordinates
    cols = offsets[1] + torch.where(flip, 31 - coordinates, coordinates)
    images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

    contrast = torch.empty((count, 1, 1, 1), device=padded.device).uniform_(0.8, 1.2)
    color_shift = torch.empty((count, 1, 1, 3), device=padded.device).uniform_(-0.2, 0.2)
    images = images * contrast + color_shift
    if cutout:
        starts = torch.randint(25, (2, count, 1), device=padded.device)
        row_distance = coordinates - starts[0]
        col_distance = coordinates - starts[1]
        mask_rows = (row_distance >= 0) & (row_distance < 8)
        mask_cols = (col_distance >= 0) & (col_distance < 8)
        apply_cutout = torch.rand(count, device=padded.device) < 0.5
        mask = mask_rows[:, :, None] & mask_cols[:, None, :] & apply_cutout[:, None, None]
        images = images.masked_fill(mask[..., None], 0)
    return images

@torch.no_grad()
def update_average(average, model):
    for averaged, current in zip(average.parameters(), model.parameters()):
        if current.requires_grad:
            averaged.lerp_(current, 0.016)
    for averaged, current in zip(average.buffers(), model.buffers()):
        if averaged.is_floating_point():
            averaged.lerp_(current, 0.064)
        else:
            averaged.copy_(current)

def lr_multiplier(step, total_steps):
    warmup = total_steps // 10
    decay_start = 3 * total_steps // 10
    if step < warmup:
        return 0.1 + 0.9 * step / warmup
    if step < decay_start:
        return 1.0
    progress = min(1.0, (step - decay_start) / (total_steps - 1 - decay_start))
    return 0.06 + 0.94 * (1 + cos(pi * progress)) / 2

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    views = (
        (2, 2, 0.5),
        (0, 2, 0.125),
        (4, 2, 0.125),
        (2, 0, 0.125),
        (2, 4, 0.125),
    )
    for x, y in zip(images.split(128), labels.split(128)):
        padded = F.pad(x.permute(0, 3, 1, 2), (2,) * 4, mode="reflect")
        logits = torch.zeros((x.shape[0], 10), device=x.device)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            for row, col, weight in views:
                crop = padded[:, :, row:row + 32, col:col + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits.add_(model(crop).float(), alpha=weight)
                logits.add_(model(crop.flip(-1)).float(), alpha=weight)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)

    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2))
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.init_whitening(train_images[:1024].permute(0, 3, 1, 2))
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1)
    coordinates = torch.arange(32, device=device)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=0.02, fused=use_cuda)
    steps = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_multiplier(step, EPOCHS * steps)
    )

    average = None
    for epoch in range(EPOCHS):
        if epoch == 5:
            average = deepcopy(model).requires_grad_(False)
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, coordinates, cutout=epoch >= 2)
            x = x.permute(0, 3, 1, 2)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.08)
            loss.backward()
            optimizer.step()
            schedule.step()
            if average is not None:
                update_average(average, model)
        print(f"epoch {epoch + 1}/{EPOCHS} train_loss {loss.item():.4f}", flush=True)

    val_acc = accuracy(average, val_images, val_labels)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()