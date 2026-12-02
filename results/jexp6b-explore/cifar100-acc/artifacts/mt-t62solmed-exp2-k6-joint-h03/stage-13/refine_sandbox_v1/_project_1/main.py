import copy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR100

from model import CNN

DATA_ROOT = (
    "/data/mingyu/research/codebase/ppanjju/harness2/"
    "dongwoo-arc/agi-harness2/cifar100/data"
)
EPOCHS = 10
BATCH_SIZE = 64
PEAK_LR = 0.002
FINAL_LR = 0.00015

def load_split(dataset, subset, device, mean, std):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    images = images.to(torch.float32).div_(255)
    images.sub_(mean).div_(std)
    labels = torch.as_tensor(dataset.targets, device=device)[subset.indices]
    return images, labels

def augment(images, grid, erase=False):
    batch_size = images.shape[0]
    device = images.device
    offsets = torch.randint(0, 9, (2, batch_size, 1, 1), device=device)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5

    rows = grid[None, :, None] + offsets[0]
    cols = torch.where(flip, 31 - grid[None, None, :], grid[None, None, :])
    cols = cols + offsets[1]
    batch = torch.arange(batch_size, device=device)[:, None, None]
    images = images[batch, rows, cols]

    if erase:
        centers = torch.randint(0, 32, (2, batch_size, 1, 1), device=device)
        mask_rows = (grid[None, :, None] - centers[0] + 4).remainder(64) < 8
        mask_cols = (grid[None, None, :] - centers[1] + 4).remainder(64) < 8
        apply = torch.rand(batch_size, 1, 1, device=device) < 0.5
        images.masked_fill_((mask_rows & mask_cols & apply).unsqueeze(-1), 0)

    return images.permute(0, 3, 1, 2)

def learning_rate(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return PEAK_LR * (0.1 + 0.9 * (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return FINAL_LR + (PEAK_LR - FINAL_LR) * (1 + math.cos(math.pi * progress)) / 2

@torch.no_grad()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for start in range(0, len(labels), 256):
        x = images[start:start + 256].permute(0, 3, 1, 2)
        y = labels[start:start + 256]
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float() + model(x.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR100(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    mean = torch.tensor((0.5071, 0.4867, 0.4408), device=device)
    std = torch.tensor((0.2675, 0.2565, 0.2761), device=device)
    train_images, train_labels = load_split(full, train, device, mean, std)
    val_images, val_labels = load_split(full, val, device, mean, std)
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    del train_images
    grid = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PEAK_LR, weight_decay=0.02,
        fused=device.type == "cuda",
    )
    source = list(model.parameters()) + [
        buffer for buffer in model.buffers() if buffer.is_floating_point()
    ]
    average = list(averaged.parameters()) + [
        buffer for buffer in averaged.buffers() if buffer.is_floating_point()
    ]

    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded[indices], grid, erase=epoch >= 2)
            y = train_labels[indices]
            optimizer.param_groups[0]["lr"] = learning_rate(
                step, steps_per_epoch, total_steps
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x).float(), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                current_weight = max(0.02, 1.0 / (step + 1))
                torch._foreach_lerp_(average, source, current_weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()