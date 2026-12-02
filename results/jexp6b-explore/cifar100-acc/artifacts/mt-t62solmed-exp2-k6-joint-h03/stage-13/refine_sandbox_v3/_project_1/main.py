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
BATCH_SIZE = 50
PEAK_LR = 0.0016
FINAL_LR = 0.0001

def load_split(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    labels = torch.tensor(
        [dataset.targets[index] for index in subset.indices],
        device=device,
        dtype=torch.long,
    )
    return images.float().div_(255), labels

@torch.no_grad()
def whitening_filters(images):
    patches = images.reshape(-1, 16, 2, 16, 2, 3)
    patches = patches.permute(0, 1, 3, 5, 2, 4).reshape(-1, 12)
    patches.sub_(patches.mean(dim=0))
    covariance = (patches.T @ patches) / (len(patches) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.04).sqrt()[:, None]
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

def augment(padded, indices, grid, affine, erase):
    device = padded.device
    batch_size = len(indices)
    offsets = torch.randint(0, 9, (2, batch_size, 1, 1), device=device)
    flips = torch.rand(batch_size, 1, 1, device=device) < 0.5
    rows = grid[None, :, None] + offsets[0]
    cols = torch.where(flips, 31 - grid[None, None, :], grid[None, None, :])
    images = padded[indices[:, None, None], rows, cols + offsets[1]]

    gain = torch.rand(batch_size, 1, 1, 1, device=device).mul_(0.3).add_(0.85)
    shift = torch.rand(batch_size, 1, 1, 3, device=device).mul_(0.24).sub_(0.12)
    images.mul_(gain).add_(shift)
    images = images.permute(0, 3, 1, 2)

    if affine:
        angles = torch.rand(batch_size, device=device).mul_(0.36).sub_(0.18)
        scale = torch.rand(batch_size, device=device).mul_(0.18).add_(0.91)
        cosine = angles.cos() * scale
        sine = angles.sin() * scale
        zero = torch.zeros_like(cosine)
        matrices = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
        coords = F.affine_grid(matrices.reshape(-1, 2, 3), images.shape, align_corners=False)
        images = F.grid_sample(
            images, coords, padding_mode="reflection", align_corners=False
        ).contiguous(memory_format=torch.channels_last)

    if erase:
        centers = torch.randint(0, 32, (2, batch_size, 1, 1), device=device)
        erase_rows = (grid[None, :, None] - centers[0]).abs() < 5
        erase_cols = (grid[None, None, :] - centers[1]).abs() < 5
        apply = torch.rand(batch_size, 1, 1, device=device) < 0.4
        images.masked_fill_((erase_rows & erase_cols & apply).unsqueeze(1), 0)

    return images

def cutmix(images, targets, grid):
    batch_size = len(images)
    device = images.device
    partners = torch.randperm(batch_size, device=device)
    sizes = torch.randint(10, 25, (batch_size, 1, 1), device=device)
    centers = torch.randint(0, 32, (2, batch_size, 1, 1), device=device)
    rows = grid[None, :, None] - (centers[0] - sizes // 2)
    cols = grid[None, None, :] - (centers[1] - sizes // 2)
    mask = (rows >= 0) & (rows < sizes) & (cols >= 0) & (cols < sizes)
    fraction = mask.float().mean(dim=(1, 2)).unsqueeze(1)
    mixed = torch.where(mask.unsqueeze(1), images[partners], images)
    return mixed.contiguous(memory_format=torch.channels_last), targets.lerp(
        targets[partners], fraction
    )

def learning_rate(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return PEAK_LR * (0.12 + 0.88 * (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    cosine = (1 + math.cos(math.pi * progress)) / 2
    return FINAL_LR + (PEAK_LR - FINAL_LR) * cosine

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), labels.split(256)):
            x = x.permute(0, 3, 1, 2)
            padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
            logits = model(x).float() + model(x.flip((3,))).float()
            for row, col in ((0, 0), (0, 2), (2, 0), (2, 2)):
                crop = padded[:, :, row:row + 32, col:col + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits.add_(model(crop).float(), alpha=0.2)
                logits.add_(model(crop.flip((3,))).float(), alpha=0.2)
            correct += logits.argmax(dim=1).eq(y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR100(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    std, mean = torch.std_mean(train_images, dim=(0, 1, 2), unbiased=False)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN(whitening_filters(train_images)).to(
        device=device, memory_format=torch.channels_last
    )
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    del train_images
    grid = torch.arange(32, device=device)
    train_targets = F.one_hot(train_labels, num_classes=100).float()

    averaged = copy.deepcopy(model).requires_grad_(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in parameters if p.ndim > 1]},
            {"params": [p for p in parameters if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        weight_decay=0.035,
        fused=device.type == "cuda",
    )
    source = parameters + [
        buffer for buffer in model.buffers() if buffer.is_floating_point()
    ]
    average = [
        target for original, target in zip(model.parameters(), averaged.parameters())
        if original.requires_grad
    ] + [buffer for buffer in averaged.buffers() if buffer.is_floating_point()]

    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            mix = 2 <= epoch < 8 and step % 5 == 2
            x = augment(
                padded, indices, grid,
                affine=epoch < 9 and step % 3 == 1,
                erase=1 <= epoch < 9 and not mix,
            )
            targets = train_targets[indices]
            if mix:
                x, targets = cutmix(x, targets, grid)

            lr = learning_rate(step, steps_per_epoch // 2, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x).float(), targets, label_smoothing=0.04)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weight = max(0.015, 1.0 / (step + 1))
                torch._foreach_lerp_(average, source, weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()