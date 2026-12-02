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
PEAK_LR = 0.0018
FINAL_LR = 0.00012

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
    # Estimate a 2x2 RGB patch covariance using only training images.
    patches = F.unfold(images.permute(0, 3, 1, 2), kernel_size=2, stride=2)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    patches.sub_(patches.mean(dim=0))
    covariance = (patches.T @ patches) / (len(patches) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.04).sqrt()[:, None]
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

def augment(padded, indices, grid, erase):
    device = padded.device
    batch_size = len(indices)
    offsets = torch.randint(0, 9, (2, batch_size, 1, 1), device=device)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    rows = grid[None, :, None] + offsets[0]
    cols = torch.where(flip, 31 - grid[None, None, :], grid[None, None, :])
    images = padded[indices[:, None, None], rows, cols + offsets[1]]

    gain = torch.rand(batch_size, 1, 1, 1, device=device).mul_(0.3).add_(0.85)
    shift = torch.rand(batch_size, 1, 1, 3, device=device).mul_(0.24).sub_(0.12)
    images.mul_(gain).add_(shift)

    if erase:
        centers = torch.randint(0, 32, (2, batch_size, 1, 1), device=device)
        erase_rows = (grid[None, :, None] - centers[0]).abs() < 5
        erase_cols = (grid[None, None, :] - centers[1]).abs() < 5
        apply = torch.rand(batch_size, 1, 1, device=device) < 0.45
        images.masked_fill_((erase_rows & erase_cols & apply).unsqueeze(-1), 0)

    return images.permute(0, 3, 1, 2)

def learning_rate(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return PEAK_LR * (0.1 + 0.9 * (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return FINAL_LR + (PEAK_LR - FINAL_LR) * (1 + math.cos(math.pi * progress)) / 2

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float() + model(x.flip((3,))).float()
            for row, col in ((0, 0), (0, 2), (2, 0), (2, 2)):
                view = padded[:, :, row:row + 32, col:col + 32]
                if row == 0:
                    view = view.flip((3,))
                logits.add_(model(view.contiguous(memory_format=torch.channels_last)).float(), alpha=0.35)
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

    averaged = copy.deepcopy(model).requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in parameters if p.ndim > 1]},
            {"params": [p for p in parameters if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        weight_decay=0.025,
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
            x = augment(padded, indices, grid, erase=2 <= epoch < 9)
            y = train_labels[indices]
            lr = learning_rate(step, steps_per_epoch // 2, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x).float(), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                current_weight = max(0.015, 1.0 / (step + 1))
                torch._foreach_lerp_(average, source, current_weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()