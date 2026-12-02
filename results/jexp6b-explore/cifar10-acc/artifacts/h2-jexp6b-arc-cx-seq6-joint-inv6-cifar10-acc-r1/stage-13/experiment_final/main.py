"""Train on the fixed CIFAR-10 subset and score the fixed validation split."""

from copy import deepcopy
from math import cos, pi
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = Path(
    "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/"
    "agi-harness2/cifar10/data"
)
EPOCHS = 10
BATCH_SIZE = 20
CROP_PADDING = 4

def load_subset(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device, dtype=torch.float32)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images.mul_(1 / 255).permute(0, 3, 1, 2), labels

def augment(padded, indices, pixels, color_generator):
    device = padded.device
    batch_size = len(indices)
    offsets = torch.randint(2 * CROP_PADDING + 1, (2, batch_size, 1, 1), device=device)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    rows = offsets[0] + pixels[:, None]
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    crops = padded[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

    # Shared contrast and brightness jitter plus smaller per-channel shifts.
    color = torch.rand((batch_size, 5, 1, 1), device=device, generator=color_generator)
    color = 2 * color - 1
    crops = crops * (1 + 0.18 * color[:, :1]) + 0.16 * color[:, 1:2] + 0.08 * color[:, 2:]

    # Zero in normalized coordinates corresponds to the training-set mean.
    corners = torch.randint(25, (2, batch_size, 1, 1), device=device)
    active = torch.rand(batch_size, 1, 1, device=device) < 0.5
    row_delta = pixels[:, None] - corners[0]
    col_delta = pixels - corners[1]
    erase = active & (row_delta >= 0) & (row_delta < 8) & (col_delta >= 0) & (col_delta < 8)
    return crops.masked_fill(erase[:, None], 0).contiguous(memory_format=torch.channels_last)

def lr_multiplier(step, total_steps):
    progress = step / (total_steps - 1)
    if progress < 0.04:
        return 0.125 + 0.875 * progress / 0.04
    if progress < 0.20:
        return 1.0
    decay_progress = min(1.0, (progress - 0.20) / 0.80)
    return 0.05 + 0.475 * (1 + cos(pi * decay_progress))

@torch.no_grad()
def validation_accuracy(model, images, labels, amp):
    model.eval()
    correct = torch.zeros(3, dtype=torch.long, device=images.device)
    for x, y in zip(images.split(128), labels.split(128)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x).float()
            center_sum = logits + model(x.flip((3,))).float()
            shifted_sum = torch.zeros_like(logits)
            for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
                view = padded[:, :, row:row + 32, col:col + 32]
                shifted_sum += model(view).float() + model(view.flip((3,))).float()
        combined = center_sum / 4 + shifted_sum / 16
        correct[0] += (logits.argmax(dim=1) == y).sum()
        correct[1] += (center_sum.argmax(dim=1) == y).sum()
        correct[2] += (combined.argmax(dim=1) == y).sum()
    return (correct.double() / len(labels)).tolist()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"

    full = CIFAR10(root=str(DATA_ROOT), train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.init_whitening(train_images[:256])
    average = deepcopy(model).requires_grad_(False)
    parameter_pairs = [
        (target, source)
        for target, source in zip(average.parameters(), model.parameters())
        if source.requires_grad
    ]
    buffer_pairs = list(zip(average.buffers(), model.buffers()))

    padded = F.pad(train_images, (CROP_PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)
    peak_lr = 0.00105
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=peak_lr,
        weight_decay=0.015,
        fused=amp,
    )
    batches = (len(train_labels) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_multiplier(step, EPOCHS * batches)
    )

    model.train()
    color_generator = torch.Generator(device=device).manual_seed(1)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        train_correct = torch.zeros((), dtype=torch.long, device=device)
        weight = 1.0 if epoch < 2 else 0.008
        for indices in order.tensor_split(batches):
            x = augment(padded, indices, pixels, color_generator)
            targets = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
                loss = F.cross_entropy(logits, targets, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                train_correct += (logits.argmax(dim=1) == targets).sum()
                for target, source in parameter_pairs:
                    target.lerp_(source, weight)
                for target, source in buffer_pairs:
                    if target.is_floating_point():
                        target.lerp_(source, weight)
                    else:
                        target.copy_(source)

        train_acc = train_correct.item() / len(train_labels)
        print(f"Epoch {epoch + 1} augmented training accuracy = {train_acc:.4f}")

    single_acc, flip_acc, val_acc = validation_accuracy(average, val_images, val_labels, amp)
    print(f"Single-view validation accuracy = {single_acc:.4f}")
    print(f"Flip-only validation accuracy = {flip_acc:.4f}")
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()