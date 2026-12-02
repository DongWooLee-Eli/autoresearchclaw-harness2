"""Train one CIFAR-10 classifier and score its final averaged weights."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
CROP_PADDING = 4
CUTMIX_PROBABILITIES = (0.0, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.12, 0.0, 0.0)

def load_data(device):
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, dtype=torch.long)

    def select(split):
        indices = torch.tensor(split.indices, dtype=torch.long)
        return images[indices].to(device), labels[indices].to(device)

    return select(train), select(val)

def whitening_filters(images):
    images = images.permute(0, 3, 1, 2).contiguous()
    patches = F.unfold(images, kernel_size=2).transpose(1, 2).reshape(-1, 12)
    patches = patches - patches.mean(dim=0)
    covariance = (patches.T @ patches) / (patches.size(0) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    scale = (eigenvalues.clamp_min(0) + 0.035).rsqrt()
    filters = eigenvectors.T * scale[:, None]
    return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

def affine_sample(images, matrix):
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    return F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)

def warp(images):
    count = images.size(0)
    device = images.device
    angle = torch.empty(count, device=device).uniform_(-0.22, 0.22)
    zoom = torch.empty(count, device=device).uniform_(0.86, 1.14)
    shear = torch.empty(count, device=device).uniform_(-0.09, 0.09)
    cosine = angle.cos() * zoom
    sine = angle.sin() * zoom
    zero = torch.zeros_like(cosine)
    matrix = torch.stack((cosine, shear - sine, zero, sine, cosine, zero), dim=1)

    warped = affine_sample(images.permute(0, 3, 1, 2), matrix.reshape(-1, 2, 3))
    apply = torch.rand(count, 1, 1, 1, device=device) < 0.40
    return torch.where(apply, warped.permute(0, 2, 3, 1), images)

def augment(padded, targets, coordinates, epoch):
    count = padded.size(0)
    device = padded.device
    rows = coordinates[None, :, None]
    cols = coordinates[None, None, :]
    late = epoch >= 8
    radius = 3 if epoch == 8 else 2 if epoch == 9 else CROP_PADDING
    offsets = torch.randint(
        CROP_PADDING - radius,
        CROP_PADDING + radius + 1,
        (2, count, 1, 1),
        device=device,
    )
    flip = torch.rand(count, 1, 1, device=device) < 0.5
    source_cols = torch.where(flip, 31 - cols, cols)
    batch = torch.arange(count, device=device)[:, None, None]
    images = padded[batch, rows + offsets[0], source_cols + offsets[1]]

    if not late:
        images = warp(images)
        saturation = torch.empty(count, 1, 1, 1, device=device).uniform_(0.75, 1.25)
        gray = images.mean(dim=-1, keepdim=True)
        images = gray + saturation * (images - gray)

    strength = 0.08 if late else 0.18
    contrast = torch.empty(count, 1, 1, 1, device=device).uniform_(
        1 - strength, 1 + strength
    )
    shift = torch.empty(count, 1, 1, 3, device=device).uniform_(-strength, strength)
    images = images * contrast + shift

    mix_probability = CUTMIX_PROBABILITIES[epoch]
    erase_probability = 0.15 if late else 0.40
    operation = torch.rand(count, 1, 1, device=device)
    centers = torch.randint(32, (2, count, 1, 1), device=device)
    row_distance = (rows - centers[0]).abs()
    col_distance = (cols - centers[1]).abs()
    erase_mask = (
        (operation >= mix_probability)
        & (operation < mix_probability + erase_probability)
        & (row_distance < 4)
        & (col_distance < 4)
    )

    if mix_probability:
        radii = torch.randint(6, 12, (2, count, 1, 1), device=device)
        mix_mask = (
            (operation < mix_probability)
            & (row_distance < radii[0])
            & (col_distance < radii[1])
        )
        partners = torch.randperm(count, device=device)
        images = torch.where(mix_mask[..., None], images[partners], images)
        fraction = mix_mask.float().mean(dim=(1, 2))
        targets = torch.lerp(targets, targets[partners], fraction[:, None])

    images = images.masked_fill(erase_mask[..., None], 0).permute(0, 3, 1, 2)
    return images.contiguous(memory_format=torch.channels_last), targets

@torch.inference_mode()
def accuracy(model, images, labels, mean, std):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    shifts = (
        (0, 0, 4.0),
        (-2, 0, 1.0), (2, 0, 1.0), (0, -2, 1.0), (0, 2, 1.0),
        (-2, -2, 0.5), (-2, 2, 0.5), (2, -2, 0.5), (2, 2, 0.5),
    )
    zoom_matrices = images.new_tensor(
        [[[0.94, 0, 0], [0, 0.94, 0]], [[1.06, 0, 0], [0, 1.06, 0]]],
        dtype=torch.float32,
    )

    for raw, targets in zip(images.split(128), labels.split(128)):
        x = ((raw.float() - mean) / std).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [
            (padded[:, :, 2 + dy:34 + dy, 2 + dx:34 + dx], weight)
            for dy, dx, weight in shifts
        ]
        views.extend(
            (affine_sample(x, matrix.expand(len(x), -1, -1)), 0.5)
            for matrix in zoom_matrices
        )

        # Temperature scaling limits the influence of overconfident individual views.
        scores = torch.zeros((len(targets), 10), device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            for view, weight in views:
                view = view.contiguous(memory_format=torch.channels_last)
                original = (model(view).float() / 2.0).softmax(dim=1)
                mirrored = (model(view.flip(-1)).float() / 2.0).softmax(dim=1)
                scores.add_(original + mirrored, alpha=weight)

        correct += (scores.argmax(dim=1) == targets).sum()

    return correct.item() / labels.numel()

def lr_factor(step, total_steps):
    progress = step / total_steps
    if progress < 0.08:
        return 0.1 + 0.9 * progress / 0.08
    if progress < 0.20:
        return 1.0
    decay_progress = min(1.0, (progress - 0.20) / 0.80)
    return 0.07 + 0.93 * (1 + math.cos(math.pi * decay_progress)) / 2

def whitening_lr_factor(step, total_steps):
    progress = step / total_steps
    ramp = min(1.0, max(0.0, (progress - 0.20) / 0.10))
    return ramp * lr_factor(step, total_steps)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (train_images, train_labels), (val_images, val_labels) = load_data(device)

    train_images = train_images.float()
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images = (train_images - mean) / std
    filters = whitening_filters(train_images[:512])
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (CROP_PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    coordinates = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    with torch.no_grad():
        model.whiten.weight.copy_(filters)
    averaged = deepcopy(model).requires_grad_(False)

    whitening_weight = model.whiten.weight
    backbone_params = [p for p in model.parameters() if p is not whitening_weight]
    ema_pairs = list(zip(averaged.parameters(), model.parameters()))
    ema_pairs.extend(
        (target, source)
        for target, source in zip(averaged.buffers(), model.buffers())
        if source.is_floating_point()
    )
    ema_targets, ema_sources = map(list, zip(*ema_pairs))

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in backbone_params if p.ndim > 1], "weight_decay": 0.045},
            {"params": [p for p in backbone_params if p.ndim <= 1], "weight_decay": 0.0},
            {"params": [whitening_weight], "weight_decay": 0.0, "lr": 0.00015},
        ],
        lr=0.0012,
        betas=(0.9, 0.99),
        fused=device.type == "cuda",
    )
    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)

    def backbone_schedule(step):
        return lr_factor(step, total_steps)

    def whitening_schedule(step):
        return whitening_lr_factor(step, total_steps)

    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [backbone_schedule, backbone_schedule, whitening_schedule]
    )
    train_targets = F.one_hot(train_labels, num_classes=10).float()
    train_targets = train_targets * 0.97 + 0.003

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            images, targets = augment(
                padded[indices], train_targets[indices], coordinates, epoch
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
                loss = F.cross_entropy(model(images), targets)
            loss.backward()
            optimizer.step()
            schedule.step()

            if epoch >= 6:
                with torch.no_grad():
                    torch._foreach_lerp_(ema_targets, ema_sources, 0.01)

        if epoch == 5:
            averaged.load_state_dict(model.state_dict())

    val_acc = accuracy(averaged, val_images, val_labels, mean, std)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()