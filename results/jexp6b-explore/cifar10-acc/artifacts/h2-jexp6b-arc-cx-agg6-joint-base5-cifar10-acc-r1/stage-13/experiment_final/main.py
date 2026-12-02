"""Train once on the fixed CIFAR-10 split and score the final EMA model."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 40
PEAK_LR = 0.0015

def subset_tensors(dataset, subset, device):
    indices = torch.as_tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data).index_select(0, indices)
    labels = torch.as_tensor(dataset.targets, dtype=torch.long).index_select(0, indices)
    images = images.to(device, dtype=torch.float32).permute(0, 3, 1, 2)
    return images.mul_(1.0 / 255.0), labels.to(device)

def reflect(coordinates):
    return torch.minimum(coordinates.abs(), 62 - coordinates)

def sample_grid(images, x, y):
    grid = torch.stack((reflect(x), reflect(y)), dim=-1)
    return F.grid_sample(images, (grid - 15.5) / 16.0, align_corners=False)

@torch.no_grad()
def augment(images, rows, cols, flip, epoch):
    batch = images.size(0)
    device = images.device
    shape = (batch, 1, 1)
    strength = 1.0 if epoch < 8 else 0.7
    # Retain flipped or unflipped native views throughout training.
    perturb = torch.rand(shape, device=device) >= (0.10 if epoch < 8 else 0.25)
    shift_y, shift_x = torch.randint(-4, 5, (2, *shape), device=device)
    affine = (torch.rand(shape, device=device) < 0.45) * perturb * strength
    angle = (torch.rand(shape, device=device) - 0.5) * 0.42 * affine
    scale = 1.0 + (torch.rand(shape, device=device) - 0.5) * 0.32 * affine
    shear = (torch.rand(shape, device=device) - 0.5) * 0.16 * affine
    cosine = scale * angle.cos()
    sine = scale * angle.sin()
    dx, dy = cols - 15.5, rows - 15.5
    x = cosine * dx + (shear - sine) * dy + shift_x * perturb + 15.5
    y = sine * dx + cosine * dy + shift_y * perturb + 15.5
    x = torch.where(flip[:, None, None], 31 - x, x)
    images = sample_grid(images, x, y)

    color_shape = (batch, 1, 1, 1)
    color_strength = perturb[:, None] * strength
    contrast = 1.0 + (torch.rand(color_shape, device=device) - 0.5) * 0.24 * color_strength
    brightness = (torch.rand(color_shape, device=device) - 0.5) * 0.22 * color_strength
    channel_shift = (
        (torch.rand((batch, 3, 1, 1), device=device) - 0.5) * 0.18 * color_strength
    )
    images.mul_(contrast).add_(brightness).add_(channel_shift)

    center_y, center_x = torch.randint(0, 32, (2, *shape), device=device)
    erase = (torch.rand(shape, device=device) < 0.26 * strength) & perturb
    mask = erase & ((rows - center_y).abs() < 5) & ((cols - center_x).abs() < 5)
    return images.masked_fill_(mask[:, None], 0.0)

@torch.no_grad()
def cutmix(images, targets, rows, cols):
    shape = (images.size(0), 1, 1)
    device = images.device
    center_y, center_x = torch.randint(0, 32, (2, *shape), device=device)
    radius_y, radius_x = torch.randint(7, 13, (2, *shape), device=device)
    mask = ((rows - center_y).abs() < radius_y) & ((cols - center_x).abs() < radius_x)
    fraction = mask.float().mean(dim=(1, 2))[:, None]
    images = torch.where(mask[:, None], images.roll(1, dims=0), images)
    targets = targets.lerp(targets.roll(1, dims=0), fraction)
    return images, targets

def learning_rate(step, steps_per_epoch):
    warmup = round(0.8 * steps_per_epoch)
    decay_start = round(1.35 * steps_per_epoch)
    final_step = EPOCHS * steps_per_epoch - 1
    if step < warmup:
        return PEAK_LR * (0.15 + 0.85 * step / warmup)
    progress = max(0, step - decay_start) / (final_step - decay_start)
    return PEAK_LR * (0.08 + 0.46 * (1 + math.cos(math.pi * progress)))

@torch.inference_mode()
def accuracy(model, images, labels, amp_enabled):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    coordinates = torch.arange(32, device=images.device)
    shifts = [reflect(coordinates + offset) for offset in (-2, 2)]
    scale_grids = []
    for scale in (0.94, 1.06):
        axis = (coordinates.float() - 15.5) * scale + 15.5
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        scale_grids.append((x[None], y[None]))

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        for x, y in zip(images.split(128), labels.split(128)):
            count = x.size(0)
            views = [(x, 4.0)]
            views.extend((x.index_select(2, index), 1.0) for index in shifts)
            views.extend((x.index_select(3, index), 1.0) for index in shifts)
            for gx, gy in scale_grids:
                views.append(
                    (sample_grid(x, gx.expand(count, -1, -1), gy.expand(count, -1, -1)), 0.75)
                )

            logits = torch.zeros((count, 10), device=images.device)
            for view, weight in views:
                view = view.contiguous(memory_format=torch.channels_last)
                logits.add_(model(view).float(), alpha=weight)
                logits.add_(model(view.flip(-1)).float(), alpha=weight)
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    mix_generator = torch.Generator().manual_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    on_cuda = device.type == "cuda"
    amp_enabled = on_cuda and torch.cuda.is_bf16_supported()
    if on_cuda:
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, unused = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)
    del full, train, val, unused

    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    one_hot = F.one_hot(train_y, num_classes=10).float()

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x[:512])
    averaged = deepcopy(model).requires_grad_(False)
    parameters = list(model.parameters())
    stem_weight = model.whiten.weight
    regular_parameters = [p for p in parameters if p is not stem_weight]
    averaged_parameters = list(averaged.parameters())
    averaged_stats = [buf for buf in averaged.buffers() if buf.is_floating_point()]
    model_stats = [buf for buf in model.buffers() if buf.is_floating_point()]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in regular_parameters if p.ndim > 1],
                "weight_decay": 0.05,
            },
            {
                "params": [p for p in regular_parameters if p.ndim == 1],
                "weight_decay": 0.0,
            },
            {"params": [stem_weight], "lr": 0.1 * PEAK_LR, "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        betas=(0.9, 0.99),
        foreach=on_cuda,
    )

    coordinates = torch.arange(32, device=device)
    rows, cols = coordinates.view(1, 32, 1), coordinates.view(1, 1, 32)
    train_size = train_y.numel()
    steps_per_epoch = math.ceil(train_size / BATCH_SIZE)
    flip_flags = torch.rand(train_size, device=device) < 0.5
    step = 0
    model.train()

    for epoch in range(EPOCHS):
        permutation = torch.randperm(train_size, device=device)
        smoothing = 0.04 if epoch < 8 else 0.02
        targets = one_hot * (1.0 - smoothing) + smoothing / 10
        mix_probability = 0.22 if 1 <= epoch < 8 else 0.0
        mix_batches = (
            torch.rand(steps_per_epoch, generator=mix_generator) < mix_probability
        ).tolist()
        loss_sum = torch.zeros((), device=device)

        for indices, mix_batch in zip(permutation.split(BATCH_SIZE), mix_batches):
            x = augment(train_x[indices], rows, cols, flip_flags[indices], epoch)
            y = targets[indices]
            if mix_batch:
                x, y = cutmix(x, y, rows, cols)
            x = x.contiguous(memory_format=torch.channels_last)

            lr = learning_rate(step, steps_per_epoch)
            for group, multiplier in zip(optimizer.param_groups, (1.0, 1.0, 0.1)):
                group["lr"] = lr * multiplier
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                loss_sum.add_(loss.detach(), alpha=indices.numel())
                update = max(0.0125, 1.0 / (step + 1))
                torch._foreach_lerp_(averaged_parameters, parameters, update)
                torch._foreach_lerp_(averaged_stats, model_stats, update)
            step += 1

        flip_flags.logical_not_()
        print(
            f"epoch {epoch + 1}/{EPOCHS} train_loss {loss_sum.item() / train_size:.4f}",
            flush=True,
        )

    val_acc = accuracy(averaged, val_x, val_y, amp_enabled)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()