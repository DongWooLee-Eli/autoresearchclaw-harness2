"""Train for ten CIFAR-10 epochs and score the final averaged model."""

from copy import deepcopy
from math import cos, pi

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.0011
EMA_UPDATE_WEIGHT = 0.01

def load_subset(dataset, subset, device):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data).index_select(0, indices)
    images = images.to(device=device, dtype=torch.float32).div_(255.0)
    labels = torch.as_tensor(dataset.targets).index_select(0, indices).to(device)
    return images, labels

def resample(images, matrices):
    grid = F.affine_grid(matrices, images.shape, align_corners=False)
    return F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)

def affine_jitter(images):
    batch_size = images.shape[0]
    device = images.device
    angles = torch.empty(batch_size, device=device).uniform_(-0.25, 0.25)
    scales = torch.empty(batch_size, device=device).uniform_(0.82, 1.18)
    cosine = angles.cos() * scales
    sine = angles.sin() * scales
    zero = torch.zeros_like(cosine)
    matrices = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    warped = resample(images.permute(0, 3, 1, 2), matrices.reshape(-1, 2, 3))
    return warped.permute(0, 2, 3, 1).contiguous()

def augment(padded_images, indices, grid, use_affine, light):
    batch_size = indices.numel()
    device = indices.device
    crop_radius = 2 if light else 4
    offsets = torch.randint(-crop_radius, crop_radius + 1, (2, batch_size, 1), device=device)
    flip = torch.rand(batch_size, 1, device=device) < 0.5
    rows = grid + offsets[0] + 4
    cols = torch.where(flip, 31 - grid, grid) + offsets[1] + 4
    images = padded_images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    if use_affine:
        images = affine_jitter(images)

    jitter = 0.05 if light else 0.15
    shape = (batch_size, 1, 1, 1)
    contrast = torch.empty(shape, device=device).uniform_(1.0 - jitter, 1.0 + jitter)
    brightness = torch.empty(shape, device=device).uniform_(-jitter, jitter)
    images.mul_(contrast).add_(brightness)

    if not light:
        channel_shift = torch.empty(batch_size, 1, 1, 3, device=device).uniform_(-0.12, 0.12)
        images.add_(channel_shift - channel_shift.mean(dim=3, keepdim=True))

    cutout_radius = 2 if light else 4
    centers = torch.randint(0, 32, (2, batch_size, 1), device=device)
    row_delta = grid - centers[0]
    col_delta = grid - centers[1]
    row_mask = (row_delta >= -cutout_radius) & (row_delta < cutout_radius)
    col_mask = (col_delta >= -cutout_radius) & (col_delta < cutout_radius)
    mask = row_mask[:, :, None] & col_mask[:, None, :]
    return images.masked_fill_(mask[..., None], 0.0).permute(0, 3, 1, 2)

def learning_rate(step, steps_per_epoch):
    total_steps = EPOCHS * steps_per_epoch
    if step < steps_per_epoch:
        return PEAK_LR * (0.1 + 0.9 * step / steps_per_epoch)

    progress = (step - steps_per_epoch) / (total_steps - steps_per_epoch - 1)
    return PEAK_LR * (0.04 + 0.96 * (1.0 + cos(pi * progress)) / 2.0)

def flip_logits(model, batch):
    return (model(batch).float() + model(batch.flip((3,))).float()) * 0.5

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    scale_matrices = [
        images.new_tensor([[scale, 0.0, 0.0], [0.0, scale, 0.0]])
        for scale in (0.92, 1.08)
    ]
    for start in range(0, len(labels), 256):
        batch = images[start:start + 256].permute(0, 3, 1, 2)
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
        scaled_views = [
            resample(batch, matrix.expand(len(batch), -1, -1)).contiguous(
                memory_format=torch.channels_last
            )
            for matrix in scale_matrices
        ]
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = flip_logits(model, batch).mul_(0.4)
            for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
                view = padded[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits.add_(flip_logits(model, view), alpha=0.1)
            for view in scaled_views:
                logits.add_(flip_logits(model, view), alpha=0.1)
        correct += (logits.argmax(dim=1) == labels[start:start + len(batch)]).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_amp = use_cuda and torch.cuda.is_bf16_supported()
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)

    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_stem(train_images)
    averaged_model = deepcopy(model).requires_grad_(False)
    parameter_pairs = [
        (average, current)
        for average, current in zip(averaged_model.parameters(), model.parameters())
        if current.requires_grad
    ]
    buffer_pairs = list(zip(averaged_model.buffers(), model.buffers()))
    optimizer = torch.optim.AdamW(
        [current for _, current in parameter_pairs], lr=PEAK_LR, weight_decay=0.02
    )

    padded_images = F.pad(
        train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    grid = torch.arange(32, device=device).unsqueeze(0)
    steps_per_epoch = (len(train_labels) + BATCH_SIZE - 1) // BATCH_SIZE

    model.train()
    for epoch in range(EPOCHS):
        loss_sum = torch.zeros((), device=device)
        order = torch.randperm(len(train_labels), device=device)
        light = epoch == EPOCHS - 1
        affine_interval = 2 if epoch < EPOCHS - 2 else 4
        for batch_index, indices in enumerate(order.split(BATCH_SIZE)):
            step = epoch * steps_per_epoch + batch_index
            optimizer.param_groups[0]["lr"] = learning_rate(step, steps_per_epoch)
            use_affine = not light and batch_index % affine_interval == 0
            images = augment(padded_images, indices, grid, use_affine, light)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weight = max(EMA_UPDATE_WEIGHT, 1.0 / (step + 1))
                for average, current in parameter_pairs:
                    average.lerp_(current, weight)
                for average, current in buffer_pairs:
                    if average.is_floating_point():
                        average.lerp_(current, weight)
                    else:
                        average.copy_(current)
                loss_sum.add_(loss.detach())

        mean_loss = loss_sum.item() / steps_per_epoch
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(averaged_model, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()