"""Train once on the fixed CIFAR-10 subset and report validation accuracy."""

from copy import deepcopy
from math import cos, pi

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
PEAK_LR = 0.0015
EMA_UPDATE = 0.013
PAD = 4


def load_subset(dataset, indices, device, mean, std):
    indices = torch.tensor(indices)
    images = torch.from_numpy(dataset.data)[indices].to(device, dtype=torch.float32)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images.div_(255).sub_(mean).div_(std), labels


def augment(padded_images, indices, pixels):
    device = indices.device
    count = indices.numel()
    offsets = torch.randint(2 * PAD + 1, (2, count, 1), device=device)
    flip = torch.rand(count, 1, device=device) < 0.5
    rows = pixels + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    images = padded_images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

    # Apply a small rotation and zoom to half the crops.
    angle, zoom, contrast, brightness, warp = torch.rand(5, count, device=device)
    warp = warp < 0.5
    angle = (angle - 0.5) * 0.5 * warp
    zoom = 1 + (zoom - 0.5) * 0.24 * warp
    cosine = angle.cos() * zoom
    sine = angle.sin() * zoom
    zero = torch.zeros_like(sine)
    theta = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    images = images.permute(0, 3, 1, 2)
    grid = F.affine_grid(theta.reshape(count, 2, 3), images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
    images = images.permute(0, 2, 3, 1).contiguous()
    images.mul_((0.8 + 0.4 * contrast)[:, None, None, None])
    images.add_((0.4 * (brightness - 0.5))[:, None, None, None])

    centers = torch.randint(32, (2, count, 1), device=device)
    erase_rows = ((pixels - centers[0] + 4) >= 0) & ((pixels - centers[0] + 4) < 8)
    erase_cols = ((pixels - centers[1] + 4) >= 0) & ((pixels - centers[1] + 4) < 8)
    erase = erase_rows[:, :, None] & erase_cols[:, None, :]
    return images.masked_fill_(erase[..., None], 0).permute(0, 3, 1, 2)


def lr_multiplier(progress):
    if progress < 0.15:
        return 0.04 + 0.96 * progress / 0.15
    if progress < 0.45:
        return 1.0
    decay = min(1.0, (progress - 0.45) / 0.55)
    return 0.015 + 0.985 * (1 + cos(pi * decay)) / 2


@torch.inference_mode()
def accuracy(model, images, labels, use_bf16):
    model.eval()
    correct = labels.new_zeros(())
    shifts = ((0, 2), (4, 2), (2, 0), (2, 4))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        for x, y in zip(images.split(256), labels.split(256)):
            # Half the total weight goes to the two centered views.
            scores = 4 * (model(x).float() + model(x.flip((3,))).float())
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in shifts:
                view = padded[:, :, row:row + 32, col:col + 32]
                scores += model(view).float() + model(view.flip((3,))).float()
            correct += (scores.argmax(1) == y).sum()
    return correct.item() / labels.numel()


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_pixels = torch.from_numpy(full.data[train.indices]).float().div_(255)
    mean = train_pixels.mean(dim=(0, 1, 2)).to(device)
    std = train_pixels.std(dim=(0, 1, 2), unbiased=False).to(device)
    del train_pixels

    train_images, train_labels = load_subset(full, train.indices, device, mean, std)
    val_images, val_labels = load_subset(full, val.indices, device, mean, std)
    del train, val, full
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    padded = F.pad(train_images.permute(0, 3, 1, 2), (PAD,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1)
    del train_images
    val_images = val_images.permute(0, 3, 1, 2)
    pixels = torch.arange(32, device=device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=PEAK_LR, weight_decay=0.03)
    steps_per_epoch = (train_labels.numel() + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step / (total_steps - 1))
    )

    averaged = None
    for epoch in range(EPOCHS):
        if epoch == EPOCHS // 2:
            averaged = deepcopy(model).requires_grad_(False)
            average_params = list(averaged.parameters())
            live_params = [p.detach() for p in model.parameters()]
            live_buffers = dict(model.named_buffers())
            average_buffers = [
                (buffer, live_buffers[name])
                for name, buffer in averaged.named_buffers()
                if buffer.is_floating_point()
            ]

        order = torch.randperm(train_labels.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.float(), train_labels[indices], label_smoothing=0.05
                )
            loss.backward()
            optimizer.step()
            schedule.step()
            if averaged is not None:
                torch._foreach_lerp_(average_params, live_params, EMA_UPDATE)
                for average_buffer, live_buffer in average_buffers:
                    average_buffer.lerp_(live_buffer, EMA_UPDATE)

    val_acc = accuracy(averaged, val_images, val_labels, use_bf16)
    print(f"val_acc: {val_acc:.4f}")


if __name__ == "__main__":
    main()