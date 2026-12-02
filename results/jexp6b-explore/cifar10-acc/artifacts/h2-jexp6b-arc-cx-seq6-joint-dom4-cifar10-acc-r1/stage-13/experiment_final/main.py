"""Train once on the fixed CIFAR-10 split and report final validation accuracy."""

from copy import deepcopy
from math import cos, pi

import torch
from torch.nn import functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 10
PADDING = 4
PEAK_LR = 0.00072
EMA_UPDATE = 0.0032

def load_split(dataset, subset, device):
    indices = subset.indices
    images = torch.from_numpy(dataset.data[indices]).to(device, dtype=torch.float32)
    labels = torch.tensor([dataset.targets[i] for i in indices], device=device)
    return images.div_(255).permute(0, 3, 1, 2), labels

def augment(images, grid):
    count = images.shape[0]
    device = images.device
    affine = torch.rand(count, device=device) < 0.35
    angle = torch.empty(count, device=device).uniform_(-0.21, 0.21) * affine
    scale = 1 + torch.empty(count, device=device).uniform_(-0.12, 0.12) * affine
    flip = torch.randint(2, (count,), device=device) * 2 - 1
    tx, ty = torch.randint(-PADDING, PADDING + 1, (2, count), device=device) / 16
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    transform = torch.stack((cosine * flip, -sine, tx, sine * flip, cosine, ty), dim=1)
    sampling_grid = F.affine_grid(transform.reshape(count, 2, 3), images.shape, align_corners=False)
    crops = F.grid_sample(images, sampling_grid, padding_mode="reflection", align_corners=False)

    contrast = torch.empty((count, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    color_shift = torch.empty((count, 3, 1, 1), device=device).uniform_(-0.10, 0.10)
    crops = crops * contrast + color_shift

    centers = torch.randint(32, (2, count, 1), device=device)
    rows_cut = (grid - centers[0]).abs() < 4
    columns_cut = (grid - centers[1]).abs() < 4
    mask = rows_cut[:, :, None] & columns_cut[:, None, :]
    return crops.masked_fill(mask[:, None], 0).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
            logits = 4 * (model(x).float() + model(x.flip((3,))).float())
            for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
                crop = padded[:, :, row:row + 32, col:col + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits += model(crop).float() + model(crop.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def learning_rate_multiplier(step, steps_per_epoch):
    epoch = step / steps_per_epoch
    if epoch < 0.75:
        return 0.1 + 0.9 * epoch / 0.75
    if epoch < 3:
        return 1.0
    progress = min(1.0, (epoch - 3) / (EPOCHS - 3))
    return 0.02 + 0.49 * (1 + cos(pi * progress))

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    mixed_precision = use_cuda and torch.cuda.is_bf16_supported()
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    del full, train, val

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images = (train_images - mean) / std
    val_images = ((val_images - mean) / std).contiguous(memory_format=torch.channels_last)

    model = CNN(train_images).to(device=device, memory_format=torch.channels_last)
    grid = torch.arange(32, device=device)

    weights, biases_and_norms = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (weights if parameter.ndim > 1 else biases_and_norms).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": weights, "weight_decay": 0.025},
            {"params": biases_and_norms, "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        fused=use_cuda,
    )
    steps_per_epoch = (train_labels.numel() + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: learning_rate_multiplier(step, steps_per_epoch)
    )

    for epoch in range(EPOCHS):
        if epoch == EPOCHS // 2:
            averaged = deepcopy(model).requires_grad_(False)
            live_state = [t.detach() for t in model.state_dict().values() if t.is_floating_point()]
            averaged_state = [t for t in averaged.state_dict().values() if t.is_floating_point()]
        permutation = torch.randperm(train_labels.numel(), device=device)
        epoch_loss = torch.zeros((), device=device)
        for indices in permutation.split(BATCH_SIZE):
            x = augment(train_images[indices], grid)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
                logits = model(x)
                loss = F.cross_entropy(logits, train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.detach() * indices.numel()
            if epoch >= EPOCHS // 2:
                with torch.no_grad():
                    torch._foreach_lerp_(averaged_state, live_state, EMA_UPDATE)
        mean_loss = epoch_loss.item() / train_labels.numel()
        print(f"epoch {epoch + 1}/{EPOCHS} loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_labels, mixed_precision)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()