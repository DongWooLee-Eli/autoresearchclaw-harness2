"""Train on the fixed CIFAR-10 subset and score the final model."""

from copy import deepcopy
from math import ceil, cos, pi

import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 50
PEAK_LR = 0.0025
PAD = 4

def subset_tensors(dataset, subset):
    images = torch.from_numpy(dataset.data)[subset.indices].float()
    images.mul_(1 / 63.75).sub_(2)
    labels = torch.tensor(dataset.targets)[subset.indices]
    return images, labels

def augment(padded, indices, pixels, cutout):
    device = padded.device
    shape = (len(indices), 1, 1)
    row_offset, col_offset = torch.randint(0, 2 * PAD + 1, (2, *shape), device=device)
    flip = torch.rand(shape, device=device) < 0.5
    rows = pixels[None, :, None]
    cols = pixels[None, None, :]
    source_cols = torch.where(flip, 31 - cols, cols)
    x = padded[indices[:, None, None], rows + row_offset, source_cols + col_offset]

    gain = torch.empty((len(indices), 1, 1, 1), device=device).uniform_(0.85, 1.15)
    bias = torch.empty((len(indices), 1, 1, 3), device=device).uniform_(-0.12, 0.12)
    x = x * gain + bias
    if cutout:
        center_row, center_col = torch.randint(0, 32, (2, *shape), device=device)
        mask = ((rows - center_row).abs() < 5) & ((cols - center_col).abs() < 5)
        x = x.masked_fill(mask[..., None], 0.0)
    return x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

def batch_loss(model, x, y, mixup):
    if mixup:
        weight = torch.empty((), device=x.device).uniform_(0.75, 1.0)
        x = x.lerp(x.flip((0,)), 1 - weight)
        logits = model(x)
        primary = F.cross_entropy(logits, y, label_smoothing=0.06)
        paired = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.06)
        return weight * primary + (1 - weight) * paired
    return F.cross_entropy(model(x), y, label_smoothing=0.06)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    offsets = ((0, 2), (4, 2), (2, 0), (2, 4))
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            logits = 0.25 * (model(x).float() + model(x.flip((3,))).float())
            for top, left in offsets:
                crop = padded[:, :, top:top + 32, left:left + 32]
                logits += 0.0625 * (model(crop).float() + model(crop.flip((3,))).float())
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(full, train)
    val_images, val_labels = subset_tensors(full, val)

    model = CNN()
    model.initialize_whitening(train_images[:1024].permute(0, 3, 1, 2))
    model.to(device=device, memory_format=torch.channels_last)
    averaged = deepcopy(model).requires_grad_(False)
    model.train()

    padded = F.pad(
        train_images.to(device).permute(0, 3, 1, 2),
        (PAD, PAD, PAD, PAD),
        mode="reflect",
    ).permute(0, 2, 3, 1)
    train_labels = train_labels.to(device)
    val_images = val_images.to(device).permute(0, 3, 1, 2)
    val_labels = val_labels.to(device)
    pixels = torch.arange(32, device=device)

    opt = torch.optim.AdamW(
        [
            {
                "params": [*model.features.parameters(), *model.classifier.parameters()],
                "lr_scale": 1.0,
            },
            {
                "params": model.whiten.parameters(),
                "lr_scale": 0.1,
                "weight_decay": 0.0,
            },
        ],
        lr=PEAK_LR,
        weight_decay=0.035,
    )
    live_tensors = [*model.parameters(), *model.buffers()]
    ema_tensors = [*averaged.parameters(), *averaged.buffers()]
    live_float, ema_float = zip(
        *((live, ema) for live, ema in zip(live_tensors, ema_tensors) if live.is_floating_point())
    )

    steps_per_epoch = ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup = steps_per_epoch
    step = 0

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for batch, indices in enumerate(order.split(BATCH_SIZE)):
            step += 1
            if step <= warmup:
                lr_factor = 0.15 + 0.85 * step / warmup
            else:
                progress = (step - warmup) / (total_steps - warmup)
                lr_factor = 0.05 + 0.95 * (1 + cos(pi * progress)) / 2
            for group in opt.param_groups:
                group["lr"] = PEAK_LR * lr_factor * group["lr_scale"]

            mixup = 2 <= epoch < 8 and batch % 4 == epoch % 4
            x = augment(padded, indices, pixels, cutout=1 <= epoch < 8 and not mixup)
            y = train_labels[indices]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = batch_loss(model, x, y, mixup)
            loss.backward()
            opt.step()

            with torch.no_grad():
                torch._foreach_lerp_(ema_float, live_float, max(0.025, 1 / step))

        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()