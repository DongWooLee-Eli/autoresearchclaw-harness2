"""Train and score a classifier on the prescribed CIFAR-10 split."""

import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
PADDING = 4
PEAK_LR = 0.0015

def augment(images, positions, cutout_probability):
    batch_size = len(images)
    device = images.device
    offsets = torch.randint(2 * PADDING + 1, (2, batch_size, 1, 1), device=device)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    row_positions = positions.view(1, 32, 1)
    rows = offsets[0] + row_positions
    cols = offsets[1] + torch.where(flip, 31 - positions, positions)
    batch = torch.arange(batch_size, device=device).view(-1, 1, 1)
    crops = images[batch, rows, cols]

    contrast = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.8, 1.2)
    color_offset = torch.empty(batch_size, 1, 1, 3, device=device).uniform_(-0.2, 0.2)
    crops = crops * contrast + color_offset
    centers = torch.randint(32, (2, batch_size, 1, 1), device=device)
    erase = (row_positions - centers[0]).abs() < 5
    erase = erase & ((positions - centers[1]).abs() < 5)
    erase = erase & (torch.rand(batch_size, 1, 1, device=device) < cutout_probability)
    crops = crops.masked_fill(erase.unsqueeze(-1), 0.0)
    return crops.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(128), labels.split(128)):
        pad = F.pad(x, (2,) * 4, mode="reflect")
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            logits = 2 * (model(x).float() + model(x.flip(-1)).float())
            for top, left in ((0, 0), (0, 4), (4, 0), (4, 4)):
                crop = pad[:, :, top:top + 32, left:left + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits += model(crop).float() + model(crop.flip(-1)).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    targets = torch.as_tensor(full.targets)
    train_labels = targets[train.indices].to(device)
    val_labels = targets[val.indices].to(device)
    train_images = torch.from_numpy(full.data[train.indices]).to(device, dtype=torch.float32)
    val_images = torch.from_numpy(full.data[val.indices]).to(device, dtype=torch.float32)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    train_images = train_images.permute(0, 3, 1, 2)
    val_images = val_images.permute(0, 3, 1, 2)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    positions = torch.arange(32, device=device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=PEAK_LR,
        weight_decay=0.01,
    )
    average = AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(0.985), use_buffers=True
    )
    # Balanced batches keep the last batch large enough for batch normalization.
    steps_per_epoch = len(train_labels) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    decay_start = 2 * steps_per_epoch
    step = 0

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        cutout_probability = 0.5 * min(epoch / 3, 1.0)
        for indices in order.tensor_split(steps_per_epoch):
            if step < warmup_steps:
                lr_factor = (step + 1) / warmup_steps
            elif step < decay_start:
                lr_factor = 1.0
            else:
                progress = (step - decay_start) / (total_steps - decay_start - 1)
                lr_factor = 0.06 + 0.94 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * lr_factor
            x = augment(padded[indices], positions, cutout_probability)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            if epoch >= 1:
                average.update_parameters(model)
            step += 1

    val_acc = accuracy(average, val_images, val_labels, mixed_precision)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()