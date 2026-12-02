"""Train once on the fixed CIFAR-10 subset and score the validation split."""

import copy
import math

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 10
PEAK_LR = 0.0008
EMA_UPDATE = 0.0025
PAD = 4

def load_subset(dataset, subset, device):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data)[indices].to(device=device, dtype=torch.float32)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images.div_(255.0), labels

def random_views(padded, indices, pixels):
    device = padded.device
    count = indices.numel()
    offsets = torch.randint(2 * PAD + 1, (2, count, 1), device=device)
    flipped = torch.rand((count, 1), device=device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flipped, pixels.flip(0), pixels)
    return padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)

@torch.no_grad()
def score(model, images, labels, device, amp):
    correct = torch.zeros((), device=device, dtype=torch.long)
    model.eval()
    for x, y in zip(images.split(250), labels.split(250)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        height, width = x.shape[-2:]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x).float() + model(x.flip(-1)).float()
            crops = (
                (0, 2, 2), (4, 2, 2), (2, 0, 2), (2, 4, 2),
                (0, 0, 1), (0, 4, 1), (4, 0, 1), (4, 4, 1),
                (1, 2, 1.5), (3, 2, 1.5), (2, 1, 1.5), (2, 3, 1.5),
                (1, 1, 0.75), (1, 3, 0.75), (3, 1, 0.75), (3, 3, 0.75),
            )
            for top, left, weight in crops:
                view = padded[:, :, top:top + height, left:left + width]
                shifted = model(view).float() + model(view.flip(-1)).float()
                logits.add_(shifted, alpha=weight / 12)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2), unbiased=False)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    train_images = train_images.permute(0, 3, 1, 2)
    val_images = val_images.permute(0, 3, 1, 2)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images[:512])
    averaged = copy.deepcopy(model).requires_grad_(False)
    padded = F.pad(train_images, (PAD, PAD, PAD, PAD), mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    parameters = [p for p in model.parameters() if p.requires_grad]
    average_parameters = [
        target for target, source in zip(averaged.parameters(), model.parameters())
        if source.requires_grad
    ]
    float_buffers = [buffer for buffer in model.buffers() if buffer.is_floating_point()]
    average_buffers = [buffer for buffer in averaged.buffers() if buffer.is_floating_point()]
    optimizer = torch.optim.AdamW(parameters, lr=PEAK_LR, weight_decay=0.02)
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup = steps_per_epoch
    step = 0

    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup:
                scale = 0.15 + 0.85 * step / warmup
            else:
                progress = (step - warmup) / (total_steps - warmup - 1)
                scale = 0.05 + 0.95 * (1.0 + math.cos(math.pi * progress)) / 2.0
            optimizer.param_groups[0]["lr"] = PEAK_LR * scale
            x = random_views(padded, indices, pixels)
            y = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                weight = max(EMA_UPDATE, 1.0 / (step + 1))
                torch._foreach_lerp_(average_parameters, parameters, weight)
                torch._foreach_lerp_(average_buffers, float_buffers, weight)
            step += 1

    val_acc = score(averaged, val_images, val_labels, device, amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()