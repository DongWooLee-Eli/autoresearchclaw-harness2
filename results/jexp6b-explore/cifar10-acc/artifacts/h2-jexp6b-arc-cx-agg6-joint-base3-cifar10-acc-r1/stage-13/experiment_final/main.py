"""Train one CIFAR-10 classifier and score the fixed validation split."""

import copy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 48
PEAK_LR = 0.0018
PADDING = 4

def load_data(device):
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    def extract(subset):
        images = torch.from_numpy(full.data[subset.indices]).to(
            device=device, dtype=torch.float32
        )
        images = images.permute(0, 3, 1, 2).div_(255.0)
        labels = torch.tensor(
            [full.targets[i] for i in subset.indices],
            device=device,
            dtype=torch.long,
        )
        return images, labels

    train_images, train_labels = extract(train)
    val_images, val_labels = extract(val)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    return train_images, train_labels, val_images, val_labels

def augment(images, indices, pixels, erase_probability):
    size = indices.numel()
    device = images.device
    y = pixels.view(1, 32, 1)
    x = pixels.view(1, 1, 32)
    shape = (size, 1, 1)

    dy = torch.randint(2 * PADDING + 1, shape, device=device)
    dx = torch.randint(2 * PADDING + 1, shape, device=device)
    flip = torch.rand(shape, device=device) < 0.5
    crops = images[indices.view(shape), y + dy, torch.where(flip, 31 - x, x) + dx]

    contrast = 0.85 + 0.30 * torch.rand((size, 1, 1, 1), device=device)
    brightness = 0.24 * torch.rand((size, 1, 1, 1), device=device) - 0.12
    color = 0.12 * torch.rand((size, 1, 1, 3), device=device) - 0.06
    crops.mul_(contrast).add_(brightness + color)

    center_y = torch.randint(32, shape, device=device)
    center_x = torch.randint(32, shape, device=device)
    radius_y = torch.randint(4, 8, shape, device=device)
    radius_x = torch.randint(4, 8, shape, device=device)
    erase = (
        ((y - center_y).abs() < radius_y)
        & ((x - center_x).abs() < radius_x)
        & (torch.rand(shape, device=device) < erase_probability)
    )
    return crops.masked_fill_(erase.unsqueeze(-1), 0.0).permute(0, 3, 1, 2)

@torch.no_grad()
def update_average(average, model, weight):
    for target, source in zip(average.parameters(), model.parameters()):
        if source.requires_grad:
            target.lerp_(source, weight)
    for target, source in zip(average.buffers(), model.buffers()):
        if source.is_floating_point():
            target.lerp_(source, weight)
        else:
            target.copy_(source)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    offsets = ((2, 2, 4.0), (0, 2, 1.0), (4, 2, 1.0), (2, 0, 1.0), (2, 4, 1.0))

    for x, y in zip(images.split(128), labels.split(128)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        scores = x.new_zeros((x.size(0), 10))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for top, left, weight in offsets:
                crop = padded[:, :, top : top + 32, left : left + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                paired = torch.cat((crop, crop.flip((3,))), dim=0)
                direct, flipped = model(paired).float().chunk(2, dim=0)
                scores.add_(direct + flipped, alpha=weight)
        correct += (scores.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    train_images, train_labels, val_images, val_labels = load_data(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[:512])
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    del train_images

    average = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=PEAK_LR,
        weight_decay=0.025,
        betas=(0.9, 0.99),
    )

    pixels = torch.arange(32, device=device)
    steps_per_epoch = math.ceil(train_labels.numel() / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch
    decay_start = warmup_steps + steps_per_epoch // 2

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        erase_probability = 0.5 if epoch < 8 else 0.25

        for batch, indices in enumerate(order.tensor_split(steps_per_epoch)):
            step = epoch * steps_per_epoch + batch
            if step < warmup_steps:
                multiplier = 0.15 + 0.85 * step / warmup_steps
            else:
                progress = max(0, step - decay_start) / (total_steps - decay_start - 1)
                multiplier = 0.04 + 0.96 * (1.0 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * multiplier

            x = augment(padded, indices, pixels, erase_probability)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float(), train_labels[indices], label_smoothing=0.05
            )
            loss.backward()
            optimizer.step()

            if step >= warmup_steps - 1:
                weight = max(0.02, 1.0 / (step - warmup_steps + 2))
                update_average(average, model, weight)

    val_acc = accuracy(average, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()