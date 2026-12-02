"""Train on the fixed CIFAR-10 subset and score the fixed validation split."""

import math

import torch
import torchvision
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 8
EMA_INTERVAL = 4
PADDING = 4

def split_tensors(subset, device):
    dataset = subset.dataset
    images = torch.from_numpy(dataset.data[subset.indices]).to(device=device, dtype=torch.float32)
    targets = torch.as_tensor(dataset.targets, device=device)[subset.indices]
    return images.permute(0, 3, 1, 2).div_(255.0), targets

def augment(padded, indices, pixels):
    n = indices.numel()
    device = indices.device
    row = pixels[None, :] + torch.randint(2 * PADDING + 1, (n, 1), device=device)
    flip = torch.rand(n, 1, device=device) < 0.5
    col = torch.where(flip, 31 - pixels, pixels)
    col = col + torch.randint(2 * PADDING + 1, (n, 1), device=device)
    images = padded[indices[:, None, None], row[:, :, None], col[:, None, :]]

    contrast = torch.empty(n, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    color_shift = torch.empty(n, 1, 1, 3, device=device).uniform_(-0.15, 0.15)
    images.mul_(contrast).add_(color_shift)

    centers = torch.randint(32, (n, 2), device=device)
    masked_rows = (pixels - centers[:, :1]).abs() < 5
    masked_cols = (pixels - centers[:, 1:]).abs() < 5
    mask = masked_rows[:, :, None] & masked_cols[:, None, :]
    return images.masked_fill_(mask[..., None], 0.0).permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, targets, use_bf16):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for x, y in zip(images.split(256), targets.split(256)):
            logits = model(x).float() + model(x.flip((3,))).float()
            padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
            # Give the unshifted views two thirds of the total weight.
            for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
                view = padded[:, :, row:row + 32, col:col + 32]
                view = view.contiguous(memory_format=torch.channels_last)
                logits.add_(model(view).float(), alpha=0.125)
                logits.add_(model(view.flip((3,))).float(), alpha=0.125)
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / targets.numel()

def lr_multiplier(progress):
    if progress < 0.08:
        return 0.1 + 0.9 * progress / 0.08
    if progress < 0.35:
        return 1.0
    decay_progress = (progress - 0.35) / 0.65
    return 0.02 + 0.49 * (1.0 + math.cos(math.pi * decay_progress))

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = split_tensors(train, device)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x, val_y = split_tensors(val, device)
    val_x.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x)
    ema_decay = 0.998125 ** EMA_INTERVAL
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)
    padded = F.pad(train_x, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=0.00060, weight_decay=0.02, fused=device.type == "cuda"
    )

    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_multiplier(step / total_steps)
    )

    model.train()
    for epoch in range(EPOCHS):
        batches = torch.randperm(len(train), device=device).split(BATCH_SIZE)
        for batch, indices in enumerate(batches, start=1):
            x = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            schedule.step()
            step = epoch * steps_per_epoch + batch
            if epoch >= 1 and (step % EMA_INTERVAL == 0 or step == total_steps):
                averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_x, val_y, use_bf16)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()