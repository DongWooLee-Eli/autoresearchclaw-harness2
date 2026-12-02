"""Train a CIFAR-10 classifier and report its final validation accuracy."""
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
PEAK_LR = 0.0018

def load_split(full, split, mean, std, device, dtype):
    indices = split.indices
    images = torch.from_numpy(full.data[indices]).to(device, dtype=torch.float32)
    images = ((images / 255.0 - mean) / std).to(dtype)
    labels = torch.as_tensor(full.targets, dtype=torch.long)[indices].to(device)
    return images, labels

def augment(padded, indices, pixels):
    device = padded.device
    count = indices.numel()
    top = torch.randint(9, (count, 1), device=device)
    left = torch.randint(9, (count, 1), device=device)
    flip = torch.rand((count, 1), device=device) < 0.5
    rows = pixels + top
    cols = torch.where(flip, 31 - pixels, pixels) + left
    images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

    gain = torch.empty((count, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    brightness = torch.empty_like(gain).uniform_(-0.2, 0.2)
    color = torch.empty((count, 1, 1, 3), device=device).uniform_(-0.1, 0.1)
    images.mul_(gain.to(images.dtype)).add_((brightness + color).to(images.dtype))

    center = torch.randint(32, (2, count, 1), device=device)
    mask_rows = (pixels - center[0]).abs() < 4
    mask_cols = (pixels - center[1]).abs() < 4
    erase = torch.rand((count, 1, 1), device=device) < 0.5
    mask = erase & mask_rows[:, :, None] & mask_cols[:, None, :]
    return images.masked_fill_(mask[..., None], 0).permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = 2.0 * (model(x).float() + model(x.flip(-1)).float())
            for offset in (0, 4):
                crop = padded[:, :, offset:offset + 32, offset:offset + 32]
                logits += model(crop).float() + model(crop.flip(-1)).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    storage_dtype = torch.bfloat16 if use_amp else torch.float32
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    stats = torch.from_numpy(full.data[train.indices]).to(device, dtype=torch.float32)
    std, mean = torch.std_mean(stats / 255.0, dim=(0, 1, 2), correction=0)
    del stats
    train_x, train_y = load_split(full, train, mean, std, device, storage_dtype)
    val_x, val_y = load_split(full, val, mean, std, device, storage_dtype)
    del full, train, val

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x[:1024].permute(0, 3, 1, 2))
    padded = F.pad(train_x.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    del train_x
    pixels = torch.arange(32, device=device)

    decay, no_decay = [], []
    for param in model.parameters():
        if param.requires_grad:
            (decay if param.ndim > 1 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=PEAK_LR,
        weight_decay=0.0175,
        fused=device.type == "cuda",
    )
    averaged = AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(0.9), use_buffers=True
    )

    steps = EPOCHS * math.ceil(train_y.numel() / BATCH_SIZE)
    warmup = steps // 10
    step = 0
    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(train_y.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup:
                scale = 0.1 + 0.9 * step / warmup
            else:
                progress = (step - warmup) / (steps - warmup - 1)
                scale = 0.04 + 0.96 * (1.0 + math.cos(math.pi * progress)) / 2.0
            for group in optimizer.param_groups:
                group["lr"] = PEAK_LR * scale
            step += 1

            optimizer.zero_grad(set_to_none=True)
            x = augment(padded, indices, pixels)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            if step >= steps // 2 and (step % 8 == 0 or step == steps):
                averaged.update_parameters(model)

    print(f"val_acc: {accuracy(averaged, val_x, val_y, use_amp):.4f}")

if __name__ == "__main__":
    main()