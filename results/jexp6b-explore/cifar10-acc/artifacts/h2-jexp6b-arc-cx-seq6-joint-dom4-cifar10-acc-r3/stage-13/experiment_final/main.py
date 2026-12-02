"""Train on the fixed CIFAR-10 subset and evaluate on the full validation split."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZES = (20,) * 4 + (10,) * 4 + (5,) * 2
PEAK_LR = 0.00075

def load_subset(subset, device):
    images = torch.as_tensor(subset.dataset.data[subset.indices], device=device)
    images = (images.float().div_(255).sub_(0.5).mul_(4)).permute(0, 3, 1, 2)
    labels = torch.tensor([subset.dataset.targets[i] for i in subset.indices], device=device)
    return images.contiguous(memory_format=torch.channels_last), labels

def augment(images, pixels, shift=4, cutout_radius=4):
    device = images.device
    count = images.size(0)
    row_offset, col_offset = torch.randint(4 - shift, 5 + shift, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    rows = row_offset + pixels.view(1, 32, 1)
    cols = col_offset + torch.where(flip, 31 - pixels, pixels)
    batch = torch.arange(count, device=device).view(-1, 1, 1)
    cropped = images[batch, rows, cols]

    center_row, center_col = torch.randint(32, (2, count, 1, 1), device=device)
    cutout = ((pixels.view(1, 32, 1) - center_row).abs() < cutout_radius) & (
        (pixels - center_col).abs() < cutout_radius
    )
    return cropped.masked_fill_(cutout.unsqueeze(-1), 0).permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, amp):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x).float() + model(x.flip((3,))).float()
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in ((0, 2), (2, 0), (2, 4), (4, 2)):
                view = padded[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits += 0.25 * (model(view).float() + model(view.flip((3,))).float())
        correct += logits.argmax(dim=1).eq(y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(train, device)
    padded = F.pad(train_images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = deepcopy(model).requires_grad_(False)
    live_state = [p.detach() for p in model.parameters()]
    avg_state = list(averaged.parameters())
    live_state.extend(b for b in model.buffers() if b.is_floating_point())
    avg_state.extend(b for b in averaged.buffers() if b.is_floating_point())

    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim == 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=PEAK_LR,
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    seen = 0

    for epoch, batch_size in enumerate(BATCH_SIZES):
        order = torch.randperm(len(train), device=device)
        loss_sum = torch.zeros((), device=device)
        shift, cutout_radius = (4, 4) if epoch < 8 else (2, 3)
        batch_lr = PEAK_LR * math.sqrt(batch_size / 10)
        for indices in order.split(batch_size):
            position = seen / len(train)
            if position < 0.5:
                lr_scale = (position + batch_size / len(train)) / 0.5
            elif position < 2:
                lr_scale = 1.0
            else:
                progress = (position - 2) / (len(BATCH_SIZES) - 2)
                lr_scale = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = batch_lr * lr_scale

            x = augment(padded[indices], pixels, shift, cutout_radius)
            if seen == 0:
                model.initialize_whitening(x)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x).float(), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            count = indices.numel()
            seen += count
            # Preserve the averaging horizon in images as batch size changes.
            ema_weight = max(1 - 0.996 ** (count / 10), count / seen)
            with torch.no_grad():
                torch._foreach_lerp_(avg_state, live_state, ema_weight)
            loss_sum += loss.detach() * count
        mean_loss = loss_sum.item() / len(train)
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}", flush=True)

    val_images, val_labels = load_subset(val, device)
    val_acc = accuracy(averaged, val_images, val_labels, amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()