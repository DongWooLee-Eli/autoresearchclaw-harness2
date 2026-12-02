"""Train on the fixed CIFAR-10 subset and score the full validation split."""
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN
from optimizer import ConvMuon

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
CUTOUT_RADII = (4, 5, 6, 7, 8, 8, 8, 7, 6, 5)
BATCH_SIZE = 64
CONV_LR = 0.006
ADAM_LR = 0.0025
PADDING = 4

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    labels = torch.as_tensor(full.targets, device=device)[subset.indices]
    return (images / 255.0 - 0.5) / 0.25, labels

def augment(images, pixels, max_cutout_radius):
    count = images.size(0)
    device = images.device

    # With unit scale, integer offsets reproduce reflected random crops.
    zoom = torch.empty(count, 1, 1, device=device).uniform_(0.83, 1.16)
    zoom = torch.where(torch.rand(count, 1, 1, device=device) < 0.35, zoom, 1.0)
    flip = torch.where(torch.rand(count, 1, 1, device=device) < 0.5, -1.0, 1.0)
    shift = torch.randint(-PADDING, PADDING + 1, (2, count, 1, 1), device=device)
    center = (pixels.float() - 15.5) / 15.5
    rows = zoom * center[None, :, None] + shift[0] / 15.5
    columns = flip * zoom * center[None, None, :] + shift[1] / 15.5
    grid = torch.stack(torch.broadcast_tensors(columns, rows), dim=-1)
    batch = F.grid_sample(images, grid, padding_mode="reflection", align_corners=True)

    contrast = torch.empty(count, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    brightness = torch.empty(count, 1, 1, 1, device=device).uniform_(-0.2, 0.2)
    saturation = torch.empty(count, 1, 1, 1, device=device).uniform_(0.65, 1.35)
    channel_shift = torch.empty(count, 3, 1, 1, device=device).uniform_(-0.12, 0.12)
    gray = batch.mean(dim=1, keepdim=True)
    batch = torch.lerp(gray, batch, saturation) * contrast + brightness + channel_shift

    centers = torch.randint(32, (2, count, 1, 1), device=device)
    radius = torch.randint(3, max_cutout_radius + 1, (2, count, 1, 1), device=device)
    cut_rows = (pixels[None, :, None] - centers[0]).abs() < radius[0]
    cut_columns = (pixels[None, None, :] - centers[1]).abs() < radius[1]
    batch = batch.masked_fill((cut_rows & cut_columns)[:, None], 0)
    return batch.contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def accuracy(model, images, labels, autocast):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    offsets = (-2, 0, 2)
    for batch, targets in zip(images.split(256), labels.split(256)):
        batch = batch.permute(0, 3, 1, 2)
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
        logits = torch.zeros((batch.size(0), 10), device=batch.device, dtype=torch.float32)
        with autocast():
            for dy in offsets:
                for dx in offsets:
                    top, left = 2 + dy, 2 + dx
                    view = padded[:, :, top:top + 32, left:left + 32]
                    view = view.contiguous(memory_format=torch.channels_last)
                    weight = 2.0 if dy == dx == 0 else 1.0
                    logits.add_(model(view).float(), alpha=weight)
                    logits.add_(model(view.flip((3,))).float(), alpha=weight)
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = nullcontext
    if device.type == "cuda":
        def autocast():
            return torch.autocast("cuda", dtype=torch.bfloat16)

    full = CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    del full, train, val

    model = CNN().to(device=device, memory_format=torch.channels_last)
    train_images = train_images.permute(0, 3, 1, 2)
    model.initialize_stem(train_images[:1024])
    pixels = torch.arange(32, device=device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    conv_optimizer = ConvMuon([p for p in trainable if p.ndim == 4], lr=CONV_LR)
    adam_optimizer = torch.optim.AdamW(
        [p for p in trainable if p.ndim != 4], lr=ADAM_LR, weight_decay=0.04
    )
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.87), use_buffers=True)
    steps_per_epoch = math.ceil(train_labels.numel() / BATCH_SIZE)
    total_steps = len(CUTOUT_RADII) * steps_per_epoch
    warmup = steps_per_epoch
    step = 0

    model.train()
    for epoch, max_cutout_radius in enumerate(CUTOUT_RADII):
        indices = torch.randperm(train_labels.numel(), device=device)
        for batch_indices in indices.tensor_split(steps_per_epoch):
            if step < warmup:
                multiplier = 0.1 + 0.9 * step / warmup
            else:
                progress = (step - warmup) / (total_steps - warmup - 1)
                multiplier = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            conv_optimizer.param_groups[0]["lr"] = CONV_LR * multiplier
            adam_optimizer.param_groups[0]["lr"] = ADAM_LR * multiplier
            batch = augment(train_images[batch_indices], pixels, max_cutout_radius)
            model.zero_grad(set_to_none=True)
            with autocast():
                loss = F.cross_entropy(
                    model(batch), train_labels[batch_indices], label_smoothing=0.05
                )
            loss.backward()
            conv_optimizer.step()
            adam_optimizer.step()
            if epoch >= 1 and (step + 1) % 4 == 0:
                average.update_parameters(model)
            step += 1

    val_acc = accuracy(average, val_images, val_labels, autocast)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()