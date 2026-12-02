"""Train once on the fixed CIFAR-10 subset and report validation accuracy."""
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
PEAK_LR = 0.002
PAD = 4
DECAY_START_EPOCH = 4

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device)
    targets = torch.tensor(full.targets)[indices].to(device)
    return images, targets

def augment(padded, indices, pixels):
    offsets = torch.randint(2 * PAD + 1, (2, len(indices), 1, 1), device=indices.device)
    flip = torch.rand((len(indices), 1, 1), device=indices.device) < 0.5
    rows = pixels[None, :, None] + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    return padded[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, targets, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=targets.device)
    flip_correct = torch.zeros_like(correct)
    shifts = ((-2, 1), (0, 2), (2, 1))
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), targets.split(256)):
            height, width = x.shape[-2:]
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            center_logits = model(x).float() + model(x.flip((3,))).float()
            flip_correct += (center_logits.argmax(dim=1) == y).sum()
            logits = 4 * center_logits
            for dy, row_weight in shifts:
                for dx, col_weight in shifts:
                    if dy == 0 and dx == 0:
                        continue
                    top, left = 2 + dy, 2 + dx
                    view = padded[:, :, top:top + height, left:left + width]
                    view = view.contiguous(memory_format=torch.channels_last)
                    view_logits = model(view).float() + model(view.flip((3,))).float()
                    logits.add_(view_logits, alpha=row_weight * col_weight)
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(targets), flip_correct.item() / len(targets)

def learning_rate(step, steps_per_epoch):
    warmup_steps = steps_per_epoch
    decay_start = DECAY_START_EPOCH * steps_per_epoch
    last_step = EPOCHS * steps_per_epoch - 1
    if step < warmup_steps:
        factor = 0.1 + 0.9 * (step + 1) / warmup_steps
    elif step < decay_start:
        factor = 1.0
    else:
        progress = (step - decay_start) / (last_step - decay_start)
        factor = 0.02 + 0.98 * (1 + math.cos(math.pi * progress)) / 2
    return PEAK_LR * factor

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    train_x = train_x.float().div_(255)
    mean = train_x.mean(dim=(0, 1, 2))
    std = train_x.std(dim=(0, 1, 2))
    train_x.sub_(mean).div_(std)
    val_x = val_x.float().div_(255).sub_(mean).div_(std).permute(0, 3, 1, 2)

    train_x = train_x.permute(0, 3, 1, 2)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_x)
    padded = F.pad(train_x, (PAD, PAD, PAD, PAD), mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=PEAK_LR, weight_decay=0.025, fused=device.type == "cuda",
    )
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99), use_buffers=True)
    steps_per_epoch = math.ceil(len(train_y) / BATCH_SIZE)
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(train_y), device=device)
        for indices in permutation.split(BATCH_SIZE):
            optimizer.param_groups[0]["lr"] = learning_rate(step, steps_per_epoch)
            x = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            if epoch >= 1:
                averaged.update_parameters(model)
            step += 1

    val_acc, flip_acc = accuracy(averaged, val_x, val_y, use_amp)
    print(f"flip_only_acc: {flip_acc:.4f}")
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()