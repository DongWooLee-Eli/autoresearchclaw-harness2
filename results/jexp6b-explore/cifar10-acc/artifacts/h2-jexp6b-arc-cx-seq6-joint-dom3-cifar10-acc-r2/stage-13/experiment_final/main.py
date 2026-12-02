"""Train once on the fixed CIFAR-10 subset and report validation accuracy."""

import math

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
EMA_START_EPOCH = 6
PADDING = 4

def load_split(device):
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, dtype=torch.long)
    train_images = images[train.indices].to(device=device, dtype=torch.float32).div_(255)
    val_images = images[val.indices].to(device=device, dtype=torch.float32).div_(255)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2), unbiased=False).clamp_min_(1e-6)
    return (
        (train_images - mean) / std,
        labels[train.indices].to(device),
        (val_images - mean) / std,
        labels[val.indices].to(device),
    )

def augment(images, indices, grid):
    device = images.device
    batch_size = indices.numel()
    offsets = torch.randint(2 * PADDING + 1, (2, batch_size, 1), device=device)
    rows = grid + offsets[0]
    flips = torch.rand((batch_size, 1), device=device) < 0.5
    cols = torch.where(flips, 31 - grid, grid) + offsets[1]
    crops = images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return crops.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, device):
    model.eval()
    correct = torch.zeros((), device=device, dtype=torch.long)
    shift = 2
    # Give the centered crop half the weight and split the rest across
    # four small diagonal translations. Pair each crop with its flip.
    corners = ((0, 0), (0, 2 * shift), (2 * shift, 0), (2 * shift, 2 * shift))
    for x, y in zip(images.split(128), labels.split(128)):
        height, width = x.shape[-2:]
        padded = F.pad(x, (shift,) * 4, mode="reflect")
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x).float() + model(x.flip((3,))).float()
            for row, col in corners:
                view = padded[:, :, row:row + height, col:col + width]
                pair = model(view).float() + model(view.flip((3,))).float()
                logits.add_(pair, alpha=0.25)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def make_optimizer(model, use_cuda, steps_per_epoch):
    first_stage, later_stages = [], []
    norm_scales, shifts = [], [model.classifier.bias]
    for stage, weights in zip(model.blocks, (first_stage, later_stages, later_stages)):
        for module in stage.modules():
            if isinstance(module, nn.Conv2d):
                weights.append(module.weight)
            elif isinstance(module, nn.BatchNorm2d):
                norm_scales.append(module.weight)
                shifts.append(module.bias)

    opt = torch.optim.AdamW(
        [
            {"params": first_stage, "lr": 0.00135, "weight_decay": 0.025},
            {
                "params": later_stages,
                "lr": 0.0016,
                "betas": (0.9, 0.98),
                "weight_decay": 0.025,
            },
            {"params": norm_scales, "lr": 0.0015, "weight_decay": 0.0},
            {"params": shifts, "lr": 0.0034, "weight_decay": 0.0},
            {"params": [model.classifier.weight], "lr": 0.0034, "weight_decay": 0.025},
            {"params": [model.stem.weight], "lr": 0.0006, "weight_decay": 0.0},
        ],
        fused=use_cuda,
    )
    total_steps = EPOCHS * steps_per_epoch

    def schedule(warmup, floor, hold=0):
        decay_start = warmup + hold

        def scale(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - decay_start) / (total_steps - 1 - decay_start)
            progress = min(1.0, max(0.0, progress))
            return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

        return scale

    feature_schedule = schedule(steps_per_epoch // 2, 0.05)
    later_schedule = schedule(steps_per_epoch // 2, 0.03, hold=3 * steps_per_epoch // 2)
    fast_schedule = schedule(steps_per_epoch // 10, 0.15)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt,
        [
            feature_schedule,
            later_schedule,
            feature_schedule,
            fast_schedule,
            fast_schedule,
            feature_schedule,
        ],
    )
    return opt, scheduler

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if not use_cuda:
        torch.set_num_threads(min(torch.get_num_threads(), 8))

    train_images, train_labels, val_images, val_labels = load_split(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_images)
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    val_images = val_images.permute(0, 3, 1, 2)
    grid = torch.arange(32, device=device)

    steps_per_epoch = math.ceil(train_labels.numel() / BATCH_SIZE)
    opt, scheduler = make_optimizer(model, use_cuda, steps_per_epoch)
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.985 ** 0.5), use_buffers=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, grid)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_cuda):
                logits = model(x)
                loss = F.cross_entropy(logits, train_labels[indices], label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            if epoch >= EMA_START_EPOCH:
                averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_images, val_labels, device)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()