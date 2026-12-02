"""Train on the fixed CIFAR-10 subset until full validation reaches 50%."""
import copy
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 9

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels, mixed_dilation=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.mixed_dilation = mixed_dilation

    def forward(self, x):
        x = F.max_pool2d(self.conv1(x), 2, ceil_mode=True)
        x = F.gelu(self.norm1(x))
        if self.mixed_dilation:
            # Split output filters while giving both branches all input channels.
            local, context = self.conv2.weight.chunk(2, dim=0)
            residual = torch.cat(
                (F.conv2d(x, local, padding=1),
                 F.conv2d(x, context, padding=2, dilation=2)),
                dim=1,
            )
        else:
            residual = self.conv2(x)
        return F.gelu(x + self.norm2(residual))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 12, 2)
        self.whiten.requires_grad_(False)
        self.groups = nn.Sequential(
            ConvGroup(24, 48, mixed_dilation=True),
            ConvGroup(48, 96),
            ConvGroup(96, 192),
        )
        self.head = nn.Linear(192 * 4, 10)
        self.detail_head = nn.Linear(48 * 16 + 96 * 4, 10, bias=False)
        nn.init.zeros_(self.detail_head.weight)
        self.variation_head = nn.Linear(48 * 16, 10, bias=False)
        nn.init.zeros_(self.variation_head.weight)
        self.correlation_head = nn.Linear(48 * 16, 10, bias=False)
        nn.init.zeros_(self.correlation_head.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        mean = patches.mean(dim=0)
        patches -= mean
        covariance = (patches.T @ patches) / patches.size(0)
        variances, directions = torch.linalg.eigh(covariance)
        filters = directions.T / (variances.clamp_min(0) + 0.01).sqrt()[:, None]
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.whiten(x)
        x = F.gelu(torch.cat((x, -x), dim=1))
        fine = self.groups[0](x)
        middle = self.groups[1](fine)
        coarse = self.groups[2](middle)

        # Regional standard deviation retains response variation lost in the mean.
        fine = fine.float()
        fine_mean = F.avg_pool2d(fine, 4)
        fine_second_moment = F.avg_pool2d(fine.square(), 4)
        fine_variation = (fine_second_moment - fine_mean.square()).clamp_min(0)
        fine_std = (fine_variation + 1e-4).sqrt()
        variation = fine_std.flatten(1)
        variation = F.layer_norm(variation, (variation.size(1),))

        # Compare each local channel with two nearby context channels.
        local, context = fine.chunk(2, dim=1)
        local_mean, context_mean = fine_mean.chunk(2, dim=1)
        local_std, context_std = fine_std.chunk(2, dim=1)
        correlations = []
        for offset in (0, 1):
            product_mean = F.avg_pool2d(local * context.roll(offset, dims=1), 4)
            covariance = product_mean - local_mean * context_mean.roll(offset, dims=1)
            correlation = covariance / (local_std * context_std.roll(offset, dims=1))
            correlations.append(correlation.flatten(1))
        correlation = torch.cat(correlations, dim=1)
        correlation = F.layer_norm(correlation, (correlation.size(1),))
        fine = fine_mean.flatten(1)
        middle = F.avg_pool2d(middle, 4).flatten(1)
        detail = torch.cat(
            (F.layer_norm(fine, (fine.size(1),)),
             F.layer_norm(middle, (middle.size(1),))),
            dim=1,
        )
        coarse_logits = self.head(F.avg_pool2d(coarse, 2).flatten(1))
        return (
            coarse_logits
            + 0.5 * self.detail_head(detail)
            + 0.35 * self.variation_head(variation)
            + 0.25 * self.correlation_head(correlation)
        )

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0)
    labels = torch.tensor(full.targets, device=device)[subset.indices]
    return images, labels

def augmented_batch(images, indices, grid):
    batch_size = indices.numel()
    device = images.device
    shifts = torch.randint(0, 5, (2, batch_size, 1, 1), device=device)
    rows = grid.view(1, 32, 1) + shifts[0]
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    cols = torch.where(flip, 31 - grid, grid) + shifts[1]
    return images[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

def learning_rate(step):
    warmup = min(1.0, (step + 4) / 16)
    progress = min(1.0, max(0.0, (step - 12) / 288))
    decay = 0.2 + 0.4 * (1.0 + math.cos(math.pi * progress))
    return 0.003 * warmup * decay

@torch.inference_mode()
def accuracy(model, images, labels):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast("cuda", enabled=images.is_cuda):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("This run requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    del full, train, val, _

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images[:1024].cpu())
    padded = F.pad(train_images, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    del train_images
    grid = torch.arange(32, device=device)

    averaged = copy.deepcopy(model).train(False).requires_grad_(False)
    shallow_names = ("detail_head.", "variation_head.", "correlation_head.")
    parameter_groups = [
        {"params": [], "lr_scale": 1.0, "ema_rate": 0.15},
        {"params": [], "lr_scale": 1.6, "ema_rate": 0.30},
    ]
    averaged_groups = [[], []]
    averaged_by_name = dict(averaged.named_parameters())
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = int(name.startswith(shallow_names))
            parameter_groups[group]["params"].append(parameter)
            averaged_groups[group].append(averaged_by_name[name])

    buffer_pairs = list(zip(averaged.buffers(), model.buffers()))
    optimizer = torch.optim.AdamW(parameter_groups, lr=0.003, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    steps = 0
    val_acc = 0.0
    score = 10**9
    next_validation = 20
    for epoch in range(EPOCHS):
        batches = torch.randperm(train_labels.numel(), device=device).split(BATCH_SIZE)
        for batch_number, indices in enumerate(batches, start=1):
            x = augmented_batch(padded, indices, grid)
            rate = learning_rate(steps + 1)
            for group in optimizer.param_groups:
                group["lr"] = rate * group["lr_scale"]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(x), train_labels[indices])
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                steps += 1
                with torch.no_grad():
                    for group, targets in zip(optimizer.param_groups, averaged_groups):
                        torch._foreach_lerp_(targets, group["params"], group["ema_rate"])
                    for target, source in buffer_pairs:
                        target.copy_(source)

            final_batch = epoch == EPOCHS - 1 and batch_number == len(batches)
            if steps >= next_validation or final_batch:
                val_acc = accuracy(averaged, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                next_validation = steps + (1 if val_acc >= 0.44 and steps < 125 else 5)
        if score != 10**9:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()