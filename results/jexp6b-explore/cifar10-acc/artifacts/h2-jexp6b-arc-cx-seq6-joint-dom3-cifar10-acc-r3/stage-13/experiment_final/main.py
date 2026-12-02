"""Train once on the CIFAR-10 subset and report validation accuracy."""

import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
PADDING = 4

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.mix = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm3 = nn.BatchNorm2d(out_channels)
        nn.init.constant_(self.norm3.weight, 0.25)

    def forward(self, x):
        x = F.gelu(self.norm1(F.max_pool2d(self.project(x), 2)))
        residual = F.gelu(self.norm2(self.refine(x)))
        return F.gelu(x + self.norm3(self.mix(residual)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=1)
        self.stem.weight.requires_grad_(False)
        self.blocks = nn.Sequential(
            ConvBlock(24, 224),
            ConvBlock(224, 448),
            ConvBlock(448, 896),
        )
        self.classifier = nn.Linear(448 + 896, 10)

    @torch.no_grad()
    def initialize_stem(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        centered = patches - patches.mean(dim=0)
        covariance = centered.T @ centered / (len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.stem.weight.copy_(torch.cat((filters, -filters), dim=0))
        self.stem.bias.zero_()

    def forward(self, x):
        x = self.blocks[0](F.gelu(self.stem(x)))
        middle = self.blocks[1](x)
        final = self.blocks[2](middle)
        context = middle.mean(dim=(2, 3))
        pooled = 0.75 * final.amax(dim=(2, 3)) + 0.25 * final.mean(dim=(2, 3))
        return self.classifier(torch.cat((context, pooled), dim=1))

def load_split(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    labels = torch.as_tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images.float().div_(127.5).sub_(1.0), labels

def augment(images, indices, pixels):
    count = len(indices)
    device = images.device
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    rows = pixels.view(1, 32, 1) + offsets[0]
    columns = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    return images[indices[:, None, None], rows, columns].permute(0, 3, 1, 2)

def lr_factor(step, warmup, total_steps):
    if step < warmup:
        return 0.1 + 0.9 * step / warmup
    progress = (step - warmup) / (total_steps - warmup - 1)
    return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2

@torch.no_grad()
def update_convolutions(weights, velocities, lr_scales, lr, use_cuda):
    for weight, velocity, scale in zip(weights, velocities, lr_scales):
        grad = weight.grad
        velocity.lerp_(grad, 0.05)
        direction = grad.lerp(velocity, 0.95).flatten(1)
        direction = direction / direction.norm().clamp_min(1e-7)
        if use_cuda:
            direction = direction.to(torch.bfloat16)

        # Orthogonalize the momentum across output filters.
        for _ in range(5):
            gram = direction @ direction.T
            polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
            direction = 3.4445 * direction + polynomial @ direction

        direction = direction.float()
        direction = direction / direction.square().mean().sqrt().clamp_min(1e-7)
        layer_lr = lr * scale
        weight.mul_(1 - layer_lr * 0.02)
        weight.add_(direction.reshape_as(weight), alpha=-layer_lr)
        weight.grad = None

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:
        raise RuntimeError("Training requires torchvision with CIFAR10 support.") from exc

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1)
    val_images = val_images.permute(0, 3, 1, 2)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    # Global max pooling produces large, positive features at initialization.
    with torch.no_grad():
        model.classifier.weight.mul_(0.25)
        model.classifier.bias.zero_()

    conv_weights = []
    norm_scales = []
    offsets = [model.stem.bias]
    for layer in model.blocks.modules():
        if isinstance(layer, nn.Conv2d):
            conv_weights.append(layer.weight)
        elif isinstance(layer, nn.BatchNorm2d):
            norm_scales.append(layer.weight)
            offsets.append(layer.bias)

    velocities = [torch.zeros_like(weight) for weight in conv_weights]
    # Preserve the update RMS relative to fan-in-scaled initialization.
    width_lr_scale = math.sqrt(2 / 7)
    conv_lr_scales = [1.0] + [width_lr_scale] * (len(conv_weights) - 1)
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    optimizer = torch.optim.AdamW(
        [
            {"params": norm_scales, "lr": 0.0016},
            {"params": offsets, "lr": 0.004},
            {"params": list(model.classifier.parameters()), "lr": 0.0008 * width_lr_scale},
        ],
        weight_decay=0.0,
        fused=use_cuda,
    )
    peak_rates = [group["lr"] for group in optimizer.param_groups]
    warmups = (steps_per_epoch, steps_per_epoch // 2, steps_per_epoch)
    ema_weight = 1 - 0.97 ** (BATCH_SIZE / 64)
    step = 0

    for epoch in range(EPOCHS):
        if epoch == 2:
            averaged = deepcopy(model).train(False).requires_grad_(False)
            averaged_params = list(averaged.parameters())
            averaged_stats = [buf for buf in averaged.buffers() if buf.is_floating_point()]
            model_params = [param.detach() for param in model.parameters()]
            model_stats = [buf for buf in model.buffers() if buf.is_floating_point()]

        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(train_images, indices, pixels)
            y = train_labels[indices]
            if step == 0:
                model.initialize_stem(x)
            for group, peak, warmup in zip(optimizer.param_groups, peak_rates, warmups):
                group["lr"] = peak * lr_factor(step, warmup, total_steps)
            conv_lr = 0.0009 * lr_factor(step, steps_per_epoch, total_steps)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            update_convolutions(conv_weights, velocities, conv_lr_scales, conv_lr, use_cuda)
            optimizer.step()
            if epoch >= 2:
                with torch.no_grad():
                    torch._foreach_lerp_(averaged_params, model_params, ema_weight)
                    torch._foreach_lerp_(averaged_stats, model_stats, ema_weight)
            step += 1

    with torch.inference_mode():
        correct = torch.zeros((), dtype=torch.long, device=device)
        for x, y in zip(val_images.split(256), val_labels.split(256)):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = averaged(x).float() + averaged(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    print(f"val_acc: {correct.item() / len(val):.4f}")

if __name__ == "__main__":
    main()