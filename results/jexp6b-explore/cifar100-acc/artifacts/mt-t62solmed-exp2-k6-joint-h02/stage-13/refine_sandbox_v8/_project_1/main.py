"""Train and score one CIFAR-100 classifier on the fixed split."""
import copy
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 25
CROP_PAD = 4
NUM_CLASSES = 100
PEAK_LR = 0.0013
DISTILL_TEMPERATURE = 1.5

def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        self.pool = nn.MaxPool2d(2, ceil_mode=True) if downsample else nn.Identity()
        self.first = conv_bn(in_channels, out_channels)
        self.second = conv_bn(out_channels, out_channels)
        self.skip = (
            conv_bn(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
        nn.init.constant_(self.second[1].weight, 0.3)

    def forward(self, x):
        x = self.pool(x)
        residual = self.second(F.gelu(self.first(x)))
        return F.gelu(self.skip(x) + residual)

class CNN(nn.Module):
    def __init__(self, whitening_filters):
        super().__init__()
        self.register_buffer("whitening_filters", whitening_filters)
        self.features = nn.Sequential(
            ResidualBlock(24, 64, downsample=True),
            ResidualBlock(64, 128, downsample=True),
            ResidualBlock(128, 128),
            ResidualBlock(128, 256, downsample=True),
            ResidualBlock(256, 256),
        )
        self.classifier = nn.Linear(256, NUM_CLASSES)

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening_filters))
        x = self.features(x)
        pooled = x.mean(dim=(2, 3)) + 0.25 * x.amax(dim=(2, 3))
        return self.classifier(pooled)

def subset_tensors(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    labels = torch.tensor([full.targets[index] for index in subset.indices], device=device)
    return images, labels

def fit_whitening(images):
    patches = images[:1024].unfold(1, 2, 2).unfold(2, 2, 2).reshape(-1, 12)
    patches = patches - patches.mean(dim=0)
    covariance = patches.T @ patches / (patches.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
    scales = (eigenvalues.clamp_min(0) + 0.04).rsqrt()
    filters = (eigenvectors.T * scales[:, None]).reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

def pad_images(images, pad):
    return F.pad(
        images.permute(0, 3, 1, 2), (pad,) * 4, mode="reflect",
    ).permute(0, 2, 3, 1).contiguous()

def augment(padded, indices, pixels, late):
    batch_size = indices.numel()
    device = padded.device
    radius = 3 if late else CROP_PAD
    offsets = torch.randint(
        CROP_PAD - radius, CROP_PAD + radius + 1,
        (2, batch_size, 1, 1), device=device,
    )
    flip = torch.rand((batch_size, 1, 1), device=device) < 0.5
    rows = offsets[0] + pixels[None, :, None]
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    x = padded[indices[:, None, None], rows, cols]

    contrast_span = 0.12 if late else 0.20
    color_span = 0.09 if late else 0.15
    contrast = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(
        1 - contrast_span, 1 + contrast_span,
    )
    color_shift = torch.empty((batch_size, 1, 1, 3), device=device).uniform_(
        -color_span, color_span,
    )
    return (x * contrast + color_shift).permute(0, 3, 1, 2)

def cutmix(x, rng):
    side = round(32 * math.sqrt(1 - rng.betavariate(1.0, 1.0)))
    row, col = rng.randrange(32), rng.randrange(32)
    top, left = max(0, row - side // 2), max(0, col - side // 2)
    bottom = min(32, row + (side + 1) // 2)
    right = min(32, col + (side + 1) // 2)
    patch = x[:, :, top:bottom, left:right]
    patch.copy_(patch.roll(1, dims=0))
    return 1 - (bottom - top) * (right - left) / (32 * 32)

def erase_small_patches(x, pixels):
    shape = (x.shape[0], 1, 1)
    centers = torch.randint(0, 32, (2, *shape), device=x.device)
    radius = torch.randint(3, 6, shape, device=x.device)
    erase = torch.rand(shape, device=x.device) < 0.30
    rows = (pixels[None, :, None] - centers[0]).abs() < radius
    cols = (pixels[None, None, :] - centers[1]).abs() < radius
    x.masked_fill_((erase & rows & cols).unsqueeze(1), 0)

def moving_average_state(model):
    return list(model.parameters()) + [
        buffer for name, buffer in model.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    ]

@torch.no_grad()
def teacher_predictions(teacher, clean, indices, labels, use_amp):
    x = clean[indices].permute(0, 3, 1, 2)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_amp):
        logits = teacher(x)
    logits = logits.float()
    confidence = logits.softmax(dim=1).gather(1, labels[:, None]).squeeze(1)
    targets = (logits / DISTILL_TEMPERATURE).softmax(dim=1)
    return targets, confidence

@torch.inference_mode()
def validation_accuracy(model, images, labels, mean, std, use_amp):
    device = images.device
    correct = torch.zeros((), dtype=torch.long, device=device)
    crops = (
        (2, 2, 0.50),
        (0, 0, 0.125),
        (0, 4, 0.125),
        (4, 0, 0.125),
        (4, 4, 0.125),
    )
    for raw, targets in zip(images.split(192), labels.split(192)):
        padded = pad_images((raw.float() - mean) / std, pad=2)
        scores = torch.zeros((raw.shape[0], NUM_CLASSES), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            for top, left, weight in crops:
                crop = padded[:, top:top + 32, left:left + 32].permute(0, 3, 1, 2)
                crop = crop.contiguous(memory_format=torch.channels_last)
                pair = model(crop).float() + model(crop.flip((3,))).float()
                scores.add_(pair, alpha=0.5 * weight)
        correct += (scores.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR100
    except ModuleNotFoundError as error:
        if error.name != "torchvision":
            raise
        raise RuntimeError("Training requires torchvision to load CIFAR-100.") from error

    torch.manual_seed(0)
    mix_rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR100(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0),
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)

    train_x = train_x.float()
    mean = train_x.mean(dim=(0, 1, 2))
    std = train_x.std(dim=(0, 1, 2)).clamp_min(1)
    train_x = (train_x - mean) / std
    whitening_filters = fit_whitening(train_x)
    padded = pad_images(train_x, CROP_PAD)
    del train_x
    inner = slice(CROP_PAD, CROP_PAD + 32)
    clean = padded[:, inner, inner]
    pixels = torch.arange(32, device=device)

    counts = torch.bincount(train_y, minlength=NUM_CLASSES).float() + 1
    log_prior = 0.6 * (counts / counts.mean()).log()

    model = CNN(whitening_filters).to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).requires_grad_(False)
    averaged.train(False)
    states = moving_average_state(model)
    averaged_states = moving_average_state(averaged)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PEAK_LR, weight_decay=0.018,
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        distill_strength = 0.25 * min(1.0, max(0.0, (epoch - 4) / 3))
        for batch_index, indices in enumerate(order.split(BATCH_SIZE)):
            step = epoch * steps_per_epoch + batch_index
            if step < warmup_steps:
                lr_scale = (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                lr_scale = 0.06 + 0.94 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * lr_scale

            x = augment(padded, indices, pixels, late=epoch >= 8)
            y = train_y[indices]
            mix = 1.0
            if 2 <= epoch <= 7:
                if mix_rng.random() < 0.25:
                    mix = cutmix(x, mix_rng)
                else:
                    erase_small_patches(x, pixels)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()
            adjusted = logits + log_prior
            loss = F.cross_entropy(
                adjusted, y, label_smoothing=0.05, reduction="none",
            )
            if mix < 1.0:
                paired_loss = F.cross_entropy(
                    adjusted, y.roll(1), label_smoothing=0.05, reduction="none",
                )
                loss = mix * loss + (1 - mix) * paired_loss
            elif distill_strength > 0:
                targets, confidence = teacher_predictions(
                    averaged, clean, indices, y, use_amp,
                )
                student_log_probs = (logits / DISTILL_TEMPERATURE).log_softmax(dim=1)
                consistency = F.kl_div(
                    student_log_probs, targets, reduction="none",
                ).sum(dim=1)
                loss = loss + (
                    distill_strength * confidence * DISTILL_TEMPERATURE ** 2 * consistency
                )
            loss.mean().backward()
            optimizer.step()

            with torch.no_grad():
                update = max(0.009, 1 / (step + 1))
                torch._foreach_lerp_(averaged_states, states, update)

    val_acc = validation_accuracy(averaged, val_x, val_y, mean, std, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()