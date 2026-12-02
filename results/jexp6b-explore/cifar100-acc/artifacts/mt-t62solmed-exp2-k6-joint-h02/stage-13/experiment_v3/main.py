"""Train and score a CIFAR-100 classifier on the fixed split."""
import copy
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 40
PEAK_LR = 0.0015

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
        self.whitening_bias = nn.Parameter(torch.zeros(24))
        self.features = nn.Sequential(
            ResidualBlock(24, 80, downsample=True),
            ResidualBlock(80, 80),
            ResidualBlock(80, 160, downsample=True),
            ResidualBlock(160, 160),
            ResidualBlock(160, 320, downsample=True),
            ResidualBlock(320, 320),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.10), nn.Linear(320, 100))

    def forward(self, x):
        x = F.gelu(F.conv2d(x, self.whitening_filters, self.whitening_bias))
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
    scale = (eigenvalues.clamp_min(0) + 0.04).rsqrt()
    filters = (eigenvectors.T * scale[:, None]).reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

def augment(images, indices, affine_strength):
    x = images[indices].permute(0, 3, 1, 2)
    batch_size = indices.numel()
    device = x.device

    translations = torch.randint(-4, 5, (2, batch_size), device=device) / 16.0
    flip = torch.randint(0, 2, (batch_size,), device=device) * 2 - 1
    angle = torch.empty(batch_size, device=device).uniform_(-0.16, 0.16)
    scale = torch.empty(batch_size, device=device).uniform_(-0.12, 0.12)
    angle = angle * affine_strength
    scale = 1 + scale * affine_strength
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    matrices = torch.stack(
        (flip * cosine, -sine, translations[0],
         flip * sine, cosine, translations[1]),
        dim=1,
    ).reshape(batch_size, 2, 3)
    grid = F.affine_grid(matrices, x.shape, align_corners=False)
    x = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="reflection", align_corners=False,
    )

    contrast = torch.empty((batch_size, 1, 1, 1), device=device).uniform_(0.8, 1.2)
    color = torch.empty((batch_size, 3, 1, 1), device=device).uniform_(-0.15, 0.15)
    return (x * contrast + color).contiguous(memory_format=torch.channels_last)

def cutmix(x, rng):
    side = round(32 * math.sqrt(1 - rng.betavariate(1.0, 1.0)))
    row = rng.randrange(32)
    col = rng.randrange(32)
    top = max(0, row - side // 2)
    left = max(0, col - side // 2)
    bottom = min(32, row + (side + 1) // 2)
    right = min(32, col + (side + 1) // 2)
    patch = x[:, :, top:bottom, left:right]
    patch.copy_(patch.roll(1, dims=0))
    return 1 - (bottom - top) * (right - left) / (32 * 32)

def moving_average_state(model):
    return list(model.parameters()) + [
        buffer
        for name, buffer in model.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    ]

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
        x = ((raw.float() - mean) / std).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        logits = torch.zeros((raw.shape[0], 100), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            for top, left, weight in crops:
                crop = padded[:, :, top:top + 32, left:left + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                pair = model(crop).float() + model(crop.flip((3,))).float()
                logits.add_(pair, alpha=weight)
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR100
    except ModuleNotFoundError as error:
        if error.name != "torchvision":
            raise
        raise RuntimeError("Training requires torchvision to load CIFAR-100.") from error

    torch.manual_seed(0)
    rng = random.Random(0)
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
    model = CNN(fit_whitening(train_x)).to(
        device=device, memory_format=torch.channels_last,
    )
    averaged = copy.deepcopy(model).requires_grad_(False)
    averaged.train(False)
    states = moving_average_state(model)
    averaged_states = moving_average_state(averaged)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PEAK_LR, weight_decay=0.025,
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    warmup_steps = steps_per_epoch // 2
    decay_start = steps_per_epoch + warmup_steps
    total_steps = EPOCHS * steps_per_epoch
    step = 0

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        affine_strength = 1.0 if epoch < 8 else 0.5
        for indices in order.split(BATCH_SIZE):
            warmup = min(1.0, (step + 1) / warmup_steps)
            progress = max(0, step - decay_start) / (total_steps - decay_start - 1)
            decay = 0.07 + 0.93 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * warmup * decay

            x = augment(train_x, indices, affine_strength)
            y = train_y[indices]
            mix = 1.0
            if 2 <= epoch <= 7 and rng.random() < 0.25:
                mix = cutmix(x, rng)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()
            loss = mix * F.cross_entropy(logits, y, label_smoothing=0.04)
            if mix < 1:
                loss = loss + (1 - mix) * F.cross_entropy(
                    logits, y.roll(1), label_smoothing=0.04,
                )
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                torch._foreach_lerp_(averaged_states, states, max(0.016, 1 / (step + 1)))
            step += 1

    val_acc = validation_accuracy(averaged, val_x, val_y, mean, std, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()