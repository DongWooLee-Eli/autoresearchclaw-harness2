"""Train a multiscale residual CNN on the fixed CIFAR-10 subset."""
from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 50
PEAK_LR = 0.0025
PADDING = 4

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.25)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.residual(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels) for _ in range(depth)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.requires_grad_(False)
        self.stage1 = Stage(24, 80, 1)
        self.stage2 = Stage(80, 160, 2)
        self.stage3 = Stage(160, 320, 2)
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(480, 10))

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = images.unfold(2, 2, 2).unfold(3, 2, 2)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
        center = patches.mean(dim=0)
        patches = patches - center
        covariance = (patches.T @ patches) / patches.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ center))

    def forward(self, x):
        x = self.stage1(F.gelu(self.whiten(x)))
        middle = self.stage2(x)
        final = self.stage3(middle)
        local = middle.mean(dim=(2, 3))
        global_features = 0.5 * (final.mean(dim=(2, 3)) + final.amax(dim=(2, 3)))
        return self.classifier(torch.cat((local, global_features), dim=1))

def augment(images, indices, grid):
    batch_size = indices.numel()
    device = images.device
    offsets = torch.randint(2 * PADDING + 1, (2, batch_size, 1, 1), device=device)
    flip = torch.rand((batch_size, 1, 1), device=device) < 0.5
    rows = grid.view(1, 32, 1) + offsets[0]
    cols = torch.where(flip, 31 - grid, grid) + offsets[1]
    crops = images[indices[:, None, None], rows, cols]

    # Keep some crops pixel-aligned while adding small rotations and zooms.
    angle = (torch.rand(batch_size, device=device) * 2 - 1) * (math.pi / 15)
    scale = 0.9 + 0.2 * torch.rand(batch_size, device=device)
    cosine, sine = scale * angle.cos(), scale * angle.sin()
    zeros = torch.zeros_like(cosine)
    theta = torch.stack((cosine, -sine, zeros, sine, cosine, zeros), dim=1)
    nchw = crops.permute(0, 3, 1, 2)
    coordinates = F.affine_grid(theta.reshape(-1, 2, 3), nchw.shape, align_corners=False)
    warped = F.grid_sample(nchw, coordinates, padding_mode="reflection", align_corners=False)
    warp_mask = torch.rand((batch_size, 1, 1, 1), device=device) < 0.5
    crops = torch.where(warp_mask, warped.permute(0, 2, 3, 1), crops)

    jitter = torch.rand((3, batch_size, 1, 1, 1), device=device) * 2 - 1
    gray = crops.mean(dim=-1, keepdim=True)
    crops = gray + (1 + 0.25 * jitter[0]) * (crops - gray)
    crops = (1 + 0.2 * jitter[1]) * crops + 0.2 * jitter[2]

    centers = torch.randint(32, (2, batch_size, 1, 1), device=device)
    mask_rows = (grid.view(1, 32, 1) - centers[0]).abs() < 4
    mask_cols = (grid.view(1, 1, 32) - centers[1]).abs() < 4
    return crops.masked_fill((mask_rows & mask_cols)[..., None], 0).permute(0, 3, 1, 2)

@torch.no_grad()
def update_average(average, model):
    for target, source in zip(average.parameters(), model.parameters()):
        if source.requires_grad:
            target.lerp_(source, 0.2)
    for target, source in zip(average.buffers(), model.buffers()):
        if target.is_floating_point():
            target.lerp_(source, 0.2)
        else:
            target.copy_(source)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(200), labels.split(200)):
        padded = F.pad(x, (2,) * 4, mode="reflect")
        upper = padded[:, :, :32, :32]
        lower = padded[:, :, 4:, 4:]
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float() + model(x.flip((3,))).float()
            logits += 0.5 * (model(upper).float() + model(upper.flip((3,))).float())
            logits += 0.5 * (model(lower).float() + model(lower.flip((3,))).float())
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("A compatible torchvision installation is required to load CIFAR-10.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = device.type == "cuda"

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))
    pixels = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, device=device)
    train_x = pixels[train.indices].to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
    val_x = pixels[val.indices].to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
    train_y = labels[train.indices]
    val_y = labels[val.indices]

    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    del train, val, full, pixels, labels

    padded = F.pad(train_x, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1).contiguous()
    del train_x
    grid = torch.arange(32, device=device)
    weights = []
    affine = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (weights if parameter.ndim > 1 else affine).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": weights, "weight_decay": 0.03}, {"params": affine, "weight_decay": 0.0}],
        lr=PEAK_LR,
    )

    total_steps = EPOCHS * math.ceil(train_y.numel() / BATCH_SIZE)
    warmup = total_steps // 10
    average = None
    step = 0
    for _ in range(EPOCHS):
        for ids in torch.randperm(train_y.numel(), device=device).split(BATCH_SIZE):
            if step < warmup:
                scale = (step + 1) / warmup
            else:
                progress = (step - warmup) / (total_steps - warmup - 1)
                scale = 0.05 + 0.475 * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = PEAK_LR * scale

            x = augment(padded, ids, grid)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[ids], label_smoothing=0.05)
            loss.backward()
            optimizer.step()

            step += 1
            if step == total_steps // 2:
                average = deepcopy(model).train(False).requires_grad_(False)
            elif average is not None and step % 10 == 0:
                update_average(average, model)

    val_acc = accuracy(average, val_x, val_y, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()