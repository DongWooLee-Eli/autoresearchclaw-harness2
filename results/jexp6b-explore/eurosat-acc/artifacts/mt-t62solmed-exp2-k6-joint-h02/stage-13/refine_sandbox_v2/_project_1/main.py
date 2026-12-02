import copy
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 40
NUM_CLASSES = 10

def conv_norm(in_channels, out_channels, kernel_size=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride,
            padding=kernel_size // 2, bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Linear(channels, channels // 8)
        self.expand = nn.Linear(channels // 8, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        scale = 2.0 * self.expand(F.silu(self.reduce(pooled))).sigmoid()
        return x * scale[:, :, None, None]

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False, gated=False):
        super().__init__()
        self.conv1 = conv_norm(in_channels, out_channels, stride=2 if downsample else 1)
        self.conv2 = conv_norm(out_channels, out_channels)
        self.gate = ChannelGate(out_channels) if gated else nn.Identity()
        self.skip = nn.Identity()
        if downsample:
            self.skip = nn.Sequential(
                nn.AvgPool2d(2),
                conv_norm(in_channels, out_channels, kernel_size=1),
            )
        nn.init.constant_(self.conv2[-1].weight, 0.25)

    def forward(self, x):
        residual = self.conv2(F.silu(self.conv1(x)))
        return F.silu(self.skip(x) + self.gate(residual))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv_norm(3, 64), nn.SiLU())
        self.stage1 = ResidualBlock(64, 64)
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 112, downsample=True),
            ResidualBlock(112, 112),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(112, 192, downsample=True, gated=True),
            ResidualBlock(192, 192, gated=True),
            ResidualBlock(192, 192, gated=True),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(192, 288, downsample=True, gated=True),
            ResidualBlock(288, 288, gated=True),
        )
        feature_count = 112 + 192 + 2 * 288
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(feature_count),
            nn.Dropout(0.15),
            nn.Linear(feature_count, NUM_CLASSES),
        )

    def forward(self, x):
        local = self.stage2(self.stage1(self.stem(x)))
        texture = self.stage3(local)
        semantic = self.stage4(texture)
        features = torch.cat(
            (
                local.mean(dim=(2, 3)),
                texture.mean(dim=(2, 3)),
                semantic.mean(dim=(2, 3)),
                semantic.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(features)

def orient(images, orientation):
    if orientation & 1:
        images = images.transpose(-2, -1)
    if orientation & 2:
        images = images.flip(-2)
    if orientation & 4:
        images = images.flip(-1)
    return images

def augment(images, coordinates):
    batch_size = images.size(0)
    device = images.device
    width = images.size(-1)
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")

    transforms = torch.randint(8, (batch_size, 1, 1), device=device)
    rows = coordinates.view(1, -1, 1)
    cols = coordinates.view(1, 1, -1)
    rows, cols = (
        torch.where(transforms & 1 != 0, cols, rows),
        torch.where(transforms & 1 != 0, rows, cols),
    )
    rows = torch.where(transforms & 2 != 0, width - 1 - rows, rows)
    cols = torch.where(transforms & 4 != 0, width - 1 - cols, cols)
    offsets = torch.randint(5, (2, batch_size, 1, 1), device=device)
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1, 1)
    images = padded.permute(0, 2, 3, 1)[batch_indices, rows + offsets[0], cols + offsets[1]]
    images = images.permute(0, 3, 1, 2)

    # Keep most images at native resolution so fine textures survive augmentation.
    if random.random() < 0.35:
        angle = torch.empty(batch_size, device=device).uniform_(-0.26, 0.26)
        scale = torch.empty(batch_size, device=device).uniform_(0.88, 1.12)
        cosine = angle.cos() * scale
        sine = angle.sin() * scale
        zero = torch.zeros_like(angle)
        matrix = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
        grid = F.affine_grid(matrix.view(-1, 2, 3), images.shape, align_corners=False)
        images = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)

    gain = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    color = torch.empty(batch_size, 3, 1, 1, device=device).uniform_(0.96, 1.04)
    offset = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.025, 0.025)
    return images * (gain * color) + offset

def learning_rate(step, total_steps):
    peak = 0.0018
    minimum = 0.00012
    warmup_steps = 75
    if step < warmup_steps:
        return peak * (0.2 + 0.8 * step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))

@torch.inference_mode()
def accuracy(model, images, labels, mean, std, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for start in range(0, len(labels), 200):
            targets = labels[start:start + 200]
            batch = (images[start:start + 200] - mean) / std
            scores = torch.zeros((len(targets), NUM_CLASSES), device=images.device)
            for orientation in range(8):
                inputs = orient(batch, orientation).contiguous(memory_format=torch.channels_last)
                scores.add_(model(inputs).float())
            correct.add_((scores.argmax(dim=1) == targets).sum())
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    x, y = torch.load(DATA_PATH, weights_only=True)
    dataset = TensorDataset(x.float() / 255, y)
    train, val, _, _ = random_split(
        dataset, [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    images, labels = dataset.tensors
    train_images = images[train.indices].to(device, memory_format=torch.channels_last)
    train_labels = labels[train.indices].to(device, dtype=torch.long)
    val_images = images[val.indices].to(device, memory_format=torch.channels_last)
    val_labels = labels[val.indices].to(device, dtype=torch.long)

    variance, mean = torch.var_mean(train_images, dim=(0, 2, 3), unbiased=False, keepdim=True)
    std = variance.sqrt().clamp_min_(1e-6)
    coordinates = torch.arange(train_images.size(-1), device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).train(False).requires_grad_(False)
    parameters = list(model.parameters())
    averaged_parameters = list(averaged.parameters())
    buffers = [buffer for buffer in model.buffers() if buffer.is_floating_point()]
    averaged_buffers = [buffer for buffer in averaged.buffers() if buffer.is_floating_point()]
    optimizer = torch.optim.AdamW(
        parameters, lr=0.0018, weight_decay=0.025, fused=device.type == "cuda",
    )

    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            batch = augment(train_images[indices], coordinates)
            targets = train_labels[indices]
            mix_weight = 1.0
            if 0 < epoch < EPOCHS - 2 and random.random() < 0.25:
                mix_weight = random.betavariate(0.4, 0.4)
                mix_weight = max(mix_weight, 1.0 - mix_weight)
                batch = batch.lerp(batch.flip(0), 1.0 - mix_weight)

            batch = ((batch - mean) / std).contiguous(memory_format=torch.channels_last)
            optimizer.param_groups[0]["lr"] = learning_rate(step, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(batch)
            logits = logits.float()
            loss = F.cross_entropy(logits, targets, label_smoothing=0.035)
            if mix_weight < 1.0:
                mixed_loss = F.cross_entropy(logits, targets.flip(0), label_smoothing=0.035)
                loss = loss.lerp(mixed_loss, 1.0 - mix_weight)
            loss.backward()
            optimizer.step()

            update_weight = max(0.017, 8.0 / (step + 8.0))
            with torch.no_grad():
                torch._foreach_lerp_(averaged_parameters, parameters, update_weight)
                torch._foreach_lerp_(averaged_buffers, buffers, update_weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, mean, std, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()