import copy
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split


DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 50


def conv_norm(in_channels, out_channels, kernel_size=3):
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
        self.pool = nn.AvgPool2d(2) if downsample else nn.Identity()
        self.conv1 = conv_norm(in_channels, out_channels)
        self.conv2 = conv_norm(out_channels, out_channels)
        self.skip = (
            conv_norm(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else nn.Identity()
        )
        self.activation = nn.ReLU(inplace=True)
        nn.init.constant_(self.conv2[-1].weight, 0.2)

    def forward(self, x):
        x = self.pool(x)
        residual = self.conv2(self.activation(self.conv1(x)))
        return self.activation(residual + self.skip(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv_norm(3, 48), nn.ReLU(inplace=True))
        self.stage1 = ResidualBlock(48, 48)
        self.stage2 = nn.Sequential(
            ResidualBlock(48, 96, downsample=True),
            ResidualBlock(96, 96),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(96, 160, downsample=True),
            ResidualBlock(160, 160),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(160, 224, downsample=True),
            ResidualBlock(224, 224),
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(160 + 2 * 224),
            nn.Dropout(0.15),
            nn.Linear(160 + 2 * 224, 10),
        )

    def forward(self, x):
        x = self.stage2(self.stage1(self.stem(x)))
        texture = self.stage3(x)
        semantic = self.stage4(texture)
        features = torch.cat(
            (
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
    images = orient(images, random.randrange(8))
    images = F.pad(images, (2, 2, 2, 2), mode="reflect")

    offsets = torch.randint(0, 5, (2, batch_size, 1, 1), device=device)
    rows = coordinates.view(1, -1, 1) + offsets[0]
    cols = coordinates.view(1, 1, -1) + offsets[1]
    batch_indices = torch.arange(batch_size, device=device).view(-1, 1, 1)
    images = images.permute(0, 2, 3, 1)[batch_indices, rows, cols]
    images = images.permute(0, 3, 1, 2)

    brightness = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.88, 1.12)
    color = torch.empty(batch_size, 3, 1, 1, device=device).uniform_(0.96, 1.04)
    offset = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.025, 0.025)
    return images * (brightness * color) + offset


def learning_rate(step, total_steps):
    peak = 0.002
    minimum = 0.00015
    warmup_steps = 80
    if step < warmup_steps:
        return peak * (0.2 + 0.8 * step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))


@torch.inference_mode()
def accuracy(model, images, labels, mean, std, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for start in range(0, len(labels), 256):
        batch = (images[start:start + 256] - mean) / std
        targets = labels[start:start + 256]
        scores = torch.zeros((len(targets), 10), device=images.device)
        for orientation in range(8):
            inputs = orient(batch, orientation).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(inputs)
            scores.add_(logits.float())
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
    coordinates = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).train(False).requires_grad_(False)
    source_parameters = list(model.parameters())
    averaged_parameters = list(averaged.parameters())
    source_buffers = [buffer for buffer in model.buffers() if buffer.is_floating_point()]
    averaged_buffers = [buffer for buffer in averaged.buffers() if buffer.is_floating_point()]
    optimizer = torch.optim.AdamW(
        source_parameters, lr=0.002, weight_decay=0.015, fused=device.type == "cuda",
    )

    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    step = 0
    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            batch = augment(train_images[indices], coordinates)
            batch = ((batch - mean) / std).contiguous(memory_format=torch.channels_last)
            optimizer.param_groups[0]["lr"] = learning_rate(step, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(batch)
            loss = F.cross_entropy(logits.float(), train_labels[indices], label_smoothing=0.04)
            loss.backward()
            optimizer.step()

            # Shorten the averaging window early while the weights change quickly.
            update_weight = max(0.025, 8.0 / (step + 8.0))
            with torch.no_grad():
                torch._foreach_lerp_(averaged_parameters, source_parameters, update_weight)
                torch._foreach_lerp_(averaged_buffers, source_buffers, update_weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, mean, std, use_amp)
    print(f"val_acc: {val_acc:.4f}")


if __name__ == "__main__":
    main()