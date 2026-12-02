import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 25
NUM_CLASSES = 10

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

def spatial_moments(features):
    variance, mean = torch.var_mean(features.float(), dim=(2, 3), unbiased=False)
    return mean, (variance + 1e-5).sqrt()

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
            ResidualBlock(160, 160),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(160, 224, downsample=True),
            ResidualBlock(224, 224),
        )
        feature_count = 2 * (96 + 160 + 224)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(feature_count),
            nn.Dropout(0.12),
            nn.Linear(feature_count, NUM_CLASSES),
        )

    def forward(self, x):
        local = self.stage2(self.stage1(self.stem(x)))
        texture = self.stage3(local)
        semantic = self.stage4(texture)
        # Spatial dispersion helps distinguish fine texture from uniform cover.
        features = torch.cat(
            (
                *spatial_moments(local),
                *spatial_moments(texture),
                semantic.float().mean(dim=(2, 3)),
                semantic.float().amax(dim=(2, 3)),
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
    size = images.size(-1)
    images = F.pad(images, (2, 2, 2, 2), mode="reflect")

    orientations = torch.randint(0, 8, (batch_size, 1, 1), device=device)
    rows = coordinates.view(1, size, 1)
    cols = coordinates.view(1, 1, size)
    transpose = (orientations & 1) != 0
    sample_rows = torch.where(transpose, cols, rows)
    sample_cols = torch.where(transpose, rows, cols)
    sample_rows = torch.where((orientations & 2) != 0, size - 1 - sample_rows, sample_rows)
    sample_cols = torch.where((orientations & 4) != 0, size - 1 - sample_cols, sample_cols)
    offsets = torch.randint(0, 5, (2, batch_size, 1, 1), device=device)
    indices = torch.arange(batch_size, device=device).view(-1, 1, 1)
    images = images.permute(0, 2, 3, 1)[
        indices, sample_rows + offsets[0], sample_cols + offsets[1]
    ].permute(0, 3, 1, 2)

    brightness = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.88, 1.12)
    color = torch.empty(batch_size, 3, 1, 1, device=device).uniform_(0.96, 1.04)
    offset = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.025, 0.025)
    return images * (brightness * color) + offset

def learning_rate(step, total_steps):
    peak = 0.0014
    minimum = 0.00010
    warmup_steps = 120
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
            size = batch.size(-1)
            shifted = F.pad(batch, (1, 1, 1, 1), mode="reflect")[..., :size, :size]
            scores = torch.zeros((len(targets), NUM_CLASSES), device=images.device)
            # Rotating the shifted crop covers all four diagonal offsets.
            for orientation in range(8):
                centered_view = orient(batch, orientation).contiguous(
                    memory_format=torch.channels_last,
                )
                shifted_view = orient(shifted, orientation).contiguous(
                    memory_format=torch.channels_last,
                )
                scores.add_(model(centered_view).float())
                scores.add_(model(shifted_view).float(), alpha=0.5)
            correct.add_((scores.argmax(dim=1) == targets).sum())
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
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
        parameters, lr=0.0014, weight_decay=0.015, fused=device.type == "cuda",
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
            loss = F.cross_entropy(logits.float(), train_labels[indices], label_smoothing=0.03)
            loss.backward()
            optimizer.step()

            update_weight = max(0.016, 8.0 / (step + 8.0))
            with torch.no_grad():
                torch._foreach_lerp_(averaged_parameters, parameters, update_weight)
                torch._foreach_lerp_(averaged_buffers, buffers, update_weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, mean, std, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()