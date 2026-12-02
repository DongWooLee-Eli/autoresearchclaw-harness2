import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 20
NUM_CLASSES = 10
PEAK_LR = 0.00125

def conv_norm(in_channels, out_channels, kernel_size=3, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            padding=dilation * (kernel_size // 2),
            dilation=dilation,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False, dilation=1):
        super().__init__()
        self.pool = nn.AvgPool2d(2) if downsample else nn.Identity()
        self.conv1 = conv_norm(in_channels, out_channels, dilation=dilation)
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

class SpatialContext(nn.Module):
    def __init__(self, channels, heads=4, head_dim=32):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner_channels = heads * head_dim
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * inner_channels, bias=False)
        self.project = nn.Linear(inner_channels, channels, bias=False)
        self.scale = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm(tokens))
        qkv = qkv.reshape(batch, height * width, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(query, key, value)
        context = context.transpose(1, 2).reshape(batch, height * width, -1)
        tokens = tokens + self.project(context) * self.scale.to(tokens.dtype)
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)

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
            ResidualBlock(96, 96),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(96, 176, downsample=True),
            ResidualBlock(176, 176),
            ResidualBlock(176, 176),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(176, 256, dilation=2),
            SpatialContext(256),
            ResidualBlock(256, 256),
        )
        feature_count = 2 * (96 + 176 + 256)
        self.feature_norm = nn.BatchNorm1d(feature_count)
        self.dropout = nn.Dropout(0.12)
        self.linear = nn.Linear(feature_count, NUM_CLASSES)
        self.interactions = nn.Sequential(
            nn.Linear(feature_count, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.18),
            nn.Linear(256, NUM_CLASSES),
        )
        nn.init.normal_(self.interactions[-1].weight, std=0.005)
        nn.init.zeros_(self.interactions[-1].bias)

    def forward(self, x):
        local = self.stage2(self.stage1(self.stem(x)))
        texture = self.stage3(local)
        semantic = self.stage4(texture).float().flatten(2)
        salient = semantic.topk(4, dim=2, sorted=False).values.mean(dim=2)
        features = torch.cat(
            (
                *spatial_moments(local),
                *spatial_moments(texture),
                semantic.mean(dim=2),
                salient,
            ),
            dim=1,
        )
        features = self.dropout(self.feature_norm(features))
        return self.linear(features) + self.interactions(features)

def orient(images, orientation):
    if orientation & 1:
        images = images.transpose(-2, -1)
    if orientation & 2:
        images = images.flip(-2)
    if orientation & 4:
        images = images.flip(-1)
    return images

def augment(images, coordinates, color_strength):
    batch_size = images.size(0)
    device = images.device
    size = images.size(-1)
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")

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
    images = padded.permute(0, 2, 3, 1)[
        indices, sample_rows + offsets[0], sample_cols + offsets[1]
    ].permute(0, 3, 1, 2)

    brightness = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.12, 0.12)
    color = torch.empty(batch_size, 3, 1, 1, device=device).uniform_(-0.04, 0.04)
    offset = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.025, 0.025)
    gain = (1 + color_strength * brightness) * (1 + color_strength * color)
    return images * gain + color_strength * offset

def learning_rate(step, total_steps):
    minimum = 0.00007
    warmup_steps = 130
    decay_start = total_steps // 5
    if step < warmup_steps:
        return PEAK_LR * (0.2 + 0.8 * step / warmup_steps)
    progress = max(0, step - decay_start) / (total_steps - decay_start - 1)
    return minimum + 0.5 * (PEAK_LR - minimum) * (1 + math.cos(math.pi * progress))

@torch.inference_mode()
def accuracy(model, images, labels, mean, std, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    crops = ((1, 1, 1.0), (0, 0, 0.5), (1, 0, 0.25))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for start in range(0, len(labels), 200):
            targets = labels[start:start + 200]
            batch = (images[start:start + 200] - mean) / std
            size = batch.size(-1)
            padded = F.pad(batch, (1, 1, 1, 1), mode="reflect")
            scores = torch.zeros((len(targets), NUM_CLASSES), device=images.device)
            for orientation in range(8):
                view = orient(padded, orientation)
                for row, col, weight in crops:
                    crop = view[..., row:row + size, col:col + size]
                    inputs = crop.contiguous(memory_format=torch.channels_last)
                    scores.add_(model(inputs).float(), alpha=weight)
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

    variance, mean = torch.var_mean(
        train_images, dim=(0, 2, 3), unbiased=False, keepdim=True,
    )
    std = variance.sqrt().clamp_min_(1e-6)
    coordinates = torch.arange(train_images.size(-1), device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).train(False).requires_grad_(False)
    parameters = list(model.parameters())
    averaged_parameters = list(averaged.parameters())
    buffers = [buffer for buffer in model.buffers() if buffer.is_floating_point()]
    averaged_buffers = [buffer for buffer in averaged.buffers() if buffer.is_floating_point()]
    optimizer = torch.optim.AdamW(
        parameters, lr=PEAK_LR, weight_decay=0.02, fused=device.type == "cuda",
    )

    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        color_strength = 1.0 if epoch < EPOCHS - 2 else 0.65
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            batch = augment(train_images[indices], coordinates, color_strength)
            batch = ((batch - mean) / std).contiguous(memory_format=torch.channels_last)
            optimizer.param_groups[0]["lr"] = learning_rate(step, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(batch)
            loss = F.cross_entropy(
                logits.float(), train_labels[indices], label_smoothing=0.025,
            )
            loss.backward()
            optimizer.step()

            update_weight = max(0.009, 8.0 / (step + 8.0))
            with torch.no_grad():
                torch._foreach_lerp_(averaged_parameters, parameters, update_weight)
                torch._foreach_lerp_(averaged_buffers, buffers, update_weight)
            step += 1

    val_acc = accuracy(averaged, val_images, val_labels, mean, std, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()