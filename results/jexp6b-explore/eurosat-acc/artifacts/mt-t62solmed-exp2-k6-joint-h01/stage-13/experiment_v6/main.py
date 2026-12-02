import copy
import math
import random
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import TensorDataset, random_split

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
NUM_CLASSES = 10
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.00145
FINAL_LR = 0.00008

CONTEXT_WEIGHT = 0.45
TEXTURE_WEIGHT = 0.25
FUSION_WEIGHT = 0.30

class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, channels // 8, 1)
        self.expand = nn.Conv2d(channels // 8, channels, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3), keepdim=True)
        gates = self.expand(F.silu(self.reduce(pooled))).sigmoid()
        return x * (2 * gates)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, attention=False, dilation=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.attention = ChannelAttention(out_channels) if attention else nn.Identity()
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        nn.init.constant_(self.features[-1].weight, 0.2)

    def forward(self, x):
        return F.silu(self.attention(self.features(x)) + self.skip(x))

class SpatialContext(nn.Module):
    def __init__(self, channels, heads, head_width=32):
        super().__init__()
        self.heads = heads
        self.head_width = head_width
        inner_width = heads * head_width
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * inner_width, bias=False)
        self.project = nn.Linear(inner_width, channels, bias=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        qkv = self.qkv(self.norm(tokens))
        qkv = qkv.reshape(batch, height * width, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(query, key, value)
        context = context.transpose(1, 2).reshape(batch, height * width, -1)
        tokens = tokens + 0.2 * self.project(context)
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)

class SpatialPool(nn.Module):
    def __init__(self, channels, heads=4, value_width=32):
        super().__init__()
        self.heads = heads
        self.value_width = value_width
        self.keys = nn.Conv2d(channels, heads, 1)
        self.values = nn.Conv2d(channels, heads * value_width, 1, bias=False)

    def forward(self, x):
        weights = self.keys(x).flatten(2).float().softmax(dim=-1)
        values = self.values(x).reshape(x.size(0), self.heads, self.value_width, -1)
        return (values.float() * weights.unsqueeze(2)).sum(dim=-1).flatten(1)

def spatial_statistics(x):
    variance, mean = torch.var_mean(x.float(), dim=(2, 3), unbiased=False)
    return torch.cat((mean, (variance + 1e-5).sqrt()), dim=1)

def embedding(in_features, width):
    return nn.Sequential(
        nn.LayerNorm(in_features),
        nn.Linear(in_features, width),
        nn.SiLU(inplace=True),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            ResidualBlock(48, 48),
            nn.MaxPool2d(2),
            ResidualBlock(48, 96),
            ResidualBlock(96, 96),
            ResidualBlock(96, 96),
        )
        self.middle = nn.Sequential(
            nn.AvgPool2d(2),
            ResidualBlock(96, 192, attention=True),
            ResidualBlock(192, 192, attention=True),
            ResidualBlock(192, 192, attention=True),
        )
        self.coarse = nn.Sequential(
            nn.AvgPool2d(2),
            ResidualBlock(192, 320, attention=True),
            ResidualBlock(320, 320, attention=True),
            SpatialContext(320, heads=5),
            ResidualBlock(320, 320, attention=True),
        )
        self.texture = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(96, 160, attention=True),
            ResidualBlock(160, 160, attention=True, dilation=2),
            ResidualBlock(160, 192, attention=True),
            SpatialContext(192, heads=4),
            ResidualBlock(192, 192, attention=True, dilation=2),
        )

        self.context_pool = SpatialPool(320)
        self.texture_pool = SpatialPool(192)
        self.context_embedding = embedding(2 * (96 + 192 + 320) + 128, 384)
        self.texture_embedding = embedding(2 * (96 + 192) + 128, 320)
        self.context_head = nn.Sequential(nn.Dropout(0.16), nn.Linear(384, NUM_CLASSES))
        self.texture_head = nn.Sequential(nn.Dropout(0.16), nn.Linear(320, NUM_CLASSES))
        self.fusion_head = nn.Sequential(
            embedding(384 + 320, 320),
            nn.Dropout(0.20),
            nn.Linear(320, NUM_CLASSES),
        )
        self.auxiliary_head = nn.Sequential(
            nn.LayerNorm(2 * 192),
            nn.Linear(2 * 192, NUM_CLASSES),
        )

    def forward(self, x, training_outputs=False):
        fine = self.stem(x)
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        texture = self.texture(fine)

        fine_stats = spatial_statistics(fine)
        middle_stats = spatial_statistics(middle)
        context_features = self.context_embedding(torch.cat(
            (fine_stats, middle_stats, spatial_statistics(coarse), self.context_pool(coarse)),
            dim=1,
        ))
        texture_features = self.texture_embedding(torch.cat(
            (fine_stats, spatial_statistics(texture), self.texture_pool(texture)),
            dim=1,
        ))
        context_logits = self.context_head(context_features)
        texture_logits = self.texture_head(texture_features)
        fusion_logits = self.fusion_head(torch.cat((context_features, texture_features), dim=1))

        if training_outputs:
            return context_logits, texture_logits, fusion_logits, self.auxiliary_head(middle_stats)
        return (
            CONTEXT_WEIGHT * context_logits.float()
            + TEXTURE_WEIGHT * texture_logits.float()
            + FUSION_WEIGHT * fusion_logits.float()
        )

def load_subset(subset, device):
    indices = torch.as_tensor(subset.indices)
    images, labels = subset.dataset.tensors
    return (
        images.index_select(0, indices).to(device),
        labels.index_select(0, indices).to(device=device, dtype=torch.long),
    )

def resample(images, scale, angle, offset_x, offset_y):
    cosine = scale * angle.cos()
    sine = scale * angle.sin()
    transform = torch.stack(
        (cosine, -sine, offset_x, sine, cosine, offset_y), dim=1
    ).reshape(-1, 2, 3)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    return F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)

def augment(images, use_affine):
    batch_size, _, height, width = images.shape
    device = images.device
    shape = (batch_size, 1, 1, 1)

    flips = torch.rand((3, batch_size, 1, 1, 1), device=device) < 0.5
    images = torch.where(flips[0], images.flip(-1), images)
    images = torch.where(flips[1], images.flip(-2), images)
    images = torch.where(flips[2], images.transpose(-1, -2), images)

    if use_affine:
        scale = images.new_empty(batch_size).uniform_(0.82, 1.13)
        angle = images.new_empty(batch_size).uniform_(-1.0, 1.0)
        wide_rotation = torch.rand(batch_size, device=device) < 0.35
        angle = angle * torch.where(wide_rotation, math.pi / 4, 0.20)
        offsets = images.new_empty((2, batch_size)).uniform_(-0.13, 0.13)
        images = resample(images, scale, angle, offsets[0], offsets[1])
    else:
        padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
        offsets = torch.randint(0, 5, (2, batch_size, 1, 1), device=device)
        rows = torch.arange(height, device=device)[None, :, None] + offsets[0]
        cols = torch.arange(width, device=device)[None, None, :] + offsets[1]
        batch = torch.arange(batch_size, device=device)[:, None, None]
        images = padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)

    contrast = images.new_empty(shape).uniform_(0.87, 1.13)
    brightness = images.new_empty(shape).uniform_(-0.04, 0.04)
    color_gain = images.new_empty((batch_size, 3, 1, 1)).uniform_(0.94, 1.06)
    center = images.mean(dim=(2, 3), keepdim=True)
    return ((images - center) * contrast + center * color_gain + brightness).clamp_(0, 1)

def blend_batch(images, rng):
    fraction = rng.betavariate(0.5, 0.5)
    fraction = max(fraction, 1 - fraction)
    partners = images.flip(0)
    if rng.random() < 0.5:
        return images.lerp(partners, 1 - fraction), fraction

    height, width = images.shape[-2:]
    side = math.sqrt(1 - fraction)
    patch_height = max(1, round(height * side))
    patch_width = max(1, round(width * side))
    top = rng.randrange(height - patch_height + 1)
    left = rng.randrange(width - patch_width + 1)
    rows = slice(top, top + patch_height)
    cols = slice(left, left + patch_width)
    images[:, :, rows, cols] = partners[:, :, rows, cols]
    return images, 1 - (patch_height * patch_width) / (height * width)

def learning_rate(step, total_steps, warmup_steps):
    if step < warmup_steps:
        fraction = (step + 1) / warmup_steps
        return PEAK_LR * (0.15 + 0.85 * fraction)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return FINAL_LR + (PEAK_LR - FINAL_LR) * (1 + math.cos(math.pi * progress)) / 2

def precision_context(use_bfloat16):
    if use_bfloat16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()

@torch.inference_mode()
def accuracy(model, images, labels, mean, std, use_bfloat16):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    orientations = ((), (-1,), (-2,), (-2, -1))

    for image_batch, label_batch in zip(images.split(160), labels.split(160)):
        full = (image_batch - mean) / std
        height, width = full.shape[-2:]
        crop = F.interpolate(
            full[:, :, 2:-2, 2:-2],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        zeros = full.new_zeros(len(full))
        rotated = resample(full, zeros + 0.94, zeros + math.pi / 12, zeros, zeros)
        padded = F.pad(full, (1, 1, 1, 1), mode="reflect")
        scores = full.new_zeros((len(full), NUM_CLASSES))

        with precision_context(use_bfloat16):
            for views, weight in ((full, 0.69), (crop, 0.18), (rotated, 0.05)):
                for oriented in (views, views.transpose(-1, -2)):
                    for dims in orientations:
                        view = oriented.flip(dims) if dims else oriented
                        view = view.contiguous(memory_format=torch.channels_last)
                        scores.add_(model(view), alpha=weight / 8)

            for row, col in ((0, 0), (0, 2), (2, 0), (2, 2)):
                view = padded[:, :, row:row + height, col:col + width]
                view = view.contiguous(memory_format=torch.channels_last)
                scores.add_(model(view), alpha=0.02)

        correct += (scores.argmax(dim=1) == label_batch).sum()

    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    x, y = torch.load(DATA_PATH)
    train, val, _, _ = random_split(
        TensorDataset(x.float() / 255, y),
        [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    train_images, train_labels = load_subset(train, device)
    val_images, val_labels = load_subset(val, device)
    del x, y, train, val, _

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged_model = copy.deepcopy(model).train(False).requires_grad_(False)

    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in parameters if p.ndim > 1], "weight_decay": 0.035},
            {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        fused=device.type == "cuda",
    )
    averaged_parameters = list(averaged_model.parameters())
    statistics = [buffer for buffer in model.buffers() if buffer.is_floating_point()]
    averaged_statistics = [
        buffer for buffer in averaged_model.buffers() if buffer.is_floating_point()
    ]

    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    step = 0

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        final_epochs = epoch >= EPOCHS - 2
        affine_probability = 0.24 if final_epochs else 0.40
        auxiliary_weight = 0.05 if final_epochs else 0.12

        for indices in order.split(BATCH_SIZE):
            images = augment(train_images[indices], rng.random() < affine_probability)
            targets = F.one_hot(train_labels[indices], NUM_CLASSES).float()
            if 0 < epoch < EPOCHS - 2 and rng.random() < 0.30:
                images, mix = blend_batch(images, rng)
                targets = targets.lerp(targets.flip(0), 1 - mix)
            targets.mul_(0.975).add_(0.025 / NUM_CLASSES)

            images = ((images - mean) / std).contiguous(memory_format=torch.channels_last)
            lr = learning_rate(step, total_steps, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            with precision_context(use_bfloat16):
                context, texture, fusion, auxiliary = model(images, training_outputs=True)
            loss = (
                CONTEXT_WEIGHT * F.cross_entropy(context.float(), targets)
                + TEXTURE_WEIGHT * F.cross_entropy(texture.float(), targets)
                + FUSION_WEIGHT * F.cross_entropy(fusion.float(), targets)
                + auxiliary_weight * F.cross_entropy(auxiliary.float(), targets)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            optimizer.step()

            step += 1
            with torch.no_grad():
                weight = max(0.009, 1 / step)
                torch._foreach_lerp_(averaged_parameters, parameters, weight)
                torch._foreach_lerp_(averaged_statistics, statistics, weight)

    val_acc = accuracy(averaged_model, val_images, val_labels, mean, std, use_bfloat16)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()