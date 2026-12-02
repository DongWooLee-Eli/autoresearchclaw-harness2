"""Train on the fixed CIFAR-10 subset and score its held-out split."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import random_split

try:
    from torchvision.datasets import CIFAR10
except ModuleNotFoundError as error:
    if error.name != "torchvision":
        raise
    CIFAR10 = None

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PAD = 4
PEAK_LR = 0.0014

class ConvNorm(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvNorm(channels, channels)
        self.conv2 = ConvNorm(channels, channels)
        nn.init.constant_(self.conv2[-1].weight, 0.1)

    def forward(self, x):
        return x + self.conv2(F.gelu(self.conv1(x)))

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__()
        self.down = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(depth)))

    def forward(self, x):
        x = F.gelu(self.norm(F.max_pool2d(self.down(x), 2)))
        return self.blocks(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.requires_grad_(False)
        self.stem = ConvNorm(24, 48)
        self.stage1 = Stage(48, 96, 2)
        self.stage2 = Stage(96, 192, 3)
        self.stage3 = Stage(192, 384, 2)
        self.detail = nn.Linear(192 * 2, 128, bias=False)
        self.detail_norm = nn.LayerNorm(128)
        self.semantic_norm = nn.LayerNorm(384 * 2)
        self.head = nn.Linear(128 + 384 * 2, 10)

    @torch.no_grad()
    def initialize_whitening(self, images):
        # Sample non-overlapping patches to estimate the 12-dimensional covariance.
        patches = F.unfold(images, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        mean = patches.mean(dim=0)
        centered = patches - mean
        covariance = centered.T @ centered / len(centered)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.03).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape(24, 3, 2, 2))
        self.whiten.bias.copy_(-(filters @ mean))

    @staticmethod
    def pool(x):
        return torch.cat((x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)

    def forward(self, x):
        x = F.gelu(self.stem(F.gelu(self.whiten(x))))
        middle = self.stage2(self.stage1(x))
        final = self.stage3(middle)
        detail = self.detail_norm(self.detail(self.pool(middle)))
        semantic = self.semantic_norm(self.pool(final))
        return self.head(torch.cat((detail, semantic), dim=1))

def load_subset(subset, device):
    indices = subset.indices
    images = torch.as_tensor(subset.dataset.data[indices], device=device)
    labels = torch.as_tensor(subset.dataset.targets, device=device)[indices]
    return images, labels

def normalize(images, mean, scale):
    return (images.permute(0, 3, 1, 2).float() - mean) * scale

def augment(images, indices, axis, mean, scale, cutout):
    n = len(indices)
    device = indices.device
    offsets = torch.randint(2 * PAD + 1, (2, n, 1, 1), device=device)
    flip = torch.rand(n, 1, 1, device=device) < 0.5
    rows = axis.view(1, 32, 1) + offsets[0]
    cols = torch.where(flip, 31 - axis, axis) + offsets[1]
    x = normalize(images[indices[:, None, None], rows, cols], mean, scale)

    contrast = 0.85 + 0.30 * torch.rand(n, 1, 1, 1, device=device)
    color_shift = 0.20 * (torch.rand(n, 3, 1, 1, device=device) - 0.5)
    x = x * contrast + color_shift

    if cutout:
        centers = torch.randint(32, (2, n, 1, 1), device=device)
        inside_rows = (axis.view(1, 32, 1) - centers[0]).abs() < 4
        inside_cols = (axis - centers[1]).abs() < 4
        apply = torch.rand(n, 1, 1, device=device) < 0.5
        x = x.masked_fill((inside_rows & inside_cols & apply).unsqueeze(1), 0)
    return x.contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def accuracy(model, images, labels, mean, scale, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    crops = ((2, 2, 2.0), (0, 2, 1.0), (4, 2, 1.0), (2, 0, 1.0), (2, 4, 1.0))
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for batch, targets in zip(images.split(256), labels.split(256)):
            x = normalize(batch, mean, scale)
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            logits = x.new_zeros((len(batch), 10))
            for row, col, weight in crops:
                view = padded[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits += weight * (model(view).float() + model(view.flip((3,))).float())
            correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / len(labels)

def main():
    if CIFAR10 is None:
        raise ModuleNotFoundError(
            "Training requires torchvision to load the fixed CIFAR-10 dataset.",
            name="torchvision",
        )

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(train, device)
    val_x, val_y = load_subset(val, device)

    channel_std, channel_mean = torch.std_mean(
        train_x.float(), dim=(0, 1, 2), unbiased=False
    )
    mean = channel_mean.view(1, 3, 1, 1)
    scale = channel_std.reciprocal().view(1, 3, 1, 1)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(normalize(train_x[:512], mean, scale))

    # Reflect-pad bytes once so random crops can be gathered in one operation.
    padded = F.pad(
        train_x.permute(0, 3, 1, 2), (PAD, PAD, PAD, PAD), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    axis = torch.arange(32, device=device)
    ema = copy.deepcopy(model).train(False).requires_grad_(False)

    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.011},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        betas=(0.9, 0.995),
        fused=device.type == "cuda",
    )
    source = [p.detach() for p in model.parameters() if p.requires_grad]
    target = [q for p, q in zip(model.parameters(), ema.parameters()) if p.requires_grad]
    source.extend(b for b in model.buffers() if b.is_floating_point())
    target.extend(b for b in ema.buffers() if b.is_floating_point())

    batches = math.ceil(len(train_y) / BATCH_SIZE)
    total_steps = EPOCHS * batches
    warmup_steps = batches // 2
    decay_start = 2 * batches
    step = 0
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_y), device=device)
        for indices in order.tensor_split(batches):
            if step < warmup_steps:
                lr_factor = 0.1 + 0.9 * (step + 1) / warmup_steps
            elif step < decay_start:
                lr_factor = 1.0
            else:
                progress = (step - decay_start) / (total_steps - decay_start - 1)
                lr_factor = 0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = PEAK_LR * lr_factor

            x = augment(padded, indices, axis, mean, scale, cutout=epoch > 0)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(target, source, max(0.008, 1 / step))
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)

    val_acc = accuracy(ema, val_x, val_y, mean, scale, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()