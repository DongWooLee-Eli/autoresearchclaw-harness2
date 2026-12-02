"""Train once on the fixed CIFAR-10 subset and score the validation split."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PADDING = 4
PEAK_LR = 0.0011
CONV_PEAK_LR = 0.0045
WEIGHT_DECAY = 0.014

class ResidualBlock(nn.Module):
    def __init__(self, channels, drop_rate):
        super().__init__()
        self.drop_rate = drop_rate
        self.branch = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.2)

    def forward(self, x):
        residual = self.branch(x)
        if self.training and self.drop_rate:
            keep = 1 - self.drop_rate
            mask = torch.rand((x.size(0), 1, 1, 1), device=x.device) < keep
            residual = residual * mask / keep
        return x + residual

class ResidualStage(nn.Sequential):
    def __init__(self, in_channels, out_channels, drop_rates):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels, rate) for rate in drop_rates),
            nn.GELU(),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        self.whiten.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(24, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            ResidualStage(64, 96, (0.0,)),
            ResidualStage(96, 224, (0.03, 0.06)),
            ResidualStage(224, 384, (0.09, 0.12, 0.15)),
        )
        self.classifier = nn.Linear(384, 10, bias=False)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters)))

    def forward(self, x):
        x = self.features(self.whiten(x))
        pooled = 0.75 * x.amax(dim=(2, 3)) + 0.25 * x.mean(dim=(2, 3))
        return self.classifier(pooled) / 2

def load_split(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    labels = torch.tensor(dataset.targets, device=device)[subset.indices]
    return images, labels

def normalize(images):
    return images.permute(0, 3, 1, 2).float().div_(255).sub_(0.5)

def augment(images, indices, pixels, erase):
    count = indices.numel()
    offsets = torch.randint(
        2 * PADDING + 1, (2, count, 1), device=images.device
    )
    flip = torch.rand((count, 1), device=images.device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    x = normalize(images[indices[:, None, None], rows[:, :, None], cols[:, None, :]])
    if erase:
        centers = torch.randint(32, (2, count, 1), device=images.device)
        in_rows = (pixels - centers[0]).abs() < 5
        in_cols = (pixels - centers[1]).abs() < 5
        active = torch.rand((count, 1, 1), device=images.device) < 0.5
        mask = in_rows[:, :, None] & in_cols[:, None, :] & active
        x.masked_fill_(mask[:, None], 0)
    return x

@torch.no_grad()
def step_convolutions(parameters, buffers, lr, use_bfloat16):
    for parameter, momentum in zip(parameters, buffers):
        gradient = parameter.grad
        momentum.lerp_(gradient, 0.05)
        update = gradient.lerp(momentum, 0.95).flatten(1)
        rows, columns = update.shape
        transpose = rows > columns
        if transpose:
            update = update.T
        update = update / update.norm().clamp_min(1e-7)
        if use_bfloat16:
            update = update.to(torch.bfloat16)
        for _ in range(5):
            gram = update @ update.T
            polynomial = -4.775 * gram + 2.0315 * (gram @ gram)
            update = 3.4445 * update + polynomial @ update
        if transpose:
            update = update.T
        parameter.mul_(1 - lr * WEIGHT_DECAY)
        scale = 0.2 * math.sqrt(max(rows, columns))
        parameter.add_(update.float().reshape_as(parameter), alpha=-lr * scale)

@torch.no_grad()
def update_average(average, model, decay):
    for target, source in zip(average.parameters(), model.parameters()):
        if source.requires_grad:
            target.lerp_(source, 1 - decay)
    for target, source in zip(average.buffers(), model.buffers()):
        if target.is_floating_point():
            target.lerp_(source, 1 - decay)
        else:
            target.copy_(source)

@torch.inference_mode()
def accuracy(model, images, labels, use_bfloat16):
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for batch, targets in zip(images.split(256), labels.split(256)):
        x = normalize(batch)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            logits = 4 * (model(x).float() + model(x.flip((3,))).float())
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in ((2, 0), (2, 4), (0, 2), (4, 2)):
                view = padded[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits += model(view).float() + model(view.flip((3,))).float()
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Training requires torchvision with the CIFAR10 dataset loader.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(normalize(train_images[:1024]))
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    kernels = [p for p in trainable if p.ndim == 4]
    momentum = [torch.zeros_like(p) for p in kernels]
    opt = torch.optim.AdamW(
        [p for p in trainable if p.ndim != 4],
        lr=PEAK_LR, weight_decay=WEIGHT_DECAY, fused=device.type == "cuda",
    )
    batches = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * batches
    warmup_steps = math.ceil(batches / 4)
    # Preserve the reference EMA horizon in training images.
    ema_decay = 0.985 ** (BATCH_SIZE / 64)
    average = None
    step = 0
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(batches):
            if step < warmup_steps:
                multiplier = 0.1 + 0.9 * step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                multiplier = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            opt.param_groups[0]["lr"] = PEAK_LR * multiplier

            x = augment(padded, indices, pixels, erase=epoch > 0)
            model.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.04)
            loss.backward()
            step_convolutions(kernels, momentum, CONV_PEAK_LR * multiplier, use_bfloat16)
            opt.step()
            if average is not None:
                update_average(average, model, decay=ema_decay)
            step += 1

        if epoch == 1:
            average = copy.deepcopy(model).requires_grad_(False).train(False)
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)

    val_acc = accuracy(average, val_images, val_labels, use_bfloat16)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()