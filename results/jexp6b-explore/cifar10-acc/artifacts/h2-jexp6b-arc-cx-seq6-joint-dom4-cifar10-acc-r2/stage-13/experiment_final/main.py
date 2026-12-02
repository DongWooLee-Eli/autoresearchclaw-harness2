"""Train on the fixed CIFAR-10 subset and score the full validation split."""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 20
PADDING = 4
PEAK_LR = 0.00125
# Two smaller updates retain the same EMA weight as one 40-image update.
EMA_DECAY = math.sqrt(0.985)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, x):
        return F.gelu(x + self.branch(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, channels, blocks, pool):
        super().__init__(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            pool,
            nn.BatchNorm2d(channels),
            nn.GELU(),
            *(ResidualBlock(channels) for _ in range(blocks)),
        )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 54, 3, padding=1, bias=True)
        self.features = nn.Sequential(
            Stage(54, 80, blocks=1, pool=nn.MaxPool2d(2)),
            Stage(80, 160, blocks=2, pool=nn.MaxPool2d(2)),
            Stage(160, 320, blocks=2, pool=nn.MaxPool2d(3, stride=1, padding=1)),
        )
        self.classifier = nn.Linear(320, 10)

    @torch.no_grad()
    def fit_stem(self, images):
        # Use 3x3 patches sampled at stride two from the training split.
        patches = F.unfold(images.contiguous(), kernel_size=3, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        mean = patches.mean(dim=0)
        patches.sub_(mean)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T * eigenvalues.clamp_min(0).add(0.01).rsqrt()[:, None]
        filters = torch.cat((filters, -filters)).to(mean.device)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean))

    def forward(self, x):
        x = self.features(F.gelu(self.stem(x)))
        pooled = 0.75 * x.mean(dim=(2, 3)) + 0.25 * x.amax(dim=(2, 3))
        return self.classifier(pooled)

def load_split(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device, dtype=torch.float32)
    images.div_(255)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images, labels

def augment(images, pixels):
    count = images.size(0)
    device = images.device
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1), device=device)
    rows = offsets[0] + pixels
    flipped = torch.rand((count, 1), device=device) < 0.5
    columns = offsets[1] + torch.where(flipped, 31 - pixels, pixels)
    batch = torch.arange(count, device=device)[:, None, None]
    return images[batch, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)

def cutmix(images, targets, pixels):
    count = images.size(0)
    device = images.device
    centers = torch.randint(32, (2, count, 1), device=device)
    half_size = 16 * torch.rand((count, 1), device=device).sqrt()
    rows = (pixels - centers[0]).abs() < half_size
    cols = (pixels - centers[1]).abs() < half_size
    mask = rows[:, :, None] & cols[:, None, :]
    fraction = mask.float().mean(dim=(1, 2)).unsqueeze(1)
    mixed = torch.where(mask[:, None], images.roll(1, dims=0), images)
    return mixed.contiguous(memory_format=torch.channels_last), targets.lerp(
        targets.roll(1, dims=0), fraction
    )

def learning_rate(step, steps_per_epoch):
    if step < steps_per_epoch:
        return PEAK_LR * (0.1 + 0.9 * (step + 1) / steps_per_epoch)
    progress = (step - steps_per_epoch) / ((EPOCHS - 1) * steps_per_epoch - 1)
    return PEAK_LR * (0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_cuda):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            logits = model(x).float() + model(x.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Training requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.backends.cudnn.benchmark = use_cuda

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    train_targets = F.one_hot(train_labels, num_classes=10).float()
    val_images, val_labels = load_split(full, val, device)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    train_images = train_images.permute(0, 3, 1, 2)
    val_images = val_images.permute(0, 3, 1, 2)
    model = CNN().to(device, memory_format=torch.channels_last)
    model.fit_stem(train_images)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    averaged = deepcopy(model).train(False).requires_grad_(False)
    stem_params = list(model.stem.parameters())
    body_params = list(model.features.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": body_params}, {"params": stem_params, "lr": 0.0}],
        lr=PEAK_LR, weight_decay=0.02, fused=use_cuda,
    )
    live_state = list(model.parameters()) + [
        b for b in model.buffers() if b.is_floating_point()
    ]
    shadow = list(averaged.parameters()) + [
        b for b in averaged.buffers() if b.is_floating_point()
    ]
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)

    model.train()
    model.stem.requires_grad_(False)
    for epoch in range(EPOCHS):
        if epoch == 2:
            model.stem.requires_grad_(True)
        order = torch.randperm(len(train), device=device)
        for batch, indices in enumerate(order.split(BATCH_SIZE)):
            x = augment(padded[indices], pixels)
            y = train_targets[indices]
            if 1 <= epoch < EPOCHS - 2 and (epoch + batch) % 2 == 0:
                x, y = cutmix(x, y, pixels)
            lr = learning_rate(epoch * steps_per_epoch + batch, steps_per_epoch)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = 0.25 * lr if epoch >= 2 else 0.0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadow, live_state, 1 - EMA_DECAY)

    val_acc = accuracy(averaged, val_images, val_labels, use_cuda)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()