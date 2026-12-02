"""Train once on the fixed CIFAR-10 subset with an auxiliary contrastive loss."""

from copy import deepcopy
from math import cos, pi

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCHES_PER_EPOCH = 160
PEAK_LR = 0.00135
PAD = 4

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.residual = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        nn.init.constant_(self.residual[-1].weight, 0.2)

    def forward(self, x):
        x = F.gelu(self.norm1(self.pool(self.project(x))))
        return F.gelu(x + self.residual(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.stages = nn.Sequential(Stage(24, 96), Stage(96, 192), Stage(192, 384))
        self.classifier = nn.Linear(768, 10)
        self.projection = nn.Sequential(
            nn.Linear(768, 256, bias=False),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images[:1024], kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.size(0)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.whiten.weight.copy_(torch.cat((filters, -filters), dim=0))

    def forward(self, x, project=False):
        x = self.stages(F.gelu(self.whiten(x)))
        pooled = torch.cat((x.amax(dim=(2, 3)), x.mean(dim=(2, 3))), dim=1)
        logits = self.classifier(pooled)
        if project:
            return logits, self.projection(pooled)
        return logits

def contrastive_loss(embedding, labels):
    embedding = F.normalize(embedding.float(), dim=1)
    similarity = (embedding @ embedding.T) / 0.12
    diagonal = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    log_prob = F.log_softmax(similarity.masked_fill(diagonal, -1e4), dim=1)
    counts = positive.sum(dim=1)
    per_image = -log_prob.masked_fill(~positive, 0).sum(dim=1) / counts.clamp_min(1)
    return per_image.sum() / (counts > 0).sum().clamp_min(1)

def augment(padded, indices, pixels, strength=1.0):
    batch_size = indices.numel()
    device = padded.device
    offsets = torch.randint(2 * PAD + 1, (2, batch_size, 1, 1), device=device)
    centers = torch.randint(32, (2, batch_size, 1, 1), device=device)
    rows = pixels[None, :, None]
    cols = pixels[None, None, :]
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    source_cols = torch.where(flip, 31 - cols, cols)
    x = padded[indices[:, None, None], offsets[0] + rows, offsets[1] + source_cols]
    x = x.permute(0, 3, 1, 2)

    # Apply an interpolated rotation and zoom to half of the batch.
    warped_count = batch_size // 2
    geometry = torch.rand(2, warped_count, device=device) * 2 - 1
    angle = geometry[0] * (strength * pi / 15)
    scale = 1 + 0.12 * strength * geometry[1]
    cosine = scale * angle.cos()
    sine = scale * angle.sin()
    zero = torch.zeros_like(cosine)
    affine = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    grid = F.affine_grid(affine.reshape(-1, 2, 3), x[:warped_count].shape, align_corners=False)
    x[:warped_count] = F.grid_sample(
        x[:warped_count], grid, padding_mode="reflection", align_corners=False
    )

    color = torch.rand(batch_size, 2, 1, 1, device=device) * 2 - 1
    color = color * (0.2 * strength)
    x.mul_(1 + color[:, :1]).add_(color[:, 1:])
    radius = 5 * strength
    mask = ((rows - centers[0]).abs() < radius) & ((cols - centers[1]).abs() < radius)
    return x.masked_fill_(mask[:, None], 0)

def learning_rate(step, total_steps):
    warmup = 80
    if step < warmup:
        return PEAK_LR * (0.1 + 0.9 * step / warmup)
    decay_start = total_steps // 4
    progress = max(0, step - decay_start) / (total_steps - decay_start - 1)
    return PEAK_LR * (0.05 + 0.95 * (1 + cos(pi * progress)) / 2)

@torch.no_grad()
def update_average(average, model):
    for target, source in zip(average.parameters(), model.parameters()):
        if source.requires_grad:
            target.lerp_(source, 0.012)
    for target, source in zip(average.buffers(), model.buffers()):
        if target.is_floating_point():
            target.lerp_(source, 0.012)
        else:
            target.copy_(source)

@torch.inference_mode()
def accuracy(model, images, labels, mixed_precision):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            logits = model(x).float() + model(x.flip(dims=(3,))).float()
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
                crop = padded[:, :, row:row + 32, col:col + 32]
                logits += 0.25 * (model(crop).float() + model(crop.flip(dims=(3,))).float())
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("This experiment requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images = torch.from_numpy(full.data[train.indices]).to(device, torch.float32).div_(255)
    val_images = torch.from_numpy(full.data[val.indices]).to(device, torch.float32).div_(255)
    targets = torch.tensor(full.targets, device=device)
    train_labels = targets[train.indices]
    val_labels = targets[val.indices]

    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2), unbiased=False)
    train_images = train_images.sub_(mean).div_(std).permute(0, 3, 1, 2)
    val_images = val_images.sub_(mean).div_(std).permute(0, 3, 1, 2)
    padded = F.pad(train_images, (PAD, PAD, PAD, PAD), mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=PEAK_LR, betas=(0.9, 0.99), weight_decay=0.02
    )
    mix_rng = torch.Generator().manual_seed(1)
    total_steps = EPOCHS * BATCHES_PER_EPOCH
    step = 0
    average = None
    for epoch in range(EPOCHS):
        if epoch == EPOCHS // 2:
            average = deepcopy(model).train(False).requires_grad_(False)
        strength = 1.0 - 0.25 * max(0, epoch - 6)
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(BATCHES_PER_EPOCH):
            x = augment(padded, indices, pixels, strength)
            y = train_labels[indices]
            mix = 1.0
            if 2 <= epoch < 8:
                probability, coefficient = torch.rand(2, generator=mix_rng).tolist()
                if probability < 0.4:
                    mix = 0.6 + 0.4 * coefficient
                    x = x.lerp(x.flip(dims=(0,)), 1 - mix)

            use_contrastive = mix == 1.0 and 1 <= epoch < 9
            optimizer.param_groups[0]["lr"] = learning_rate(step, total_steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                output = model(x, project=use_contrastive)
            if use_contrastive:
                logits, embedding = output
            else:
                logits = output
            logits = logits.float()
            loss = F.cross_entropy(logits, y, label_smoothing=0.04)
            if mix < 1:
                reverse_loss = F.cross_entropy(logits, y.flip(dims=(0,)), label_smoothing=0.04)
                loss = mix * loss + (1 - mix) * reverse_loss
            if use_contrastive:
                loss = loss + 0.20 * contrastive_loss(embedding, y)
            loss.backward()
            optimizer.step()
            if average is not None:
                update_average(average, model)
            step += 1

    val_acc = accuracy(average, val_images, val_labels, mixed_precision)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()