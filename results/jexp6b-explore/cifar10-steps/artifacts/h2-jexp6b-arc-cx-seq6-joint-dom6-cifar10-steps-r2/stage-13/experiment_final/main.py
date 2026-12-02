"""Train on the fixed CIFAR-10 split and report the first qualifying step."""
import json
import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
SHIFT = 2
AVERAGE_RATE = 0.20
TEXTURE_COMPONENTS = 24
WIDE_COMPONENTS = 32

@torch.no_grad()
def whitening_filters(images, patch_size=2, components=12):
    """Fit signed whitening filters to nonoverlapping training patches."""
    dimension = 3 * patch_size**2
    mean = torch.zeros(dimension, device=images.device)
    gram = torch.zeros(dimension, dimension, device=images.device)
    count = 0
    for batch in images.split(256):
        pixels = batch.float().div_(127.5).sub_(1)
        patches = F.pixel_unshuffle(pixels, patch_size)
        patches = patches.permute(0, 2, 3, 1).reshape(-1, dimension)
        mean += patches.sum(dim=0)
        gram += patches.T @ patches
        count += patches.size(0)
    mean /= count
    covariance = gram / count - torch.outer(mean, mean)
    values, vectors = torch.linalg.eigh(covariance.cpu())
    values = values[-components:].clamp_min(0)
    vectors = vectors[:, -components:]
    filters = vectors.T * (values + 0.01).rsqrt()[:, None]
    filters = filters.reshape(components, 3, patch_size, patch_size)
    return torch.cat((filters, -filters)).to(images.device)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
        )
        nn.init.constant_(self.refine[-1].weight, 0.25)

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self, filters, texture_filters, wide_filters):
        super().__init__()
        self.register_buffer("whitening", filters)
        self.register_buffer("texture_filters", texture_filters)
        self.register_buffer("wide_filters", wide_filters)
        self.stage1 = ConvBlock(24, 64)
        self.stage2 = ConvBlock(64, 128)
        self.stage3 = ConvBlock(128, 192)
        feature_count = 16 * (24 + texture_filters.size(0)) + 17 * 64 + 5 * 128 + 5 * 192
        feature_count += 9 * wide_filters.size(0)
        self.feature_norm = nn.BatchNorm1d(feature_count, affine=False, momentum=AVERAGE_RATE)
        self.classifier = nn.Linear(feature_count, 10)
        nn.init.normal_(self.classifier.weight, std=0.006)
        nn.init.zeros_(self.classifier.bias)

    @staticmethod
    def summarize(x, pool_size):
        spatial = F.avg_pool2d(x, pool_size).flatten(1)
        strongest = x.amax(dim=(2, 3))
        return torch.cat((spatial, strongest), dim=1)

    def encode(self, x):
        stem = F.gelu(F.conv2d(x, self.whitening))
        texture = F.gelu(F.conv2d(x, self.texture_filters, stride=2))
        stem_features = F.adaptive_avg_pool2d(stem, (4, 4)).flatten(1)
        texture_features = F.adaptive_avg_pool2d(texture, (4, 4)).flatten(1)
        wide = F.gelu(F.conv2d(x, self.wide_filters, stride=4))
        wide_features = F.adaptive_avg_pool2d(wide, (3, 3)).flatten(1)
        fine = self.stage1(stem)
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        features = torch.cat(
            (
                stem_features,
                self.summarize(fine, 4),
                self.summarize(middle, 4),
                self.summarize(coarse, 2),
                texture_features,
                wide_features,
            ),
            dim=1,
        )
        return self.feature_norm(features.float())

    def forward(self, x):
        return self.classifier(self.encode(x))

@torch.no_grad()
def precondition_classifier(classifier, features, logits, labels):
    """Compute a damped minibatch correction for the cross-entropy gradient."""
    features = features.detach().float()
    residual = logits.detach().float().softmax(dim=1)
    residual.scatter_(1, labels[:, None], residual.gather(1, labels[:, None]) - 1)
    gram = (features @ features.T) / features.size(1)
    gram.diagonal().add_(0.5)
    adjusted = torch.linalg.solve_ex(gram, residual).result
    classifier.weight.grad.copy_((adjusted.T @ features) / features.size(0))

def select_subset(images, labels, subset, device):
    indices = torch.tensor(subset.indices)
    x = images[indices].permute(0, 3, 1, 2)
    return x.to(device, memory_format=torch.channels_last), labels[indices].to(device)

def normalized(images):
    return images.float().div_(127.5).sub_(1).contiguous(
        memory_format=torch.channels_last
    )

def augment(padded, indices, coordinates):
    size = indices.numel()
    device = padded.device
    offsets = torch.randint(2 * SHIFT + 1, (2, size, 1, 1), device=device)
    flip = torch.rand(size, 1, 1, device=device) < 0.5
    col = torch.where(flip, 31 - coordinates, coordinates)
    x = padded[
        indices[:, None, None],
        offsets[0] + coordinates[:, None],
        offsets[1] + col,
    ]
    return normalized(x.permute(0, 3, 1, 2))

def stratified_order(class_indices):
    """Shuffle within each class, then interleave by fractional epoch position."""
    order, positions = [], []
    for indices in class_indices:
        size = indices.numel()
        device = indices.device
        order.append(indices[torch.randperm(size, device=device)])
        ranks = torch.arange(size, device=device) + torch.rand(size, device=device)
        positions.append(ranks / size)
    return torch.cat(order)[torch.cat(positions).argsort()]

@torch.no_grad()
def update_average(average, model, step):
    weight = max(AVERAGE_RATE, 1.0 / step)
    for target, source in zip(average.parameters(), model.parameters()):
        target.lerp_(source, weight)
    # Copy the classifier normalization statistics without smoothing them again.
    for target, source in zip(average.buffers(), model.buffers()):
        target.copy_(source)

@torch.inference_mode()
def accuracy(model, images, labels, amp):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x).float() + model(x.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def learning_rate(step):
    if step <= 4:
        return 0.001 * step
    progress = min(1.0, (step - 4) / 200)
    return 0.0006 + 0.0017 * (1 + math.cos(math.pi * progress))

def should_validate(step, total_steps):
    if step == total_steps or 1 <= step <= 90:
        return True
    return step > 90 and step % 10 == 0

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Training requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images, labels = torch.from_numpy(full.data), torch.tensor(full.targets)
    train_x, train_y = select_subset(images, labels, train, device)
    val_x, val_y = select_subset(images, labels, val, device)
    val_x = normalized(val_x)
    class_indices = [(train_y == label).nonzero().flatten() for label in range(10)]
    filters = whitening_filters(train_x)
    texture_filters = whitening_filters(
        train_x, patch_size=4, components=TEXTURE_COMPONENTS
    )
    wide_filters = whitening_filters(train_x, patch_size=8, components=WIDE_COMPONENTS)
    padded = F.pad(train_x, (SHIFT,) * 4, mode="reflect").permute(0, 2, 3, 1)
    coordinates = torch.arange(32, device=device)

    model = CNN(filters, texture_filters, wide_filters).to(
        device, memory_format=torch.channels_last
    )
    average = deepcopy(model).requires_grad_(False).train(False)
    backbone = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("classifier.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr_scale": 1.0},
            {"params": model.classifier.parameters(), "lr_scale": 0.4},
        ],
        lr=learning_rate(1),
        betas=(0.9, 0.99),
        weight_decay=0.01,
    )
    batches_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * batches_per_epoch
    steps, score, val_acc = 0, 10**9, 0.0
    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, coordinates)
            rate = learning_rate(steps + 1)
            for group in optimizer.param_groups:
                group["lr"] = rate * group["lr_scale"]
            # Start with measured statistics instead of the default zero mean and unit variance.
            model.feature_norm.momentum = max(AVERAGE_RATE, 1.0 / (steps + 1))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                features = model.encode(x)
                logits = model.classifier(features)
            targets = train_y[indices]
            loss = F.cross_entropy(logits.float(), targets)
            loss.backward()
            precondition_classifier(model.classifier, features, logits, targets)
            optimizer.step()
            steps += 1
            update_average(average, model, steps)

            if should_validate(steps, total_steps):
                val_acc = accuracy(average, val_x, val_y, amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
        if score == steps:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()