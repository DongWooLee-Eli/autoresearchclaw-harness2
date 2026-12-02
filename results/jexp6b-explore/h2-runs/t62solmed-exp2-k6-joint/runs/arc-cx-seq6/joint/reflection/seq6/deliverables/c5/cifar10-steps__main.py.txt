"""Train on the fixed CIFAR-10 split with a cosine classifier and contrastive loss."""

import json
import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import random_split

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(out_channels, momentum=0.2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.2),
        )
        nn.init.constant_(self.refine[-1].weight, 0.25)

    def forward(self, x):
        x = self.downsample(x)
        return F.gelu(x + self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stem.requires_grad_(False)
        self.stages = nn.ModuleList([
            Stage(24, 48),
            Stage(48, 96),
            Stage(96, 128),
        ])
        self.pool_sizes = (4, 2, 2)
        feature_count = 48 * 17 + (96 + 128) * 5
        self.feature_norm = nn.BatchNorm1d(feature_count, momentum=0.2)
        self.head = nn.Linear(feature_count, 10)
        stem_feature_count = 24 * (16 + 4)
        self.stem_norm = nn.BatchNorm1d(stem_feature_count, momentum=0.2)
        self.stem_head = nn.Linear(stem_feature_count, 10, bias=False)
        nn.init.zeros_(self.stem_head.weight)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].float().contiguous(), 2, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        mean = patches.mean(dim=0)
        patches -= mean
        covariance = patches.T @ patches / len(patches)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
        filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.0025).sqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))
        self.stem.bias.copy_(-(filters @ mean.cpu()))

    def forward(self, x, return_features=False):
        x = F.gelu(self.stem(x))
        stem_average = F.adaptive_avg_pool2d(x, 4).flatten(1)
        stem_peaks = F.adaptive_max_pool2d(x, 2).flatten(1)
        stem_features = self.stem_norm(torch.cat((stem_average, stem_peaks), dim=1))
        summaries = []
        for stage, grid in zip(self.stages, self.pool_sizes):
            x = stage(x)
            spatial = F.avg_pool2d(x, x.shape[-1] // grid).flatten(1)
            strongest = x.amax(dim=(2, 3))
            summaries.extend((spatial, strongest))
        features = self.feature_norm(torch.cat(summaries, dim=1))
        directions = F.normalize(features.float(), dim=1)
        class_directions = F.normalize(self.head.weight, dim=1)
        cosine_scores = F.linear(directions, class_directions)
        logits = 16.0 * cosine_scores.float() + self.head.bias
        logits = logits + 0.5 * self.stem_head(stem_features).float()
        if return_features:
            return logits, features
        return logits

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    images.sub_(127.5).div_(64.0)
    images = images.permute(0, 3, 1, 2)
    labels = torch.as_tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images, labels

def augment(images, rows, cols):
    batch = len(images)
    offsets = torch.randint(5, (2, batch, 1, 1), device=images.device)
    flip = torch.rand((batch, 1, 1), device=images.device) < 0.5
    crop_cols = torch.where(flip, 31 - cols, cols) + offsets[1]
    indices = torch.arange(batch, device=images.device)[:, None, None]
    return images[indices, rows + offsets[0], crop_cols].permute(0, 3, 1, 2)

def epoch_batches(class_indices):
    device = class_indices[0].device
    shuffled = [
        indices[torch.randperm(len(indices), device=device)]
        for indices in class_indices
    ]
    shared_count = min(map(len, shuffled))
    class_order = torch.randperm(len(shuffled), device=device)
    balanced = torch.stack([indices[:shared_count] for indices in shuffled], dim=1)
    balanced = balanced[:, class_order].reshape(-1)
    remainder = torch.cat([indices[shared_count:] for indices in shuffled])
    remainder = remainder[torch.randperm(len(remainder), device=device)]
    return torch.cat((balanced, remainder)).split(BATCH_SIZE)

@torch.inference_mode()
def accuracy(model, images, labels):
    correct = torch.zeros((), dtype=torch.int64, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        for x, y in zip(images.split(500), labels.split(500)):
            logits = model(x) + model(x.flip((3,)))
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def supervised_contrastive(features, labels):
    with torch.autocast(features.device.type, enabled=False):
        unit_features = F.normalize(features.float(), dim=1)
        similarities = unit_features @ unit_features.T / 0.15
        diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
        positives = (labels[:, None] == labels[None, :]) & ~diagonal
        positive_count = positives.sum(dim=1)
        positive_mean = similarities.masked_fill(~positives, 0).sum(dim=1)
        positive_mean = positive_mean / positive_count.clamp_min(1)
        log_partition = similarities.masked_fill(diagonal, float("-inf")).logsumexp(dim=1)
        valid = positive_count > 0
        loss = (log_partition - positive_mean).masked_fill(~valid, 0)
        return loss.sum() / valid.sum().clamp_min(1)

def learning_rate(step):
    peak = 0.004
    if step <= 5:
        return peak * (0.30 + 0.70 * step / 5)
    progress = min((step - 5) / 220, 1.0)
    return peak * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))

def main():
    try:
        import torchvision
    except ImportError as error:
        raise RuntimeError("This experiment requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    model = CNN()
    model.fit_whitening(train_images[:1024].cpu())
    model.to(device=device, memory_format=torch.channels_last)

    averaged = deepcopy(model).train(False).requires_grad_(False)
    live_params = [p for p in model.parameters() if p.requires_grad]
    averaged_params = [
        target for source, target in zip(model.parameters(), averaged.parameters())
        if source.requires_grad
    ]
    buffer_pairs = list(zip(averaged.buffers(), model.buffers()))

    padded = F.pad(train_images, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    coords = torch.arange(32, device=device)
    rows, cols = coords[None, :, None], coords[None, None, :]
    optimizer = torch.optim.AdamW(
        live_params,
        lr=learning_rate(1),
        betas=(0.9, 0.95),
        weight_decay=0.03,
        fused=device.type == "cuda",
    )

    class_indices = [
        (train_labels == label).nonzero(as_tuple=True)[0]
        for label in range(10)
    ]
    final_step = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    steps, next_check, reached = 0, 5, None
    for _ in range(EPOCHS):
        for indices in epoch_batches(class_indices):
            x = augment(padded[indices], rows, cols)
            y = train_labels[indices]
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                logits, features = model(x, return_features=True)
                classification_loss = F.cross_entropy(logits, y)
            loss = classification_loss + 0.3 * supervised_contrastive(features, y)
            loss.backward()
            optimizer.step()
            steps += 1

            with torch.no_grad():
                weight = max(0.25, 1.0 / steps)
                torch._foreach_lerp_(averaged_params, live_params, weight)

            if steps == next_check or steps == final_step:
                for target, source in buffer_pairs:
                    target.copy_(source)
                val_acc = accuracy(averaged, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                if steps >= 100:
                    next_check = steps + 5
                elif val_acc >= 0.43:
                    next_check = steps + 1
                elif val_acc >= 0.40:
                    next_check = steps + 2
                else:
                    next_check = steps + 5
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()