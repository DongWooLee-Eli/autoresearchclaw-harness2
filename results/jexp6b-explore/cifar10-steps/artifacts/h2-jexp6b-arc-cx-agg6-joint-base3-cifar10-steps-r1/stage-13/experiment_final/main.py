"""Train one CIFAR-10 classifier with learned and patch-statistics features."""

import copy
import json
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
PAD = 2
PEAK_LR = 0.0027
FAILURE_SCORE = 10**9

class ConvGroup(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.project_norm = nn.BatchNorm2d(out_channels, momentum=0.2)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.refine_norm = nn.BatchNorm2d(out_channels, momentum=0.2)

    def forward(self, x):
        base = self.project_norm(F.max_pool2d(self.project(x), 2))
        residual = self.refine_norm(self.refine(F.gelu(base)))
        return F.gelu(base + 0.5 * residual)

class CNN(nn.Module):
    def __init__(self, whitening_filters):
        super().__init__()
        stem_channels = whitening_filters.shape[0]
        self.stem = nn.Conv2d(
            3, stem_channels, kernel_size=3, padding=1, device=whitening_filters.device
        )
        with torch.no_grad():
            self.stem.weight.copy_(whitening_filters)
            self.stem.bias.zero_()
        self.stem.weight.requires_grad_(False)

        self.group1 = ConvGroup(stem_channels, 64)
        self.group2 = ConvGroup(64, 96)
        self.group3 = ConvGroup(96, 128)
        feature_count = 5 * (64 + 96 + 128)
        self.feature_norm = nn.BatchNorm1d(feature_count, affine=False, momentum=0.2)
        self.classifier = nn.Linear(feature_count, 10)
        nn.init.normal_(self.classifier.weight, std=0.008)
        nn.init.zeros_(self.classifier.bias)

        patch_feature_count = 8 * stem_channels
        self.patch_norm = nn.BatchNorm1d(
            patch_feature_count, eps=1e-4, affine=False, momentum=0.2
        )
        self.patch_classifier = nn.Linear(patch_feature_count, 10, bias=False)
        nn.init.zeros_(self.patch_classifier.weight)

    def forward(self, x):
        stem = F.gelu(self.stem(x))
        shallow = self.group1(stem)
        middle = self.group2(shallow)
        deep = self.group3(middle)
        features = torch.cat(
            (
                F.avg_pool2d(shallow, 8).flatten(1),
                shallow.amax(dim=(2, 3)),
                F.avg_pool2d(middle, 4).flatten(1),
                middle.amax(dim=(2, 3)),
                F.avg_pool2d(deep, 2).flatten(1),
                deep.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        learned_logits = self.classifier(self.feature_norm(features.float()))

        # Give the classifier direct access to coarse color and texture statistics.
        patch = stem.detach().float()
        mean = F.avg_pool2d(patch, 16)
        second_moment = F.avg_pool2d(patch.square(), 16)
        spread = (second_moment - mean.square()).clamp_min(1e-6).sqrt()
        patch_features = torch.cat((mean.flatten(1), spread.flatten(1)), dim=1)
        patch_logits = self.patch_classifier(self.patch_norm(patch_features))
        return learned_logits.float() + 0.35 * patch_logits.float()

@torch.no_grad()
def prepare_data(device, image_dtype):
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:
        raise RuntimeError("The training environment requires torchvision.") from exc

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    def load_subset(subset):
        images = torch.from_numpy(full.data[subset.indices]).to(
            device=device, dtype=torch.float32
        )
        labels = torch.tensor(
            [full.targets[index] for index in subset.indices],
            device=device,
            dtype=torch.long,
        )
        return images.div_(255.0), labels

    train_images, train_labels = load_subset(train)
    val_images, val_labels = load_subset(val)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    patches = F.unfold(
        train_images[:1024].permute(0, 3, 1, 2).contiguous(),
        kernel_size=3,
        stride=2,
    ).transpose(1, 2).reshape(-1, 27)
    patches = patches - patches.mean(dim=0)
    covariance = patches.T @ patches / (patches.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    scales = (eigenvalues.clamp_min(0) + 0.008).rsqrt()
    filters = eigenvectors.T * scales[:, None]
    filters = torch.cat((filters, -filters)).reshape(54, 3, 3, 3)

    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (PAD, PAD, PAD, PAD), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous().to(dtype=image_dtype)
    val_images = val_images.to(dtype=image_dtype)
    val_views = torch.stack((val_images, val_images.flip(2)), dim=1)
    val_views = val_views.flatten(0, 1).permute(0, 3, 1, 2)
    return train_images, train_labels, val_views, val_labels, filters

def epoch_order(class_indices):
    """Shuffle each class and spread its examples across the epoch."""
    shuffled = []
    positions = []
    for indices in class_indices:
        count = indices.numel()
        device = indices.device
        shuffled.append(indices[torch.randperm(count, device=device)])
        positions.append(
            (torch.arange(count, device=device) + torch.rand(count, device=device))
            / count
        )
    return torch.cat(shuffled)[torch.cat(positions).argsort()]

def augmented_batch(images, indices, coordinates, radius):
    count = indices.numel()
    offsets = torch.randint(
        PAD - radius, PAD + radius + 1, (2, count, 1, 1), device=images.device
    )
    mirror = torch.rand((count, 1, 1), device=images.device) < 0.5
    rows = offsets[0] + coordinates.view(1, 32, 1)
    columns = coordinates.view(1, 1, 32)
    columns = offsets[1] + torch.where(mirror, 31 - columns, columns)
    return images[indices.view(-1, 1, 1), rows, columns].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, views, labels, use_amp):
    correct = torch.zeros((), device=labels.device, dtype=torch.long)
    with torch.autocast(
        device_type=labels.device.type, dtype=torch.bfloat16, enabled=use_amp
    ):
        for images, targets in zip(views.split(512), labels.split(256)):
            logits = model(images).reshape(-1, 2, 10).sum(dim=1)
            correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def learning_rate(step, max_steps):
    if step <= 4:
        return PEAK_LR * step / 4
    if step <= 60:
        progress = max(0.0, (step - 16) / 44)
        decay = (1 + math.cos(math.pi * progress)) / 2
        return 0.0012 + (PEAK_LR - 0.0012) * decay
    progress = (step - 60) / (max_steps - 60)
    return 0.0002 + 0.0010 * (1 + math.cos(math.pi * progress)) / 2

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    image_dtype = torch.bfloat16 if use_amp else torch.float32

    train_x, train_y, val_views, val_y, filters = prepare_data(device, image_dtype)
    model = CNN(filters).to(device=device, memory_format=torch.channels_last)
    averaged_model = copy.deepcopy(model).requires_grad_(False)
    averaged_model.train(False)

    parameter_pairs = [
        (parameter, average)
        for parameter, average in zip(model.parameters(), averaged_model.parameters())
        if parameter.requires_grad
    ]
    parameters = [parameter for parameter, _ in parameter_pairs]
    averages = [average for _, average in parameter_pairs]
    head_parameters = list(model.classifier.parameters()) + list(
        model.patch_classifier.parameters()
    )
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = [
        parameter for parameter in parameters if id(parameter) not in head_ids
    ]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_parameters}, {"params": head_parameters}],
        lr=PEAK_LR,
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    class_indices = [
        (train_y == label).nonzero(as_tuple=True)[0] for label in range(10)
    ]
    coordinates = torch.arange(32, device=device)
    max_steps = EPOCHS * math.ceil(train_y.numel() / BATCH_SIZE)
    steps = 0
    next_check = 14
    score = FAILURE_SCORE
    val_acc = 0.0

    for _ in range(EPOCHS):
        for indices in epoch_order(class_indices).split(BATCH_SIZE):
            rate = learning_rate(steps + 1, max_steps)
            optimizer.param_groups[0]["lr"] = rate
            optimizer.param_groups[1]["lr"] = 1.45 * rate

            radius = 1 if steps < 48 else PAD
            images = augmented_batch(train_x, indices, coordinates, radius)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                loss = F.cross_entropy(model(images), train_y[indices])
            loss.backward()
            optimizer.step()
            steps += 1

            with torch.no_grad():
                torch._foreach_lerp_(averages, parameters, max(0.25, 1.0 / steps))

            if steps < next_check and steps != max_steps:
                continue

            with torch.no_grad():
                for average, current in zip(averaged_model.buffers(), model.buffers()):
                    average.copy_(current)
            val_acc = accuracy(averaged_model, val_views, val_y, use_amp)
            print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
            if val_acc >= 0.50:
                score = steps
                break

            if steps < 64:
                interval = 1 if val_acc >= 0.44 else 2
            else:
                interval = 6 if val_acc >= 0.475 else 12
            next_check = steps + interval

        if score != FAILURE_SCORE:
            break

    print(json.dumps({
        "val_acc": round(val_acc, 4),
        "steps": score if score != FAILURE_SCORE else None,
    }))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()