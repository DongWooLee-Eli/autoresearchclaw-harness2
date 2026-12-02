"""Measure optimizer steps to 50% validation accuracy on CIFAR-10."""
import json
import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
FAILURE_SCORE = 10**9
TRAIN_LOGIT_SCALE = 0.35

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2, ceil_mode=True),
            nn.BatchNorm2d(out_channels, momentum=0.15),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.15),
        )
        nn.init.constant_(self.refine[-1].weight, 0.5)

    def forward(self, images):
        features = self.downsample(images)
        return F.gelu(features + self.refine(features))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        patch_size = 3
        patch_dim = 3 * patch_size ** 2
        self.stem = nn.Conv2d(3, 2 * patch_dim, patch_size, padding=1, bias=False)
        self.stem.requires_grad_(False)
        widths = (48, 96, 128)
        self.features = nn.ModuleList(
            ConvBlock(input_width, width)
            for input_width, width in zip((self.stem.out_channels, *widths), widths)
        )
        descriptor_size = 8 * sum(widths) + widths[-1]
        self.readout_norm = nn.BatchNorm1d(descriptor_size, affine=False, momentum=0.2)
        self.classifier = nn.Linear(descriptor_size, 10)
        covariance_size = 4 * sum(widths)
        self.covariance_norm = nn.BatchNorm1d(covariance_size, affine=False, momentum=0.2)
        self.covariance_classifier = nn.Linear(covariance_size, 10, bias=False)
        nn.init.zeros_(self.covariance_classifier.weight)

    @torch.no_grad()
    def init_whitening(self, images):
        patch_size = self.stem.kernel_size[0]
        patches = F.unfold(images.float(), kernel_size=patch_size, stride=patch_size)
        patches = patches.transpose(1, 2).reshape(-1, self.stem.weight[0].numel())
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (patches.size(0) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        whitening = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.02).rsqrt()[:, None]
        filters = torch.cat((whitening, -whitening), dim=0)
        self.stem.weight.copy_(filters.reshape_as(self.stem.weight))

    def forward(self, images, return_features=False):
        features = F.gelu(self.stem(images))
        pooled = []
        covariances = []
        for block in self.features:
            features = block(features)
            values = features.float()
            mean = F.adaptive_avg_pool2d(values, 2)
            second_moment = F.adaptive_avg_pool2d(values.square(), 2)
            deviation = (second_moment - mean.square()).clamp_min(0).add(1e-4).sqrt()
            pooled.extend((mean.flatten(1), deviation.flatten(1)))

            # Pair channels within each spatial bin and remove the product of their means.
            paired = values.roll(1, dims=1)
            cross_moment = F.adaptive_avg_pool2d(values * paired, 2)
            covariance = cross_moment - mean * mean.roll(1, dims=1)
            covariances.append(covariance.flatten(1))

        pooled.append(values.amax(dim=(2, 3)))
        descriptor = self.readout_norm(torch.cat(pooled, dim=1))
        logits = self.classifier(descriptor)
        interactions = self.covariance_norm(torch.cat(covariances, dim=1))
        logits = logits + 0.5 * self.covariance_classifier(interactions)
        return (logits, descriptor, interactions) if return_features else logits

@torch.no_grad()
def precondition_readout(model, logits, descriptor, interactions, targets):
    # Damp redundant feature directions using a system in batch space.
    descriptor = descriptor.float()
    interactions = 0.5 * interactions.float()
    features = torch.cat((descriptor, interactions), dim=1)
    gram = features @ features.T / features.size(1)
    gram.diagonal().add_(0.5)

    probabilities = (TRAIN_LOGIT_SCALE * logits.float()).softmax(dim=1)
    residual = probabilities - F.one_hot(targets, num_classes=logits.size(1))
    adjusted, _ = torch.linalg.solve_ex(gram, residual)
    grad = adjusted.T @ features * (TRAIN_LOGIT_SCALE / targets.numel())
    primary, covariance = grad.split((descriptor.size(1), interactions.size(1)), dim=1)
    model.classifier.weight.grad.lerp_(primary, 0.75)
    model.covariance_classifier.weight.grad.lerp_(covariance, 0.75)

@torch.inference_mode()
def accuracy(model, images, flipped_images, labels):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        batches = zip(images.split(256), flipped_images.split(256), labels.split(256))
        for batch, flipped, targets in batches:
            logits = model(batch).float() + model(flipped).float()
            correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def learning_rate(step):
    if step <= 8:
        return 0.003 * (0.25 + 0.75 * step / 8)
    progress = min((step - 8) / 442, 1.0)
    return 0.0004 + 0.0013 * (1.0 + math.cos(math.pi * progress))

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Running main.py requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    pixels = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets)

    def materialize(subset):
        indices = torch.tensor(subset.indices)
        images = pixels[indices].to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
        return images.div_(255), labels[indices].to(device)

    train_images, train_labels = materialize(train)
    val_images, val_labels = materialize(val)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    val_flipped = val_images.flip((3,))

    model = CNN()
    model.init_whitening(train_images[:512].cpu())
    model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters()},
            {
                "betas": (0.8, 0.98),
                "params": [
                    *model.classifier.parameters(),
                    *model.covariance_classifier.parameters(),
                ],
            },
        ],
        lr=learning_rate(1),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    averaged = deepcopy(model).train(False).requires_grad_(False)
    source_params = [param.detach() for param in model.parameters() if param.requires_grad]
    average_params = [
        average for source, average in zip(model.parameters(), averaged.parameters())
        if source.requires_grad
    ]
    source_stats = [buffer for buffer in model.buffers() if buffer.is_floating_point()]
    average_stats = [buffer for buffer in averaged.buffers() if buffer.is_floating_point()]

    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    next_validation = 14
    val_acc = 0.0
    score = FAILURE_SCORE
    step = 0
    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            step += 1
            images = train_images[indices]
            targets = train_labels[indices]
            flip = torch.rand((indices.numel(), 1, 1, 1), device=device) < 0.5
            images = torch.where(flip, images.flip((3,)), images)
            images = images.contiguous(memory_format=torch.channels_last)

            lr = learning_rate(step)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * 1.5
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, descriptor, interactions = model(images, return_features=True)
                loss = F.cross_entropy(TRAIN_LOGIT_SCALE * logits.float(), targets)
            loss.backward()
            precondition_readout(model, logits, descriptor, interactions, targets)
            optimizer.step()
            torch._foreach_lerp_(average_params, source_params, max(0.25, 1 / step))
            torch._foreach_lerp_(average_stats, source_stats, 0.5)

            if step == next_validation or step == total_steps:
                val_acc = accuracy(averaged, val_images, val_flipped, val_labels)
                print(f"step {step} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = step
                    break
                if step < 160:
                    next_validation = step + (1 if val_acc >= 0.40 else 2)
                else:
                    next_validation = step + 5
        if score != FAILURE_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()