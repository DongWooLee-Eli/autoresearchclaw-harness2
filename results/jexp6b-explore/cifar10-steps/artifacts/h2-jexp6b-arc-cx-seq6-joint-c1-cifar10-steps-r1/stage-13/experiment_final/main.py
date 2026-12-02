"""Train on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

import json
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
VAL_BATCH_SIZE = 512
TARGET_ACCURACY = 0.50
PADDING = 2
PEAK_LR = 0.0026
CONTRASTIVE_WEIGHT = 0.2
CONTRASTIVE_TEMPERATURE = 0.15
TIME_BUDGET_SECONDS = 270
FAILURE_SCORE = 10**9

def load_data(device):
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, dtype=torch.long)
    train_images = images[train.indices].to(device=device, dtype=torch.float32).div_(255)
    val_images = images[val.indices].to(device=device, dtype=torch.float32).div_(255)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    return (
        train_images.permute(0, 3, 1, 2),
        labels[train.indices],
        val_images.permute(0, 3, 1, 2),
        labels[val.indices].to(device),
    )

def stratified_order(class_indices, generator):
    """Shuffle each class and interleave samples in proportion to class size."""
    shuffled = []
    positions = []
    for indices in class_indices:
        count = indices.numel()
        if count == 0:
            continue
        shuffled.append(indices[torch.randperm(count, generator=generator)])
        jitter = torch.rand(count, generator=generator)
        positions.append((torch.arange(count) + jitter) / count)
    return torch.cat(shuffled)[torch.cat(positions).argsort()]

def augment(padded_images, indices, pixels, radius, generator):
    size = indices.numel()
    offsets = torch.randint(
        -radius, radius + 1, (2, size, 1, 1), device=indices.device, generator=generator
    )
    flip = torch.rand((size, 1, 1), device=indices.device, generator=generator) < 0.5
    if radius == 1:
        translate = torch.rand((size, 1, 1), device=indices.device, generator=generator) < 0.65
        offsets.mul_(translate)
    offsets.add_(PADDING)
    rows = offsets[0] + pixels.view(1, 32, 1)
    columns = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    return padded_images[indices[:, None, None], rows, columns].permute(0, 3, 1, 2)

def supervised_contrastive_loss(features, targets):
    """Pull together same-class embeddings within the current training batch."""
    features = features.float()
    features = F.normalize(features - features.mean(dim=1, keepdim=True), dim=1, eps=1e-6)
    similarities = (features @ features.T) / CONTRASTIVE_TEMPERATURE

    diagonal = torch.eye(len(targets), device=targets.device, dtype=torch.bool)
    positives = targets[:, None].eq(targets[None, :]) & ~diagonal
    log_probs = F.log_softmax(similarities.masked_fill(diagonal, -1e4), dim=1)
    positive_counts = positives.sum(dim=1)
    per_image = -log_probs.masked_fill(~positives, 0.0).sum(dim=1)
    per_image = per_image / positive_counts.clamp_min(1)
    return per_image.sum() / positive_counts.gt(0).sum().clamp_min(1)

@torch.inference_mode()
def accuracy(model, images, flipped_images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for start in range(0, len(labels), VAL_BATCH_SIZE):
            stop = start + VAL_BATCH_SIZE
            logits = model(images[start:stop]).float()
            logits.add_(model(flipped_images[start:stop]).float())
            correct += (logits.argmax(dim=1) == labels[start:stop]).sum()
    return correct.item() / len(labels)

def learning_rate(step, steps_per_epoch, total_steps):
    warmup_steps = 5
    decay_start = 24
    if step <= warmup_steps:
        return PEAK_LR * (0.35 + 0.65 * step / warmup_steps)
    if step <= decay_start:
        return PEAK_LR
    if step <= steps_per_epoch:
        progress = (step - decay_start) / (steps_per_epoch - decay_start)
        return PEAK_LR * (0.60 + 0.20 * (1 + math.cos(math.pi * progress)))
    progress = (step - steps_per_epoch) / (total_steps - steps_per_epoch)
    return PEAK_LR * (0.10 + 0.25 * (1 + math.cos(math.pi * progress)))

def train(model, train_images, train_labels, val_images, val_labels, use_amp, deadline):
    device = train_images.device
    class_indices = [(train_labels == label).nonzero(as_tuple=True)[0] for label in range(10)]
    train_labels = train_labels.to(device)

    padded_images = F.pad(train_images, (PADDING,) * 4, mode="reflect")
    padded_images = padded_images.permute(0, 2, 3, 1).contiguous()
    flipped_val = val_images.flip(dims=(3,)).contiguous(memory_format=torch.channels_last)
    if use_amp:
        val_images = val_images.to(torch.bfloat16)
        flipped_val = flipped_val.to(torch.bfloat16)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=PEAK_LR,
        betas=(0.9, 0.99),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    pixels = torch.arange(32, device=device)
    shuffle_rng = torch.Generator().manual_seed(0)
    augment_rng = torch.Generator(device=device).manual_seed(1)
    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    steps = 0
    next_validation = 18
    val_acc = 0.0
    model.train()

    for epoch in range(EPOCHS):
        radius = 1 if epoch == 0 else PADDING
        order = stratified_order(class_indices, shuffle_rng).to(device)
        for indices in order.tensor_split(steps_per_epoch):
            if time.monotonic() >= deadline:
                return val_acc, FAILURE_SCORE

            images = augment(padded_images, indices, pixels, radius, augment_rng)
            targets = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, features = model(images, return_features=True)
            classification_loss = F.cross_entropy(logits.float(), targets)
            contrastive_loss = supervised_contrastive_loss(features, targets)
            loss = classification_loss + CONTRASTIVE_WEIGHT * contrastive_loss
            loss.backward()
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1, steps_per_epoch, total_steps)
            optimizer.step()
            steps += 1

            if steps == next_validation or steps == total_steps:
                val_acc = accuracy(model, val_images, flipped_val, val_labels, use_amp)
                print(f"step {steps} train_loss {classification_loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET_ACCURACY:
                    return val_acc, steps
                model.train()

                if 24 <= steps < 80 or val_acc >= 0.45:
                    next_validation = steps + 1
                elif steps < 24 or val_acc >= 0.40:
                    next_validation = steps + 2
                else:
                    next_validation = steps + 6

    return val_acc, FAILURE_SCORE

def main():
    deadline = time.monotonic() + TIME_BUDGET_SECONDS
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    train_images, train_labels, val_images, val_labels = load_data(device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[:1024])
    val_acc, score = train(
        model, train_images, train_labels, val_images, val_labels, use_amp, deadline
    )

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()