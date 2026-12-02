"""Train on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""

import json
import math

import torch
from torch.nn import functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    labels = torch.tensor([full.targets[i] for i in subset.indices], device=device)
    return images.float().mul_(1.0 / 255).sub_(0.5), labels

def stratified_order(class_indices):
    # Spread each shuffled class through the epoch, using every image once.
    chunks, positions = [], []
    for indices in class_indices:
        count = len(indices)
        device = indices.device
        chunks.append(indices[torch.randperm(count, device=device)])
        ranks = torch.arange(count, device=device) + torch.rand(count, device=device)
        positions.append(ranks / count)
    return torch.cat(chunks)[torch.cat(positions).argsort()]

def augment(images):
    batch_size = images.size(0)
    device = images.device
    offsets = torch.randint(-2, 3, (2, batch_size, 1), device=device)
    coords = torch.arange(32, device=device)
    flipped = torch.rand(batch_size, 1, device=device) < 0.5
    rows = coords + offsets[0]
    cols = torch.where(flipped, 31 - coords, coords) + offsets[1]
    rows = torch.minimum(rows.abs(), 62 - rows)
    cols = torch.minimum(cols.abs(), 62 - cols)
    batch = torch.arange(batch_size, device=device)[:, None, None]
    return images[batch, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)

def learning_rate(step):
    warmup = min(step / 5, 1.0)
    progress = min(max((step - 16) / 24, 0.0), 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return warmup * (0.0006 + 0.0022 * cosine)

def supervised_contrastive(features, labels):
    embeddings = F.normalize(features.float(), dim=1)
    similarities = (embeddings @ embeddings.T) / 0.15
    self_pairs = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~self_pairs
    counts = positives.sum(dim=1)
    positive_scores = similarities.masked_fill(~positives, 0).sum(dim=1)
    denominator = similarities.masked_fill(self_pairs, torch.finfo(similarities.dtype).min)
    per_image = denominator.logsumexp(dim=1) - positive_scores / counts.clamp_min(1)
    has_positive = counts > 0
    return per_image.masked_fill(~has_positive, 0).sum() / has_positive.sum().clamp_min(1)

@torch.no_grad()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
        for start in range(0, len(images), 256):
            x = images[start : start + 256].permute(0, 3, 1, 2)
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == labels[start : start + 256]).sum()
    model.train()
    return correct.item() / len(images)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    del train, val, _, full
    class_indices = [
        torch.where(train_labels == label)[0] for label in range(10)
    ]

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate(1),
        betas=(0.85, 0.98),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    batches_per_epoch = math.ceil(len(train_images) / BATCH_SIZE)
    final_step = EPOCHS * batches_per_epoch
    steps, reached, val_acc = 0, None, 0.0
    next_validation = 14

    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for indices in order.split(BATCH_SIZE):
            images = train_images[indices]
            if steps == 0:
                model.initialize_whitening(images.permute(0, 3, 1, 2))
            x = augment(images)
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
                logits, features = model(x, return_features=True)
            labels = train_labels[indices]
            classification = F.cross_entropy(logits.float(), labels)
            loss = classification + 0.35 * supervised_contrastive(features, labels)
            loss.backward()
            optimizer.step()
            steps += 1

            if steps == next_validation or steps == final_step:
                val_acc = accuracy(model, val_images, val_labels, mixed_precision)
                print(f"step {steps} train_loss {classification.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                next_validation = steps + (1 if steps < 110 else 10)
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()