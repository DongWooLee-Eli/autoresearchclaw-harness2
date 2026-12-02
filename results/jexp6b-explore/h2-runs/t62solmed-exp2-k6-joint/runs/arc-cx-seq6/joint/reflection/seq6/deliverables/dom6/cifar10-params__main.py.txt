"""Train and score on fixed, disjoint subsets of the CIFAR-10 training set."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
PAD = 3
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def load_subset(subset, device):
    dataset = subset.dataset
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    targets = torch.tensor(dataset.targets, device=device)[subset.indices]
    return images, targets

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(4.0 / 255).sub_(2.0)

def augment(images, pixels):
    batch_size = images.size(0)
    offsets = torch.randint(2 * PAD + 1, (2, batch_size, 1), device=images.device)
    flip = torch.rand(batch_size, 1, device=images.device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    batch = torch.arange(batch_size, device=images.device)
    crops = images[batch[:, None, None], rows[:, :, None], cols[:, None, :]]
    return normalize(crops)

@torch.no_grad()
def accuracy(model, images, targets):
    model.eval()
    correct = 0
    for x, y in zip(images.split(256), targets.split(256)):
        inputs = normalize(x)
        logits = model(inputs) + model(inputs.flip(dims=(-1,)))
        correct += (logits.argmax(dim=1) == y).sum().item()
    return correct / targets.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))
    train_images, train_targets = load_subset(train, device)
    val_images, val_targets = load_subset(val, device)

    train_images = F.pad(
        train_images.permute(0, 3, 1, 2).contiguous(),
        (PAD, PAD, PAD, PAD),
        mode="reflect",
    ).permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.005,
        epochs=EPOCHS,
        steps_per_epoch=math.ceil(len(train) / BATCH_SIZE),
        pct_start=0.15,
    )
    model.train()
    for epoch in range(EPOCHS):
        batches = torch.randperm(len(train), device=device).split(BATCH_SIZE)
        for indices in batches:
            inputs = augment(train_images[indices], pixels)
            logits = model(inputs)
            loss = F.cross_entropy(logits, train_targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_targets)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()