"""Train on the fixed CIFAR-10 split and score the fused inference model."""
import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 10
PADDING = 2

def load_subset(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device, dtype=torch.float32)
    labels = torch.as_tensor(dataset.targets)[indices].to(device)
    return images.div_(127.5).sub_(1).permute(0, 3, 1, 2), labels

def augment(images, indices, grid):
    device = images.device
    shape = (len(indices), 1, 1)
    top = torch.randint(2 * PADDING + 1, shape, device=device)
    left = torch.randint(2 * PADDING + 1, shape, device=device)
    flip = torch.rand(shape, device=device) < 0.5
    rows = top + grid.view(1, 32, 1)
    columns = left + torch.where(flip, 31 - grid, grid)
    return images[indices.view(-1, 1, 1), rows, columns].permute(0, 3, 1, 2)

@torch.no_grad()
def accuracy(model, images, labels):
    model.eval()
    counts = []
    for x, y in zip(images.split(256), labels.split(256)):
        logits = 2 * (model(x) + model(x.flip(-1)))
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            crop = padded[:, :, row:row + 32, col:col + 32]
            logits += model(crop) + model(crop.flip(-1))
        counts.append((logits.argmax(dim=1) == y).sum())
    return torch.stack(counts).sum().item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    train_x = F.pad(train_x, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    grid = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.005,
        epochs=EPOCHS,
        steps_per_epoch=math.ceil(len(train) / BATCH_SIZE),
        pct_start=0.15,
        cycle_momentum=False,
    )
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(train_x, indices, grid)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.025)
            loss.backward()
            opt.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_x, val_y)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()