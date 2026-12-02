"""Train one CIFAR-10 classifier and report final validation accuracy and size."""
import json

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device, dtype=torch.float32)
    images = images.mul_(2.0 / 255.0).sub_(1.0).permute(0, 3, 1, 2)
    labels = torch.tensor(full.targets)[indices].to(device)
    return images, labels

@torch.no_grad()
def accuracy(model, images, labels):
    correct = torch.zeros((), dtype=torch.int64, device=labels.device)
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        logits = 2 * (model(x) + model(x.flip(3)))
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            view = padded[:, :, row:row + 32, col:col + 32]
            logits += model(view) + model(view.flip(3))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    train_images = F.pad(train_images, (2, 2, 2, 2), mode="reflect")
    train_images = train_images.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=EPOCHS,
        steps_per_epoch=(len(train) + BATCH_SIZE - 1) // BATCH_SIZE,
        pct_start=0.15,
    )

    for epoch in range(EPOCHS):
        for indices in torch.randperm(len(train), device=device).split(BATCH_SIZE):
            offsets = torch.randint(5, (2, len(indices), 1, 1), device=device)
            flip = torch.rand((len(indices), 1, 1), device=device) < 0.5
            rows = offsets[0] + pixels[:, None]
            cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
            x = train_images[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)
            y = train_labels[indices]

            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()