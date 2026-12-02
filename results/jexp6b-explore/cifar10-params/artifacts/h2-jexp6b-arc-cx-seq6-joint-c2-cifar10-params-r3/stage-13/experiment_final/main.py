"""Train and score a compact classifier on the fixed CIFAR-10 split."""
import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
        logits = 2 * (model(images) + model(images.flip(-1)))
        for row, column in ((0, 2), (4, 2), (2, 0), (2, 4)):
            view = padded[:, :, row:row + 32, column:column + 32]
            logits += model(view) + model(view.flip(-1))
        correct += (logits.argmax(1) == targets).sum().item()
    return correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
        ]),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(
        train, batch_size=20, shuffle=True, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        val, batch_size=256, pin_memory=device.type == "cuda"
    )

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = len(train_loader) // 2
    pixels = torch.arange(32, device=device)
    step = 0

    for epoch in range(EPOCHS):
        model.train()
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_size = targets.size(0)
            offsets = torch.randint(0, 7, (2, batch_size, 1), device=device)
            flip = torch.rand(batch_size, 1, device=device) < 0.5
            rows = offsets[0] + pixels
            columns = offsets[1] + torch.where(flip, 31 - pixels, pixels)
            padded = F.pad(images, (3, 3, 3, 3), mode="reflect").permute(0, 2, 3, 1)
            batch_indices = torch.arange(batch_size, device=device)[:, None, None]
            images = padded[batch_indices, rows[:, :, None], columns[:, None, :]]
            images = images.permute(0, 3, 1, 2)

            if step < warmup_steps:
                lr_scale = 0.2 + 0.8 * step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                lr_scale = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = 0.003 * lr_scale

            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), targets, label_smoothing=0.03)
            loss.backward()
            optimizer.step()
            step += 1

        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    del optimizer
    model.fold_batch_norm()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()