"""Train and evaluate a compact CIFAR-10 classifier on fixed subsets."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(x):
    batch_size, _, height, width = x.shape
    pad = 3
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    offsets = torch.randint(2 * pad + 1, (2, batch_size, 1, 1), device=x.device)
    rows = torch.arange(height, device=x.device).view(1, height, 1)
    cols = torch.arange(width, device=x.device).view(1, 1, width)
    flip = torch.rand(batch_size, 1, 1, device=x.device) < 0.5
    cols = torch.where(flip, width - 1 - cols, cols)
    batch = torch.arange(batch_size, device=x.device).view(batch_size, 1, 1)
    return padded.permute(0, 2, 3, 1)[
        batch, rows + offsets[0], cols + offsets[1]
    ].permute(0, 3, 1, 2).contiguous()

@torch.no_grad()
def accuracy(model, loader, device, multiview=False):
    model.train(False)
    correct = 0
    flip_correct = 0
    shifted_correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct += (logits.argmax(dim=1) == y).sum().item()
        if multiview:
            flipped = logits + model(x.flip(dims=(-1,)))
            flip_correct += (flipped.argmax(dim=1) == y).sum().item()
            height, width = x.shape[-2:]
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            shifted_logits = torch.zeros_like(logits)
            for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
                crop = padded[:, :, row:row + height, col:col + width]
                shifted_logits += model(crop) + model(crop.flip(dims=(-1,)))
            combined = 0.25 * flipped + 0.0625 * shifted_logits
            shifted_correct += (combined.argmax(dim=1) == y).sum().item()
    size = len(loader.dataset)
    return correct / size, flip_correct / size, shifted_correct / size

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
    ])
    full = torchvision.datasets.CIFAR10(
        root=ROOT, train=True, download=False, transform=transform,
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(train, batch_size=16, shuffle=True)
    val_loader = DataLoader(val, batch_size=256)
    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.12, cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(x.to(device)))
            loss = F.cross_entropy(logits, y.to(device), label_smoothing=0.03)
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch == EPOCHS - 1:
            model.fold_batch_norm()
        single_view_acc, flip_acc, val_acc = accuracy(
            model, val_loader, device, multiview=epoch == EPOCHS - 1,
        )
        print(f"epoch {epoch} train_loss {loss.item():.4f} single_view_acc {single_view_acc:.4f}")

    print(f"final flip_acc {flip_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()