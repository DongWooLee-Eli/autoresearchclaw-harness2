"""Train once on the fixed CIFAR-10 split and report the final score."""

import json
import random

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(x, rng):
    x = F.pad(x, (3, 3, 3, 3), mode="reflect")
    top, left = rng.randrange(7), rng.randrange(7)
    x = x[:, :, top:top + 32, left:left + 32]
    if rng.random() < 0.5:
        x = x.flip(-1)
    return x

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x = x * 4.0 - 2.0
        logits = model(x) + model(x.flip(-1))
        correct += (logits.argmax(1) == y).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(
        root=ROOT, train=True, download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )
    pin = device.type == "cuda"
    train_loader = DataLoader(train, batch_size=32, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val, batch_size=256, pin_memory=pin)
    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.1, div_factor=5, final_div_factor=20, cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(x, rng) * 4.0 - 2.0)
            loss = F.cross_entropy(logits, y, label_smoothing=0.03)
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum += loss.detach() * y.size(0)
        print(f"epoch {epoch} train_loss {loss_sum.item() / len(train):.4f}")

    del optimizer, schedule
    model.fold_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()