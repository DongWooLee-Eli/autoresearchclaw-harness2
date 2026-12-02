"""Train and validate a compact CIFAR-10 classifier."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(x):
    flip = torch.rand((x.size(0), 1, 1, 1), device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    top, left = torch.randint(0, 5, (2,)).tolist()
    return F.pad(x, (2, 2, 2, 2), mode="reflect")[
        :, :, top:top + 32, left:left + 32
    ]

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for x, y in loader:
        x = x.to(device).mul(4.0).sub(2.0)
        logits = 0.5 * (model(x) + model(x.flip(-1)))
        correct += (logits.argmax(dim=1) == y.to(device)).sum().item()
    return correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val, batch_size=256)
    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = len(train_loader) // 2

    def lr_factor(step):
        if step < warmup_steps:
            return 0.25 + 0.75 * step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.05 + 0.95 * (1.0 + math.cos(math.pi * progress)) / 2.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    model.train()
    for epoch in range(EPOCHS):
        loss_sum = torch.zeros((), device=device)
        for x, y in train_loader:
            x = augment(x.to(device)).mul(4.0).sub(2.0)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * y.size(0)
        print(f"epoch {epoch} train_loss {loss_sum.item() / len(train):.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()