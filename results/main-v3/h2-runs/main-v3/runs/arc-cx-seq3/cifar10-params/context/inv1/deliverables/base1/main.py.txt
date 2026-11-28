import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Subset, random_split

from model import CNN


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = "@AGI_ROOT@/agi-harness2/cifar10/data"

    full = torchvision.datasets.CIFAR10(root=root, train=True, download=False)
    train_split, val_split, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    normalize = torchvision.transforms.Normalize(
        (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    )
    train_data = torchvision.datasets.CIFAR10(
        root=root,
        train=True,
        download=False,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.RandomCrop(32, padding=4),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            normalize,
        ]),
    )
    val_data = torchvision.datasets.CIFAR10(
        root=root,
        train=True,
        download=False,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
            normalize,
        ]),
    )
    train_loader = DataLoader(
        Subset(train_data, train_split.indices),
        batch_size=64,
        shuffle=True,
        num_workers=2,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        Subset(val_data, val_split.indices),
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=(device == "cuda"),
    )

    model = CNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)

    for epoch in range(10):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        scheduler.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in val_loader:
            correct += (model(x.to(device)).argmax(-1) == y.to(device)).sum().item()
    val_acc = correct / len(val_loader.dataset)

    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")


if __name__ == "__main__":
    main()