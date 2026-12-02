"""Train on the prescribed CIFAR-10 subset and fine-tune after channel pruning."""
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
PRUNE_AFTER = 6
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(images):
    batch = images.size(0)
    device = images.device
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    grid = torch.arange(32, device=device)
    offsets = torch.randint(9, (2, batch, 1, 1), device=device)
    rows = grid[None, :, None] + offsets[0]
    flip = torch.rand(batch, 1, 1, device=device) < 0.5
    columns = torch.where(flip, 31 - grid, grid) + offsets[1]
    indices = torch.arange(batch, device=device)[:, None, None]
    return padded[indices, rows, columns].permute(0, 3, 1, 2)

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), device=device, dtype=torch.long)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images) + model(images.flip(dims=(-1,)))
        correct += (logits.argmax(1) == labels.to(device, non_blocking=True)).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5,) * 3, (0.25,) * 3),
    ])
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transform,
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(train, batch_size=16, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val, batch_size=256, pin_memory=pin_memory)

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        if epoch == PRUNE_AFTER:
            model = model.prune_channels()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=(EPOCHS - epoch) * len(train_loader), eta_min=0.0001,
            )

        for images, labels in train_loader:
            images = augment(images.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels, label_smoothing=0.03)
            loss.backward()
            optimizer.step()
            scheduler.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()