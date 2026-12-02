"""Train once on the fixed CIFAR-10 split and report validation metrics."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(images):
    batch_size, _, height, width = images.shape
    device = images.device
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
    offsets = torch.randint(5, (2, batch_size, 1, 1), device=device)
    rows = torch.arange(height, device=device).view(1, height, 1) + offsets[0]
    cols = torch.arange(width, device=device).view(1, 1, width)
    flips = torch.rand(batch_size, 1, 1, device=device) < 0.5
    cols = torch.where(flips, width - 1 - cols, cols) + offsets[1]
    batch = torch.arange(batch_size, device=device).view(-1, 1, 1)
    return padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = 0.5 * (model(images) + model(images.flip(dims=(-1,))))
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels.to(device, non_blocking=True)).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(
        train, batch_size=20, shuffle=True, pin_memory=pin_memory
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=pin_memory)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-3, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images = augment(images.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch == EPOCHS - 1:
            model.fuse_for_inference()
        val_acc = accuracy(model, val_loader, device)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()