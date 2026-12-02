"""Train once on the fixed CIFAR-10 split and report the final score."""

import json
from itertools import product

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10

def augment(images):
    batch, _, height, width = images.shape
    device = images.device
    y = torch.arange(height, device=device)
    x = torch.arange(width, device=device)
    offsets = torch.randint(0, 5, (2, batch, 1), device=device)
    flip = torch.rand(batch, 1, device=device) < 0.5
    rows = y + offsets[0]
    columns = torch.where(flip, width - 1 - x, x) + offsets[1]
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    batch_index = torch.arange(batch, device=device)[:, None, None]
    return padded[batch_index, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        height, width = images.shape[-2:]
        padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
        logits = 0
        for top, left in product(range(3), repeat=2):
            view = padded[..., top:top + height, left:left + width]
            logits = logits + model(view) + model(view.flip(dims=(-1,)))
        correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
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
    train_loader = DataLoader(train, batch_size=16, shuffle=True, pin_memory=use_cuda)
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0025, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, div_factor=10, final_div_factor=30,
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
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()