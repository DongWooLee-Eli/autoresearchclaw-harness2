"""Train a compact CIFAR-10 classifier on the prescribed split."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(images):
    batch, _, height, width = images.shape
    device = images.device
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
    offsets = torch.randint(0, 5, (2, batch, 1, 1), device=device)
    rows = torch.arange(height, device=device).view(1, height, 1)
    cols = torch.arange(width, device=device).view(1, 1, width)
    flip = torch.rand(batch, 1, 1, device=device) < 0.5
    cols = torch.where(flip, width - 1 - cols, cols)
    sample = torch.arange(batch, device=device).view(batch, 1, 1)
    crops = padded.permute(0, 2, 3, 1)[sample, rows + offsets[0], cols + offsets[1]]
    return crops.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True).mul_(4).sub_(2)
        labels = labels.to(device, non_blocking=True)
        logits = 2 * (model(images) + model(images.flip((-1,))))
        height, width = images.shape[-2:]
        padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            view = padded[:, :, row:row + height, col:col + width].contiguous()
            logits += model(view) + model(view.flip((-1,)))
        correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=torchvision.transforms.ToTensor()
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(train, batch_size=16, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(val, batch_size=256, pin_memory=pin_memory)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0035, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.10, div_factor=5.0, final_div_factor=20.0
    )
    for epoch in range(EPOCHS):
        model.train()
        total_loss = torch.zeros((), device=device)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True).mul_(4).sub_(2)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(augment(images)), labels, label_smoothing=0.03)
            loss.backward()
            optimizer.step()
            schedule.step()
            total_loss += loss.detach() * labels.size(0)
        print(f"epoch {epoch} train_loss {total_loss.item() / len(train):.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()