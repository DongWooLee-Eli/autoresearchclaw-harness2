"""Train once on the fixed CIFAR-10 split and report the parameter score."""
import json

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10

def average_snapshot(averaged, current, count):
    """Average floating-point state and copy integer counters."""
    if not averaged.is_floating_point():
        return current
    return averaged + (current - averaged) / (count + 1)

def augment(images):
    """Independently crop and horizontally flip each training image."""
    batch, _, height, width = images.shape
    device = images.device
    padding = 3
    padded = F.pad(images, (padding,) * 4, mode="reflect").permute(0, 2, 3, 1)
    offsets = torch.randint(2 * padding + 1, (2, batch, 1, 1), device=device)
    rows = torch.arange(height, device=device)[None, :, None] + offsets[0]
    cols = torch.arange(width, device=device)[None, None, :]
    flipped = torch.rand(batch, 1, 1, device=device) < 0.5
    cols = torch.where(flipped, width - 1 - cols, cols) + offsets[1]
    indices = torch.arange(batch, device=device)[:, None, None]
    return padded[indices, rows, cols].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        height = images.size(-2)
        padded = F.pad(images, (0, 0, 1, 1), mode="reflect")
        logits = model(images) + model(images.flip(dims=(-1,)))
        for start in (0, 2):
            shifted = padded[:, :, start:start + height, :].contiguous(
                memory_format=torch.channels_last
            )
            logits += model(shifted) + model(shifted.flip(dims=(-1,)))
        correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    full = datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transforms.ToTensor()
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(
        train, batch_size=32, shuffle=True, pin_memory=use_cuda,
        num_workers=2 if use_cuda else 0, persistent_workers=use_cuda,
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.004, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, div_factor=10.0, cycle_momentum=False,
    )
    averaged = AveragedModel(model, avg_fn=average_snapshot, use_buffers=True)
    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images = augment(images.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
        if epoch >= EPOCHS - 3:
            averaged.update_parameters(model)
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model = averaged.module
    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()