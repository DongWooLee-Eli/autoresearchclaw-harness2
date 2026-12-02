"""Train and evaluate a compact classifier on the fixed CIFAR-10 split."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32

def augment(x):
    batch, _, height, width = x.shape
    padded = F.pad(x, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    offsets = torch.randint(0, 5, (2, batch, 1, 1), device=x.device)
    rows = torch.arange(height, device=x.device).view(1, height, 1)
    cols = torch.arange(width, device=x.device).view(1, 1, width)
    flip = torch.rand(batch, 1, 1, device=x.device) < 0.5
    cols = torch.where(flip, width - 1 - cols, cols)
    images = torch.arange(batch, device=x.device).view(batch, 1, 1)
    return padded[images, rows + offsets[0], cols + offsets[1]].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), device=device, dtype=torch.long)
    for x, y in loader:
        x = (x.to(device, non_blocking=True) - 0.5) * 4.0
        y = y.to(device, non_blocking=True)
        logits = model(x) + model(x.flip(-1))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    dataset = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        dataset, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, pin_memory=use_cuda)
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.005, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.12, cycle_momentum=False,
    )
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x = (x.to(device, non_blocking=True) - 0.5) * 4.0
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(x))
            loss = F.cross_entropy(logits, y, label_smoothing=0.03)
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