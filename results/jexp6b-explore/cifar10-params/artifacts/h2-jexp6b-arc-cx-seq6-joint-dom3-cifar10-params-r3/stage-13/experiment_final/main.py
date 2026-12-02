"""Train a compact CIFAR-10 classifier and report its validation score."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(x):
    batch, _, height, width = x.shape
    padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
    offsets = torch.randint(5, (2, batch, 1), device=x.device)
    flip = torch.rand(batch, 1, device=x.device) < 0.5
    rows = offsets[0] + torch.arange(height, device=x.device)
    cols = torch.arange(width, device=x.device)
    cols = offsets[1] + torch.where(flip, width - 1 - cols, cols)
    images = torch.arange(batch, device=x.device)
    return padded.permute(0, 2, 3, 1)[
        images[:, None, None], rows[:, :, None], cols[:, None, :]
    ].permute(0, 3, 1, 2)

def normalize(x):
    return (x - 0.5) * 4.0

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for x, y in loader:
        logits = model(normalize(x.to(device)))
        correct += (logits.argmax(dim=1) == y.to(device)).sum().item()
    return correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(train, batch_size=32, shuffle=True)
    val_loader = DataLoader(val, batch_size=256)

    model = CNN().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    penultimate_params = list(model.penultimate_block.parameters())
    penultimate_ids = {id(parameter) for parameter in penultimate_params}
    other_params = [
        parameter for parameter in model.parameters()
        if id(parameter) not in penultimate_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params},
            {"params": penultimate_params, "lr": 0.008},
        ],
        lr=0.006,
        weight_decay=0.01,
    )
    steps_per_epoch = len(train_loader)
    total_steps = EPOCHS * steps_per_epoch

    def lr_scale(step):
        if step < steps_per_epoch:
            return 0.2 + 0.8 * step / steps_per_epoch
        progress = (step - steps_per_epoch) / (total_steps - 1 - steps_per_epoch)
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    model.train()
    for epoch in range(EPOCHS):
        loss_sum = torch.zeros((), device=device)
        for x, y in train_loader:
            x = normalize(augment(x.to(device))).contiguous(memory_format=torch.channels_last)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * y.numel()
        print(f"epoch {epoch} train_loss {loss_sum.item() / len(train):.4f}")

    model.fold_batch_norm()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()