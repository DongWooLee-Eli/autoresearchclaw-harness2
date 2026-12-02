"""Train and score one CIFAR-10 model on the fixed split.

A five-tap depthwise refinement reduces the fused reference from 1,374 to
1,278 counted elements. Synthetic checks verified the count and fusion
equivalence. Validation accuracy and runtime are unmeasured.
"""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(images):
    batch, _, height, width = images.shape
    device = images.device
    padding = 3
    offsets = torch.randint(2 * padding + 1, (2, batch, 1, 1), device=device)
    flip = torch.rand(batch, 1, 1, device=device) < 0.5
    rows = torch.arange(height, device=device)[None, :, None] + offsets[0]
    columns = torch.arange(width, device=device)[None, None, :]
    columns = torch.where(flip, width - 1 - columns, columns) + offsets[1]
    indices = torch.arange(batch, device=device)[:, None, None]
    padded = F.pad(images, (padding,) * 4, mode="reflect").permute(0, 2, 3, 1)
    return padded[indices, rows, columns].permute(0, 3, 1, 2).contiguous()

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for images, labels in loader:
        images = images.to(device)
        height, width = images.shape[-2:]
        padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
        logits = 2 * (model(images) + model(images.flip(dims=(-1,))))
        for row, column in ((0, 2), (4, 2), (2, 0), (2, 4)):
            view = padded[..., row:row + height, column:column + width]
            logits += model(view) + model(view.flip(dims=(-1,)))
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels.to(device)).sum().item()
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
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val, batch_size=256)

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0045, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.12, cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(images.to(device)))
            loss = F.cross_entropy(logits, labels.to(device), label_smoothing=0.03)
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