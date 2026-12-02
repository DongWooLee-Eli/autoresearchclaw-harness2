import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN, FlipAverage

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def augment(images):
    batch_size, _, height, width = images.shape
    device = images.device
    padding = 3

    padded = F.pad(images, (padding,) * 4, mode="reflect")
    top = torch.randint(2 * padding + 1, (batch_size, 1, 1), device=device)
    left = torch.randint(2 * padding + 1, (batch_size, 1, 1), device=device)
    flip = torch.rand((batch_size, 1, 1), device=device) < 0.5

    rows = top + torch.arange(height, device=device).view(1, height, 1)
    columns = torch.arange(width, device=device).view(1, 1, width)
    columns = left + torch.where(flip, width - 1 - columns, columns)
    batch = torch.arange(batch_size, device=device).view(batch_size, 1, 1)

    cropped = padded.permute(0, 2, 3, 1)[batch, rows, columns]
    return cropped.permute(0, 3, 1, 2).contiguous()

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        labels = labels.to(device, non_blocking=True)
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    full = torchvision.datasets.CIFAR10(
        root=ROOT,
        train=True,
        download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(
        train, batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin_memory
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=pin_memory)

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.004,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
        cycle_momentum=False,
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

        predictor = model
        if epoch == EPOCHS - 1:
            model.prepare_for_inference()
            predictor = FlipAverage(model)

        val_acc = accuracy(predictor, val_loader, device)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    n_params = sum(t.numel() for t in predictor.parameters()) + sum(
        t.numel() for t in predictor.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()