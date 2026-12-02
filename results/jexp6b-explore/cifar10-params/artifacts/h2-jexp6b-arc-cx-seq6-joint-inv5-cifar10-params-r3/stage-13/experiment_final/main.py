"""Train on the fixed CIFAR-10 subset and report the validation score."""
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(x):
    batch_size, _, height, width = x.shape
    padding = 3
    padded = F.pad(x, (padding,) * 4, mode="reflect").permute(0, 2, 3, 1)
    offsets = torch.randint(2 * padding + 1, (2, batch_size, 1, 1), device=x.device)
    rows = torch.arange(height, device=x.device)[None, :, None] + offsets[0]
    columns = torch.arange(width, device=x.device)[None, None, :]
    flip = torch.rand(batch_size, 1, 1, device=x.device) < 0.5
    columns = torch.where(flip, width - 1 - columns, columns) + offsets[1]
    images = torch.arange(batch_size, device=x.device)[:, None, None]
    return padded[images, rows, columns].permute(0, 3, 1, 2)

@torch.no_grad()
def accuracy(model, loader, device, translated_views=False):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for x, y in loader:
        x = (x.to(device, non_blocking=True) - 0.5) * 4
        y = y.to(device, non_blocking=True)
        logits = model(x) + model(x.flip((-1,)))
        if translated_views:
            height, width = x.shape[-2:]
            padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
            # Balance the centered pair against the mean of four shifted pairs.
            logits = logits * 4
            for top, left in ((0, 0), (0, 2), (2, 0), (2, 2)):
                view = padded[:, :, top:top + height, left:left + width]
                logits += model(view) + model(view.flip((-1,)))
        correct += (logits.argmax(1) == y).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, pin_memory=use_cuda)
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.004, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x = augment(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model((x - 0.5) * 4)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            schedule.step()
        final_epoch = epoch == EPOCHS - 1
        if final_epoch:
            model.fold_batch_norm()
        val_acc = accuracy(model, val_loader, device, translated_views=final_epoch)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()