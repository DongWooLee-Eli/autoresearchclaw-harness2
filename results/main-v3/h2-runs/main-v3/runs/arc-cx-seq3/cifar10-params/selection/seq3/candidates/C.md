<!-- candidate C: 3,867 chars, 110 lines. COMPLETE -- nothing trimmed. Navigate with grep/offsets; evaluating a candidate means opening the part that determines whether it works.
-->
--- result.txt ---
best params (minimize): 8967.0
starting code params: 60362.0


--- main.py ---
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = torchvision.datasets.CIFAR10(
        root="@AGI_ROOT@/agi-harness2/cifar10/data",
        train=True,
        download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(
        train, batch_size=128, shuffle=True, num_workers=2,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val, batch_size=256, num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = CNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=10, steps_per_epoch=len(train_loader),
        pct_start=0.2,
    )
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device)[None, :, None, None]
    std = torch.tensor([0.247, 0.243, 0.261], device=device)[None, :, None, None]

    for epoch in range(10):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            offsets = torch.randint(0, 9, (x.size(0), 2), device=device)
            rows = offsets[:, 0, None] + torch.arange(32, device=device)[None, :]
            cols = offsets[:, 1, None] + torch.arange(32, device=device)[None, :]
            x = x[
                torch.arange(x.size(0), device=device)[:, None, None],
                :, rows[:, :, None], cols[:, None, :],
            ].permute(0, 3, 1, 2)
            flip = torch.rand(x.size(0), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)

            logits = model((x - mean) / std)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            correct += (model((x - mean) / std).argmax(1) == y).sum().item()

    val_acc = correct / len(val)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()

--- model.py ---
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8), nn.ReLU(inplace=True),
            nn.Conv2d(8, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AvgPool2d(2), nn.Flatten(), nn.Linear(24 * 2 * 2, 10),
        )

    def forward(self, x):
        return self.net(x)