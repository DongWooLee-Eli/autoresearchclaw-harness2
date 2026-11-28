--- result.txt ---
best params (minimize): 6948.0
starting code params: 60362.0


--- main.py ---
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

full = torchvision.datasets.CIFAR10(
    root="@AGI_ROOT@/agi-harness2/cifar10/data",
    train=True,
    download=False,
    transform=torchvision.transforms.ToTensor(),
)
train, val, _ = random_split(
    full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
)
train_loader = DataLoader(
    train, batch_size=64, shuffle=True, num_workers=2, pin_memory=device == "cuda"
)
val_loader = DataLoader(
    val, batch_size=256, shuffle=False, num_workers=2, pin_memory=device == "cuda"
)

model = CNN().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

@torch.no_grad()
def accuracy():
    model.eval()
    correct = 0
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(val)

for epoch in range(EPOCHS):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        flip = torch.rand(x.size(0), device=device) < 0.5
        x[flip] = x[flip].flip(-1)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    scheduler.step()
    val_acc = accuracy()
    print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

n_params = sum(t.numel() for t in model.parameters()) + sum(
    t.numel() for t in model.buffers()
)
print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
print(f"val_acc: {val_acc:.4f}")
print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

--- model.py ---
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, 10),
        )

    def forward(self, x):
        return self.net(x)