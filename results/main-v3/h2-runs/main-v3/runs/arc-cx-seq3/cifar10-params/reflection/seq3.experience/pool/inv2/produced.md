--- result.txt ---
best params (minimize): 6405.0
starting code params: 60362.0


--- main.py ---
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.247, 0.243, 0.261),
    ),
])
full = torchvision.datasets.CIFAR10(
    root="@AGI_ROOT@/agi-harness2/cifar10/data",
    train=True,
    download=False,
    transform=transform,
)
train, val, _ = random_split(
    full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
)
train_loader = DataLoader(
    train, batch_size=64, shuffle=True, num_workers=2, pin_memory=True
)
val_loader = DataLoader(
    val, batch_size=256, num_workers=2, pin_memory=True
)

model = CNN().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    opt, max_lr=0.003, epochs=10, steps_per_epoch=len(train_loader)
)

for epoch in range(10):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        top = torch.randint(0, 9, (1,)).item()
        left = torch.randint(0, 9, (1,)).item()
        x = x[:, :, top:top + 32, left:left + 32]
        flip = torch.rand(x.size(0), device=device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)

        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        scheduler.step()
    print(f"epoch {epoch} train_loss {loss.item():.4f}")

model.eval()
correct = 0
with torch.no_grad():
    for x, y in val_loader:
        correct += (model(x.to(device)).argmax(1) == y.to(device)).sum().item()

val_acc = correct / len(val)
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
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 10),
        )

    def forward(self, x):
        return self.net(x)