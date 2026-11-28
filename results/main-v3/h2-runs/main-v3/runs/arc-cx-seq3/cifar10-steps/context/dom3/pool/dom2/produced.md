--- result.txt ---
best steps (minimize): 170.0
starting code steps: 370.0


--- main.py ---
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Subset, random_split

from model import CNN

def main():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    root = "@AGI_ROOT@/agi-harness2/cifar10/data"
    full = torchvision.datasets.CIFAR10(root=root, train=True, download=False)
    train_split, val_split, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std),
    ])
    val_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std),
    ])

    train_data = torchvision.datasets.CIFAR10(
        root=root, train=True, download=False, transform=train_transform
    )
    full.transform = val_transform
    train_loader = DataLoader(
        Subset(train_data, train_split.indices),
        batch_size=64,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_split, batch_size=512, shuffle=False, num_workers=2, pin_memory=True
    )

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

    @torch.no_grad()
    def accuracy():
        model.eval()
        correct = 0
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            correct += (model(x).argmax(dim=1) == y).sum().item()
        model.train()
        return correct / len(val_split)

    steps, reached, val_acc = 0, None, 0.0
    for epoch in range(10):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1

            if steps >= 80 and steps % 10 == 0:
                val_acc = accuracy()
                if val_acc >= 0.50:
                    reached = steps
                    break
        if reached is not None:
            break

    if reached is None:
        val_acc = accuracy()
        if val_acc >= 0.50:
            reached = steps

    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()

--- model.py ---
import torch.nn as nn

def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            block(3, 64),
            block(64, 128),
            block(128, 256),
        )
        self.classifier = nn.Linear(256, 10)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.mean(dim=(2, 3)))