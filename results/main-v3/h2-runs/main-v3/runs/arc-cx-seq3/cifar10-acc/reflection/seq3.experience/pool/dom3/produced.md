--- result.txt ---
best val_acc (maximize): 0.6862
starting code val_acc: 0.5303


--- main.py ---
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms

from model import CNN

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    root = "@AGI_ROOT@/agi-harness2/cifar10/data"
    full = torchvision.datasets.CIFAR10(root=root, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_data = torchvision.datasets.CIFAR10(
        root=root, train=True, download=False,
        transform=transforms.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),
    )
    val_data = torchvision.datasets.CIFAR10(
        root=root, train=True, download=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]),
    )
    train_loader = DataLoader(
        Subset(train_data, train.indices), batch_size=64, shuffle=True,
        num_workers=2, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(val_data, val.indices), batch_size=256,
        num_workers=2, pin_memory=device.type == "cuda",
    )

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.001, epochs=10,
        steps_per_epoch=len(train_loader), pct_start=0.1,
    )

    for epoch in range(10):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x) + model(x.flip(-1))
            correct += (logits.argmax(1) == y).sum().item()
    print(f"val_acc: {correct / len(val_loader.dataset):.4f}")

if __name__ == "__main__":
    main()

--- model.py ---
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride, 1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            Block(48, 48),
            Block(48, 48),
            Block(48, 96, 2),
            Block(96, 96),
            Block(96, 192, 2),
            Block(192, 192),
            Block(192, 384, 2),
            Block(384, 384),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(384, 10)

    def forward(self, x):
        return self.fc(self.features(x))