--- result.txt ---
best val_acc (maximize): 0.7785
starting code val_acc: 0.5323


--- main.py ---
"""Train a CIFAR-10 classifier and report validation accuracy."""
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

def main():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    full = torchvision.datasets.CIFAR10(
        root="@AGI_ROOT@/agi-harness2/cifar10/data",
        train=True,
        download=False,
    )
    train_split, val_split, _ = random_split(
        full, [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )

    train_transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std),
    ])
    val_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean, std),
    ])

    class TransformedSubset(torch.utils.data.Dataset):
        def __init__(self, dataset, indices, transform):
            self.dataset = dataset
            self.indices = indices
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            image, label = self.dataset[self.indices[index]]
            return self.transform(image), label

    train_data = TransformedSubset(full, train_split.indices, train_transform)
    val_data = TransformedSubset(full, val_split.indices, val_transform)
    train_loader = DataLoader(
        train_data, batch_size=64, shuffle=True, num_workers=4,
        pin_memory=device.type == "cuda",
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_data, batch_size=256, shuffle=False, num_workers=4,
        pin_memory=device.type == "cuda",
    )

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.002, epochs=10, steps_per_epoch=len(train_loader),
        pct_start=0.2,
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=1024.0, enabled=device.type == "cuda"
    )

    for epoch in range(10):
        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            loss_sum += loss.item() * labels.size(0)
        print(f"epoch {epoch + 1} train_loss {loss_sum / len(train_data):.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images) + model(images.flip(-1))
            correct += (logits.argmax(dim=1) == labels).sum().item()

    val_acc = correct / len(val_data)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()

--- model.py ---
"""A compact residual convolutional network for CIFAR-10."""
import torch.nn as nn

def conv_block(in_channels, out_channels, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            conv_block(channels, channels),
            conv_block(channels, channels),
        )

    def forward(self, x):
        return x + self.layers(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 64),
            conv_block(64, 128, pool=True),
            ResidualBlock(128),
            conv_block(128, 256, pool=True),
            conv_block(256, 512, pool=True),
            ResidualBlock(512),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(512, 10)

    def forward(self, x):
        return self.classifier(self.features(x))