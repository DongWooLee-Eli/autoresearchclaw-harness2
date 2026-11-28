import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._layer(64, 64, 1)
        self.layer2 = self._layer(64, 128, 2)
        self.layer3 = self._layer(128, 256, 2)
        self.layer4 = self._layer(256, 512, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 10)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _layer(in_channels, out_channels, stride):
        return nn.Sequential(
            BasicBlock(in_channels, out_channels, stride),
            BasicBlock(out_channels, out_channels),
        )

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))

def augment(images):
    horizontal = torch.rand(images.size(0), device=images.device) < 0.5
    vertical = torch.rand(images.size(0), device=images.device) < 0.5
    images = torch.where(horizontal[:, None, None, None], images.flip(-1), images)
    images = torch.where(vertical[:, None, None, None], images.flip(-2), images)
    if torch.rand((), device=images.device) < 0.5:
        images = images.transpose(-1, -2)
    return images

@torch.inference_mode()
def validation_accuracy(models, loader, device, mean, std):
    for model in models:
        model.train(False)

    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        images = (images - mean) / std
        transposed = images.transpose(-1, -2)
        views = (
            images,
            images.flip(-1),
            images.flip(-2),
            images.flip((-1, -2)),
            transposed,
            transposed.flip(-1),
            transposed.flip(-2),
            transposed.flip((-1, -2)),
        )
        probabilities = None
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            for model in models:
                for view in views:
                    prediction = model(view).float().softmax(dim=1)
                    probabilities = (
                        prediction if probabilities is None
                        else probabilities + prediction
                    )

        correct += (probabilities.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return correct / total

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    x, y = torch.load(
        "@AGI_ROOT@/agi-harness2/eurosat/data/eurosat32.pt",
        map_location="cpu",
        weights_only=True,
    )
    train, val, _, _ = random_split(
        TensorDataset(x.float() / 255, y),
        [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    del x, y

    train_loader = DataLoader(
        train,
        batch_size=64,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val,
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = ResNet18().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    total_steps = 10 * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_factor(step):
        if step < warmup_steps:
            return 0.1 + 0.9 * step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    mean = torch.tensor(
        [0.485, 0.456, 0.406], device=device
    )[None, :, None, None]
    std = torch.tensor(
        [0.229, 0.224, 0.225], device=device
    )[None, :, None, None]

    snapshots = []
    for epoch in range(10):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            images = (augment(images) - mean) / std

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * labels.size(0)

        print(f"epoch {epoch + 1} train_loss {running_loss / len(train):.4f}")
        if epoch in (7, 8):
            snapshot = copy.deepcopy(model)
            snapshot.train(False)
            snapshots.append(snapshot)

    snapshots.append(model)
    val_acc = validation_accuracy(snapshots, val_loader, device, mean, std)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()