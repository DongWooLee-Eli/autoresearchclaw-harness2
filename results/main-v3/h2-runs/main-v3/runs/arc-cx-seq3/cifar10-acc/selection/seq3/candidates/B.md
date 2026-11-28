<!-- candidate B: 5,215 chars, 149 lines. COMPLETE -- nothing trimmed. Navigate with grep/offsets; evaluating a candidate means opening the part that determines whether it works.
-->
--- result.txt ---
best val_acc (maximize): 0.7765
starting code val_acc: 0.5335


--- main.py ---
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

def main():
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    full = torchvision.datasets.CIFAR10(
        root="@AGI_ROOT@/agi-harness2/cifar10/data",
        train=True,
        download=False,
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )

    def load_partition(indices):
        images = torch.from_numpy(full.data[indices].copy()).permute(0, 3, 1, 2)
        labels = torch.tensor(np.asarray(full.targets)[indices], dtype=torch.long)
        return images.to(device), labels.to(device)

    train_x, train_y = load_partition(train.indices)
    val_x, val_y = load_partition(val.indices)
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device=device).view(1, 3, 1, 1)

    def normalize(x):
        return (x.float().div(255.0) - mean) / std

    def augment(x):
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        n = x.size(0)
        rows = torch.randint(0, 9, (n, 1, 1), device=device)
        cols = torch.randint(0, 9, (n, 1, 1), device=device)
        grid_y = rows + torch.arange(32, device=device).view(1, 32, 1)
        grid_x = cols + torch.arange(32, device=device).view(1, 1, 32)
        x = x.permute(0, 2, 3, 1)[
            torch.arange(n, device=device).view(n, 1, 1), grid_y, grid_x
        ].permute(0, 3, 1, 2)
        flip = torch.rand(n, device=device) < 0.5
        return torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    batch_size = 128
    epochs = 10
    steps_per_epoch = (len(train_y) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, epochs=epochs,
        steps_per_epoch=steps_per_epoch, pct_start=0.2,
        div_factor=10.0, final_div_factor=100.0,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_y), device=device)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            x = normalize(augment(train_x[idx]))
            y = train_y[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # An overflow causes GradScaler to skip the optimizer update and
            # reduce its scale. Advance the schedule only after an update.
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(val_y), 256):
            x = normalize(val_x[start:start + 256])
            y = val_y[start:start + 256]
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum().item()
    val_acc = correct / len(val_y)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()

--- model.py ---
import torch.nn as nn

def conv_block(in_channels, out_channels, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(channels, channels),
            conv_block(channels, channels),
        )

    def forward(self, x):
        return x + self.net(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 64),
            conv_block(64, 128, pool=True),
            Residual(128),
            conv_block(128, 256, pool=True),
            conv_block(256, 512, pool=True),
            Residual(512),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(512, 10)

    def forward(self, x):
        return self.classifier(self.features(x))