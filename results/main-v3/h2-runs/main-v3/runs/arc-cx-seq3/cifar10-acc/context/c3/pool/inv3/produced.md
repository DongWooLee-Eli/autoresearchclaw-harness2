--- result.txt ---
best val_acc (maximize): 0.796
starting code val_acc: 0.5335


--- main.py ---
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split
from torchvision import transforms

from model import CNN

def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    full = torchvision.datasets.CIFAR10(
        root='@AGI_ROOT@/agi-harness2/cifar10/data',
        train=True,
        download=False,
        transform=transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )

    images = torch.from_numpy(full.data).permute(0, 3, 1, 2)
    labels = torch.tensor(full.targets, dtype=torch.long)
    train_x = images[train.indices].to(device=device, dtype=torch.float32).div_(255)
    train_y = labels[train.indices].to(device)
    val_x = images[val.indices].to(device=device, dtype=torch.float32).div_(255)
    val_y = labels[val.indices].to(device)

    mu = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    sigma = torch.tensor(std, device=device).view(1, 3, 1, 1)
    train_x = (train_x - mu) / sigma
    val_x = (val_x - mu) / sigma
    padded = F.pad(train_x, (4, 4, 4, 4), mode='reflect')

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    batch_size = 32
    steps = math.ceil(len(train_y) / batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.002,
        epochs=10,
        steps_per_epoch=steps,
        pct_start=0.2,
        div_factor=10,
        final_div_factor=100,
    )
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp, init_scale=1024.0)

    for epoch in range(10):
        model.train()
        order = torch.randperm(len(train_y), device=device)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            n = len(idx)
            offsets = torch.randint(0, 9, (n, 2), device=device)
            rows = offsets[:, 0, None, None] + torch.arange(32, device=device)[None, :, None]
            cols = offsets[:, 1, None, None] + torch.arange(32, device=device)[None, None, :]
            x = padded[idx[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
            x = torch.where(
                torch.rand(n, device=device)[:, None, None, None] < 0.5,
                x.flip(-1),
                x,
            )
            y = train_y[idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
        print(f'epoch {epoch + 1} loss {loss.item():.4f}', flush=True)

    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(val_y), 256):
            x = val_x[start:start + 256]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x) + model(x.flip(-1))
            correct += (logits.argmax(dim=1) == val_y[start:start + 256]).sum().item()
    print(f'val_acc: {correct / len(val_y):.4f}')

if __name__ == '__main__':
    main()

--- model.py ---
from torch import nn

def conv_bn(in_channels, out_channels, pool=False):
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
        self.block = nn.Sequential(
            conv_bn(channels, channels),
            conv_bn(channels, channels),
        )

    def forward(self, x):
        return x + self.block(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 64),
            conv_bn(64, 128, pool=True),
            Residual(128),
            conv_bn(128, 256, pool=True),
            conv_bn(256, 512, pool=True),
            Residual(512),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(512, 10)

    def forward(self, x):
        return self.classifier(self.features(x))