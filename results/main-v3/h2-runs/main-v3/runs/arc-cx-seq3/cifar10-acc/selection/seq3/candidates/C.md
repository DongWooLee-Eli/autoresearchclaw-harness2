<!-- candidate C: 4,899 chars, 153 lines. COMPLETE -- nothing trimmed. Navigate with grep/offsets; evaluating a candidate means opening the part that determines whether it works.
-->
--- result.txt ---
best val_acc (maximize): 0.7844
starting code val_acc: 0.5327


--- main.py ---
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    full = torchvision.datasets.CIFAR10(
        root="@AGI_ROOT@/agi-harness2/cifar10/data",
        train=True,
        download=False,
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    images = (
        torch.from_numpy(full.data)
        .permute(0, 3, 1, 2)
        .to(device=device, dtype=torch.float32)
        .div_(255)
    )
    labels = torch.tensor(full.targets, device=device)
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device=device).view(1, 3, 1, 1)

    train_x = (images[train.indices] - mean) / std
    train_y = labels[train.indices]
    val_x = (images[val.indices] - mean) / std
    val_y = labels[val.indices]
    padded = F.pad(train_x, (4, 4, 4, 4), mode="reflect")

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    batch_size = 32
    steps = (len(train_y) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.003,
        epochs=10,
        steps_per_epoch=steps,
        pct_start=0.2,
        div_factor=10,
        final_div_factor=100,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rows = torch.arange(32, device=device)[None, :, None]
    cols = torch.arange(32, device=device)[None, None, :]

    for epoch in range(10):
        model.train()
        order = torch.randperm(len(train_y), device=device)
        for idx in order.split(batch_size):
            n = len(idx)
            offsets = torch.randint(0, 9, (n, 2), device=device)
            x = padded[
                idx[:, None, None],
                :,
                rows + offsets[:, 0, None, None],
                cols + offsets[:, 1, None, None],
            ].permute(0, 3, 1, 2)
            flip = torch.rand(n, device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            x = x.contiguous(memory_format=torch.channels_last)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(x)
                loss = F.cross_entropy(logits, train_y[idx], label_smoothing=0.05)
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
        print(f"epoch {epoch + 1} loss {loss.item():.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(val_y), 256):
            x = val_x[start : start + 256].contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = (model(x) + model(x.flip(-1))) * 0.5
            correct += (
                logits.argmax(dim=1) == val_y[start : start + len(x)]
            ).sum().item()

    print(f"val_acc: {correct / len(val_y):.4f}")

if __name__ == "__main__":
    main()

--- model.py ---
import torch.nn as nn

def block(in_channels, out_channels, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(block(channels, channels), block(channels, channels))

    def forward(self, x):
        return x + self.net(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(3, 64),
            block(64, 128, pool=True),
            Residual(128),
            block(128, 256, pool=True),
            block(256, 512, pool=True),
            Residual(512),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.net(x)