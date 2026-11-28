import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

def main():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.benchmark = True
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    full = torchvision.datasets.CIFAR10(
        root="@AGI_ROOT@/agi-harness2/cifar10/data",
        train=True,
        download=False,
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )

    images = torch.from_numpy(full.data).permute(0, 3, 1, 2).float().div_(255)
    labels = torch.tensor(full.targets, dtype=torch.long)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    images = (images - mean) / std
    train_x = images[train.indices].to(device)
    train_y = labels[train.indices].to(device)
    val_x = images[val.indices]
    val_y = labels[val.indices]

    model = CNN().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    batch_size = 32
    epochs = 10
    steps_per_epoch = math.ceil(len(train_x) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.001,
        total_steps=epochs * steps_per_epoch,
        pct_start=0.15,
        div_factor=10,
        final_div_factor=100,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda", init_scale=1024.0
    )

    padded = F.pad(train_x, (4, 4, 4, 4), mode="reflect")
    rows = torch.arange(32, device=device)[None, :, None]
    cols = torch.arange(32, device=device)[None, None, :]

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(len(train_x), device=device)
        loss_sum = 0.0
        for start in range(0, len(train_x), batch_size):
            indices = permutation[start:start + batch_size]
            n = len(indices)
            offsets_y = torch.randint(0, 9, (n, 1, 1), device=device)
            offsets_x = torch.randint(0, 9, (n, 1, 1), device=device)
            x = padded[indices[:, None, None], :, rows + offsets_y, cols + offsets_x]
            x = x.permute(0, 3, 1, 2).contiguous()
            flip = torch.rand(n, device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)

            # Apply a small random cutout to half the images.
            cut_y = torch.randint(0, 32, (n, 1, 1), device=device)
            cut_x = torch.randint(0, 32, (n, 1, 1), device=device)
            cut = (
                ((rows - cut_y).abs() < 4)
                & ((cols - cut_x).abs() < 4)
                & (torch.rand(n, 1, 1, device=device) < 0.5)
            )
            x = x.masked_fill(cut[:, None], 0.0)
            y = train_y[indices]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            loss_sum += loss.detach().item() * n

        print(f"epoch {epoch + 1} train_loss {loss_sum / len(train_x):.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(val_x), 256):
            x = val_x[start:start + 256].to(device)
            y = val_y[start:start + 256].to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum().item()

    val_acc = correct / len(val_x)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()