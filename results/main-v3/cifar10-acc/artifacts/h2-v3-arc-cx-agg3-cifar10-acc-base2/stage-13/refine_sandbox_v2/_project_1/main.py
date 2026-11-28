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
        full,
        [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )

    # Only materialize the selected training and validation images.
    train_images = torch.from_numpy(full.data[train.indices]).permute(0, 3, 1, 2)
    val_images = torch.from_numpy(full.data[val.indices]).permute(0, 3, 1, 2)
    targets = torch.tensor(full.targets, dtype=torch.long)
    train_labels = targets[train.indices].to(device)
    val_labels = targets[val.indices].to(device)

    mean = torch.tensor(
        (0.4914, 0.4822, 0.4465), device=device
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        (0.2470, 0.2435, 0.2616), device=device
    ).view(1, 3, 1, 1)
    train_images = (train_images.to(device, dtype=torch.float32) / 255.0 - mean) / std
    val_images = (val_images.to(device, dtype=torch.float32) / 255.0 - mean) / std
    padded = F.pad(train_images, (4, 4, 4, 4), mode="reflect")
    del train_images

    row = torch.arange(32, device=device).view(1, 32, 1)
    col = torch.arange(32, device=device).view(1, 1, 32)

    model = CNN().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    batch_size = 64
    epochs = 10
    steps_per_epoch = (len(train) + batch_size - 1) // batch_size
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.002,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
        div_factor=10,
        final_div_factor=100,
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=1024.0, enabled=device.type == "cuda"
    )

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train), device=device)
        loss_sum = 0.0
        for start in range(0, len(train), batch_size):
            idx = order[start:start + batch_size]
            n = len(idx)
            offsets_y = torch.randint(0, 9, (n, 1, 1), device=device)
            offsets_x = torch.randint(0, 9, (n, 1, 1), device=device)
            x = padded[idx[:, None, None], :, row + offsets_y, col + offsets_x]
            x = x.permute(0, 3, 1, 2)
            flip = torch.rand(n, device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)

            # Small random erased patches regularize training on the subset.
            center_y = torch.randint(0, 32, (n, 1, 1), device=device)
            center_x = torch.randint(0, 32, (n, 1, 1), device=device)
            erase = (
                (row >= center_y - 4)
                & (row < center_y + 4)
                & (col >= center_x - 4)
                & (col < center_x + 4)
            )
            apply_erase = torch.rand(n, 1, 1, device=device) < 0.5
            x = x.masked_fill((erase & apply_erase)[:, None], 0.0)
            y = train_labels[idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.05)

            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            loss_sum += loss.detach().item() * n

        print(f"epoch {epoch + 1}: train_loss {loss_sum / len(train):.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(val), 256):
            x = val_images[start:start + 256]
            y = val_labels[start:start + 256]
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum().item()

    val_acc = correct / len(val)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()