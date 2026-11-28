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

    images = torch.from_numpy(full.data).permute(0, 3, 1, 2).to(
        device=device, dtype=torch.float32
    ).div_(255.0)
    labels = torch.tensor(full.targets, device=device, dtype=torch.long)
    mean = torch.tensor(
        (0.4914, 0.4822, 0.4465), device=device
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        (0.2470, 0.2435, 0.2616), device=device
    ).view(1, 3, 1, 1)
    images = (images - mean) / std

    train_idx = torch.tensor(train.indices, device=device)
    val_idx = torch.tensor(val.indices, device=device)
    train_images = images[train_idx]
    train_labels = labels[train_idx]
    val_images = images[val_idx]
    val_labels = labels[val_idx]
    del images, labels

    padded = F.pad(train_images, (4, 4, 4, 4), mode="reflect")
    del train_images
    row = torch.arange(32, device=device).view(1, 32, 1)
    col = torch.arange(32, device=device).view(1, 1, 32)

    model = CNN().to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    batch_size = 128
    epochs = 10
    steps_per_epoch = (len(train_idx) + batch_size - 1) // batch_size
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.003,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.2,
        div_factor=10,
        final_div_factor=100,
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=1024.0, enabled=device.type == "cuda"
    )

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_idx), device=device)
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            n = len(idx)
            offsets_y = torch.randint(0, 9, (n, 1, 1), device=device)
            offsets_x = torch.randint(0, 9, (n, 1, 1), device=device)
            x = padded[idx[:, None, None], :, row + offsets_y, col + offsets_x]
            x = x.permute(0, 3, 1, 2)
            flip = torch.rand(n, device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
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
            # A decreased scale means nonfinite gradients caused the optimizer
            # step to be skipped, so the scheduler must also stay put.
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            loss_sum += loss.detach().item() * n

        print(f"epoch {epoch + 1}: train_loss {loss_sum / len(train_idx):.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(val_idx), 256):
            x = val_images[start:start + 256]
            y = val_labels[start:start + 256]
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                logits = model(x) + model(x.flip(-1))
            correct += (logits.argmax(dim=1) == y).sum().item()

    val_acc = correct / len(val_idx)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()