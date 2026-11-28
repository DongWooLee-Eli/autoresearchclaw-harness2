import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.models import resnet18

def main():
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    x, y = torch.load(
        "@AGI_ROOT@/agi-harness2/eurosat/data/eurosat32.pt",
        map_location="cpu",
    )
    train, val, _, _ = random_split(
        TensorDataset(x.float() / 255, y),
        [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(
        train, batch_size=128, shuffle=True, num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val, batch_size=256, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = resnet18(weights=None, num_classes=10)
    model.conv1 = torch.nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = torch.nn.Identity()
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    total_steps = 10 * len(train_loader)
    warmup = len(train_loader)

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (
            1 + math.cos(
                math.pi * (step - warmup) / max(1, total_steps - warmup)
            )
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    mean = torch.tensor([0.344, 0.380, 0.408], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.203, 0.136, 0.115], device=device).view(1, 3, 1, 1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for epoch in range(10):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()

            shape = (images.size(0), 1, 1, 1)
            images = torch.where(
                (torch.rand(images.size(0), device=device) < 0.5).view(shape),
                images.flip(-1), images,
            )
            images = torch.where(
                (torch.rand(images.size(0), device=device) < 0.5).view(shape),
                images.flip(-2), images,
            )
            images = torch.where(
                (torch.rand(images.size(0), device=device) < 0.5).view(shape),
                images.transpose(-1, -2), images,
            )
            images = (images - mean) / std

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            images = (images.to(device, non_blocking=True) - mean) / std
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = torch.zeros((images.size(0), 10), device=device)
                for transpose in (False, True):
                    oriented = images.transpose(-1, -2) if transpose else images
                    for flip_h in (False, True):
                        for flip_v in (False, True):
                            augmented = oriented
                            if flip_h:
                                augmented = augmented.flip(-1)
                            if flip_v:
                                augmented = augmented.flip(-2)
                            logits += model(augmented).float()
            correct += (logits.argmax(dim=1) == labels).sum().item()

    print(f"val_acc: {correct / len(val):.4f}")

if __name__ == "__main__":
    main()