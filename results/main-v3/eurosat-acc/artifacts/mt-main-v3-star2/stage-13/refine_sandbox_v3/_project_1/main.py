import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.models import resnet18

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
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
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.001, epochs=10,
        steps_per_epoch=len(train_loader), pct_start=0.15,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    mean = torch.tensor([0.344, 0.380, 0.408], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.203, 0.136, 0.115], device=device).view(1, 3, 1, 1)

    for epoch in range(10):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()

            if torch.rand(()) < 0.5:
                images = images.flip(-1)
            if torch.rand(()) < 0.5:
                images = images.flip(-2)
            images = torch.rot90(images, int(torch.randint(4, ()).item()), (-2, -1))
            images = (images - mean) / std

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        print(f"epoch {epoch + 1} loss {loss.item():.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            images = (images.to(device, non_blocking=True) - mean) / std
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = torch.zeros((images.size(0), 10), device=device)
                for k in range(4):
                    rotated = torch.rot90(images, k, (-2, -1))
                    logits += model(rotated).float()
                    logits += model(rotated.flip(-1)).float()
            correct += (logits.argmax(1) == labels).sum().item()

    print(f"val_acc: {correct / len(val):.4f}")

if __name__ == "__main__":
    main()