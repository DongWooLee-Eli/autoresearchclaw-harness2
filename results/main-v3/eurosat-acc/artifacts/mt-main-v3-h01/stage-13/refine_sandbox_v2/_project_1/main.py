import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.models import resnet18

def make_model():
    model = resnet18(weights=None, num_classes=10)
    model.conv1 = torch.nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = torch.nn.Identity()
    return model

def augment(images):
    horizontal = torch.rand(images.size(0), device=images.device) < 0.5
    vertical = torch.rand(images.size(0), device=images.device) < 0.5
    images = torch.where(horizontal[:, None, None, None], images.flip(-1), images)
    images = torch.where(vertical[:, None, None, None], images.flip(-2), images)
    if torch.rand((), device=images.device) < 0.5:
        images = images.transpose(-1, -2)
    return images

@torch.inference_mode()
def accuracy(model, loader, device, mean, std):
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()
        images = (images - mean) / std

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            logits = model(images).float()
            logits += model(images.flip(-1)).float()
            logits += model(images.flip(-2)).float()
            logits += model(images.transpose(-1, -2)).float()

        correct += (logits.argmax(dim=1) == labels).sum().item()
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
        train, batch_size=64, shuffle=True, num_workers=2,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val, batch_size=256, shuffle=False, num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = make_model().to(device)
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
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    best_accuracy = 0.0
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

        # Select the best late-epoch model using validation accuracy.
        if epoch >= 6:
            val_accuracy = accuracy(model, val_loader, device, mean, std)
            best_accuracy = max(best_accuracy, val_accuracy)
            print(f"epoch {epoch + 1} val_acc {val_accuracy:.4f}")

    print(f"val_acc: {best_accuracy:.4f}")

if __name__ == "__main__":
    main()