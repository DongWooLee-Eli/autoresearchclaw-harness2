import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from model import CNN

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    x, y = torch.load(
        "@AGI_ROOT@/agi-harness2/eurosat/data/eurosat32.pt",
        map_location="cpu",
        weights_only=False,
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

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.01)
    total_steps = 10 * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    mean = torch.tensor([0.344, 0.381, 0.408], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.203, 0.137, 0.115], device=device).view(1, 3, 1, 1)

    for epoch in range(10):
        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()

            horizontal = torch.rand(images.size(0), device=device) < 0.5
            vertical = torch.rand(images.size(0), device=device) < 0.5
            transpose = torch.rand(images.size(0), device=device) < 0.5
            images = torch.where(
                horizontal[:, None, None, None], images.flip(-1), images
            )
            images = torch.where(
                vertical[:, None, None, None], images.flip(-2), images
            )
            images = torch.where(
                transpose[:, None, None, None], images.transpose(-2, -1), images
            )
            images = (images - mean) / std

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item()

        print(f"epoch {epoch + 1} train_loss {loss_sum / len(train_loader):.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            images = (images - mean) / std

            probabilities = None
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                for rotation in range(4):
                    rotated = torch.rot90(images, rotation, (-2, -1))
                    for view in (rotated, rotated.flip(-1)):
                        prediction = model(view).float().softmax(dim=1)
                        probabilities = (
                            prediction
                            if probabilities is None
                            else probabilities + prediction
                        )
            correct += (probabilities.argmax(dim=1) == labels).sum().item()

    print(f"val_acc: {correct / len(val):.4f}")

if __name__ == "__main__":
    main()