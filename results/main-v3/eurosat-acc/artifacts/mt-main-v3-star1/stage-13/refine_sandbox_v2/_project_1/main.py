import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from model import CNN

def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.0001
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.001, epochs=10,
        steps_per_epoch=len(train_loader), pct_start=0.2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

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
            images = (images - 0.5) / 0.5

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            images = (images.to(device, non_blocking=True) - 0.5) / 0.5
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = sum(
                    model(torch.rot90(view, k, (-2, -1)))
                    for view in (images, images.flip(-1))
                    for k in range(4)
                )
            correct += (logits.argmax(1) == labels).sum().item()

    print(f"val_acc: {correct / len(val):.4f}")

if __name__ == "__main__":
    main()