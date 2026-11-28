import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms

from model import CNN

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    root = "@AGI_ROOT@/agi-harness2/cifar10/data"
    full = torchvision.datasets.CIFAR10(root=root, train=True, download=False)
    train_split, val_split, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_data = torchvision.datasets.CIFAR10(
        root=root, train=True, download=False, transform=train_tf
    )
    val_data = torchvision.datasets.CIFAR10(
        root=root, train=True, download=False, transform=val_tf
    )
    train_loader = DataLoader(
        Subset(train_data, train_split.indices),
        batch_size=128,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(val_data, val_split.indices),
        batch_size=256,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = CNN().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.15, momentum=0.9,
        weight_decay=5e-4, nesterov=True
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.15, epochs=10,
        steps_per_epoch=len(train_loader), pct_start=0.2,
        div_factor=10, final_div_factor=1000
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=1024.0, enabled=device.type == "cuda"
    )

    for epoch in range(10):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x) + model(x.flip(-1))
            correct += (logits.argmax(1) == y).sum().item()
    print(f"val_acc: {correct / len(val_loader.dataset):.4f}")

if __name__ == "__main__":
    main()