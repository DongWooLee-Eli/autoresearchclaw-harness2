import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from model import CNN

DATA_ROOT = "@AGI_ROOT@/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

class TransformSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        return self.transform(image), label

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False
    )
    train_split, val_split, _ = random_split(
        full, [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_data = TransformSubset(full, train_split.indices, train_transform)
    val_data = TransformSubset(full, val_split.indices, val_transform)
    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_data, batch_size=256, shuffle=False,
        num_workers=2, pin_memory=device.type == "cuda",
    )

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0015, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0015, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.15,
        div_factor=10.0, final_div_factor=100.0,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * labels.size(0)
        print(f"epoch {epoch + 1} train_loss {total_loss / len(train_data):.4f}")

    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(images) + model(images.flip(-1))
            correct += (logits.argmax(dim=1) == labels).sum().item()

    val_acc = correct / len(val_data)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()