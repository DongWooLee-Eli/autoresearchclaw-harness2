import random

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, random_split

from model import CNN

SEED = 0
EPOCHS = 10
BATCH_SIZE = 64
DATA_ROOT = "@AGI_ROOT@/agi-harness2/cifar10/data"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True

full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
train_subset, val_subset, _ = random_split(
    full, [5000, 10000, 35000],
    generator=torch.Generator().manual_seed(0),
)

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)
train_transform = torchvision.transforms.Compose([
    torchvision.transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean, std),
])
val_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean, std),
])

class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.transform(image), label

def main():
    train_loader = DataLoader(
        TransformedSubset(train_subset, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=device.type == "cuda",
        persistent_workers=True,
    )
    val_loader = DataLoader(
        TransformedSubset(val_subset, val_transform),
        batch_size=256,
        shuffle=False,
        num_workers=4,
        pin_memory=device.type == "cuda",
    )

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.001,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=100.0,
    )

    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bfloat16,
            ):
                logits = model(images)
                loss = F.cross_entropy(
                    logits.float(), labels, label_smoothing=0.05
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * images.size(0)
        print(f"epoch {epoch + 1} train_loss {total_loss / len(train_subset):.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bfloat16,
            ):
                logits = model(images) + model(images.flip(-1))
            correct += (logits.argmax(dim=1) == labels).sum().item()

    val_acc = correct / len(val_subset)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()