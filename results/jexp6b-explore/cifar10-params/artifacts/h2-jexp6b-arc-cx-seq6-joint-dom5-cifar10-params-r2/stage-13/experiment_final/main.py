"""Train once on the fixed CIFAR-10 split and score the fused classifier."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.transform(image), label

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = (model(images) + model(images.flip((-1,)))) * 0.5
        correct += (logits.argmax(1) == labels.to(device, non_blocking=True)).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    transforms = torchvision.transforms
    preprocess = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.25,) * 3)]
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=3, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        *preprocess,
    ])
    train_loader = DataLoader(
        TransformedSubset(train, train_transform),
        batch_size=32,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        TransformedSubset(val, transforms.Compose(preprocess)),
        batch_size=256,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0035, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.12, cycle_momentum=False,
    )
    for epoch in range(EPOCHS):
        train_loss = torch.zeros((), device=device)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels, label_smoothing=0.03)
            loss.backward()
            optimizer.step()
            schedule.step()
            train_loss += loss.detach() * labels.size(0)
        print(f"epoch {epoch} train_loss {train_loss.item() / len(train):.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()