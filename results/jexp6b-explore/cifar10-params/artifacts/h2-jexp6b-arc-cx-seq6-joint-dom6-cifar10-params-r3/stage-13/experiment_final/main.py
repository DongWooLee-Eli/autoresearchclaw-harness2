"""Train and evaluate on the fixed CIFAR-10 subsets."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Subset, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

class AugmentedSubset(Subset):
    def __init__(self, subset, transform):
        super().__init__(subset.dataset, subset.indices)
        self.transform = transform

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return self.transform(image), label

    def __getitems__(self, indices):
        return [self[index] for index in indices]

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        correct += (model(images).argmax(1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    transforms = torchvision.transforms
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transforms.ToTensor()
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    normalize = transforms.Normalize((0.5,) * 3, (0.25,) * 3)
    train = AugmentedSubset(train, transforms.Compose([
        transforms.RandomCrop(32, padding=2, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        normalize,
    ]))
    val = AugmentedSubset(val, normalize)

    loader_options = dict(num_workers=2, persistent_workers=True, pin_memory=use_cuda)
    train_loader = DataLoader(train, batch_size=25, shuffle=True, **loader_options)
    val_loader = DataLoader(val, batch_size=256, **loader_options)

    model = CNN().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = OneCycleLR(
        optimizer, max_lr=0.003, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.12, div_factor=5.0, final_div_factor=20.0,
    )

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.prepare_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()