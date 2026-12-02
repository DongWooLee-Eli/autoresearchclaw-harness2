"""Train and validate on disjoint subsets of the CIFAR-10 training set."""
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

class AugmentedSubset(Dataset):
    def __init__(self, subset):
        self.subset = subset
        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.RandomCrop(32, padding=2, padding_mode="reflect"),
            torchvision.transforms.RandomHorizontalFlip(),
        ])

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.transform(image), label

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        correct += (logits.argmax(dim=1) == labels.to(device, non_blocking=True)).sum().item()
    return correct / len(loader.dataset)

def make_optimizer(model, steps_per_epoch):
    spatial = [
        layer.weight for layer in model.modules()
        if isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3)
    ]
    pointwise = [
        layer.weight for layer in model.modules()
        if isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (1, 1)
    ]
    classifier = list(model.classifier.parameters())
    separate_ids = {id(parameter) for parameter in spatial + pointwise + classifier}
    other = [parameter for parameter in model.parameters() if id(parameter) not in separate_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": spatial},
            {"params": pointwise},
            {"params": other},
            {"params": classifier},
        ],
        lr=0.003, weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[0.0045, 0.004, 0.003, 0.005], epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch, pct_start=0.1, cycle_momentum=False,
    )
    return optimizer, schedule

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transforms = torchvision.transforms
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
        ]),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        AugmentedSubset(train), batch_size=25, shuffle=True, pin_memory=pin_memory
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=pin_memory)

    model = CNN().to(device)
    optimizer, schedule = make_optimizer(model, len(train_loader))
    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch == EPOCHS - 1:
            model.fuse_for_inference()
        val_acc = accuracy(model, val_loader, device)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()