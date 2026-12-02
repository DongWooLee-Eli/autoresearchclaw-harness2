"""Train once on the fixed CIFAR-10 split and report the final score."""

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

@torch.inference_mode()
def accuracy(model, loader, device):
    model.train(False)
    correct = sum(
        (model(x.to(device)).argmax(dim=1) == y.to(device)).sum().item()
        for x, y in loader
    )
    return correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(AugmentedSubset(train), batch_size=10, shuffle=True)
    val_loader = DataLoader(val, batch_size=256)

    model = CNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, cycle_momentum=False,
    )
    for epoch in range(EPOCHS):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for x, y in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            schedule.step()
            loss_sum += loss.detach() * y.size(0)
        print(f"epoch {epoch} train_loss {loss_sum.item() / len(train):.4f}")

    model.fold_batch_norm()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()