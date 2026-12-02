"""Train on the fixed CIFAR-10 subset and score the compressed inference model."""

import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for x, y in loader:
        x = x.to(device, non_blocking=True).mul_(2).sub_(1)
        y = y.to(device, non_blocking=True)
        logits = 2 * (model(x) + model(x.flip((-1,))))
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        for top, left in ((0, 1), (2, 1), (1, 0), (1, 2)):
            view = padded[:, :, top:top + 32, left:left + 32]
            logits += model(view) + model(view.flip((-1,)))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    full = datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transforms.ToTensor()
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    augment = transforms.Compose([
        transforms.RandomCrop(32, padding=3, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
    ])

    def train_collate(batch):
        images, labels = zip(*batch)
        return torch.stack([augment(image) for image in images]), torch.tensor(labels)

    train_loader = DataLoader(
        train, batch_size=32, shuffle=True, collate_fn=train_collate, pin_memory=use_cuda
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)
    model = CNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.005, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, div_factor=5, final_div_factor=20, cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).mul_(2).sub_(1)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.03)
            loss.backward()
            opt.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    del schedule, opt
    model.compress_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()