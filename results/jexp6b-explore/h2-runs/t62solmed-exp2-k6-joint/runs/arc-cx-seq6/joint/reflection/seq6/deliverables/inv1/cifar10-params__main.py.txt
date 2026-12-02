"""Train on the fixed CIFAR-10 subset and report the constrained score."""
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(x):
    top, left = torch.randint(0, 5, (2,)).tolist()
    x = F.pad(x, (2, 2, 2, 2), mode="reflect")
    x = x[:, :, top:top + 32, left:left + 32]
    flip = torch.rand((x.shape[0], 1, 1, 1), device=x.device) < 0.5
    return torch.where(flip, x.flip(-1), x)

def average_tensor(average, current, count):
    if not average.is_floating_point():
        return current
    weight = (count.to(device=average.device, dtype=average.dtype) + 1).reciprocal()
    return torch.lerp(average, current, weight)

@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        correct += (logits.argmax(dim=1) == y.to(device, non_blocking=True)).sum().item()
    return correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5,) * 3, (0.25,) * 3),
    ])
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transform,
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(train, batch_size=48, shuffle=True, pin_memory=use_cuda)
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.12, cycle_momentum=False,
    )

    averaged = AveragedModel(model, avg_fn=average_tensor, use_buffers=True)
    model.train()
    for epoch in range(EPOCHS):
        for step, (x, y) in enumerate(train_loader, start=1):
            x = augment(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            schedule.step()
            if epoch >= EPOCHS - 2 and step % 10 == 0:
                averaged.update_parameters(model)
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    averaged.update_parameters(model)
    model = averaged.module
    del averaged, schedule, opt
    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()