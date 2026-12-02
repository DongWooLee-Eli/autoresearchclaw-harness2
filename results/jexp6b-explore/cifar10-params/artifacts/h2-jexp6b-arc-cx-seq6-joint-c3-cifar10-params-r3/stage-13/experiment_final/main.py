"""Train on the prescribed CIFAR-10 subset and score the fused inference model."""

import json
from copy import copy

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

@torch.no_grad()
def accuracy(model, loader, device):
    correct = torch.zeros((), device=device, dtype=torch.long)
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
        logits = (model(x) + model(x.flip((-1,)))) * 0.5
        correct += (logits.argmax(dim=1) == y.to(device, non_blocking=True)).sum()
    return correct.item() / len(loader.dataset)

def exponential_average(average, current, _):
    if average.is_floating_point():
        return average.lerp(current, 0.02)
    return current

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True

    transforms = torchvision.transforms
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transforms.ToTensor()
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    # Give the training subset its own transform while sharing the image storage.
    train.dataset = copy(full)
    train.dataset.transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    train_loader = DataLoader(
        train, batch_size=24, shuffle=True, num_workers=2,
        persistent_workers=True, pin_memory=use_cuda,
    )
    val_loader = DataLoader(val, batch_size=256, num_workers=2, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.004, epochs=EPOCHS, steps_per_epoch=len(train_loader),
        pct_start=0.15, div_factor=5.0, cycle_momentum=False,
    )

    averaged = AveragedModel(model, avg_fn=exponential_average, use_buffers=True)
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.03)
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= EPOCHS // 2:
                averaged.update_parameters(model)
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    del optimizer, schedule, model
    model = averaged.module
    del averaged
    model.prepare_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()