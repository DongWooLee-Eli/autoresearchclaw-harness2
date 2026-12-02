"""Train once on the fixed CIFAR-10 subset and report the parameter score."""

import json
import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
CROP_PAD = 3
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def subset_tensors(full, subset, device):
    indices = torch.as_tensor(subset.indices)
    x = torch.from_numpy(full.data)[indices].to(device, dtype=torch.float32)
    x = x.mul_(1.0 / 64.0).sub_(2.0).permute(0, 3, 1, 2)
    y = torch.as_tensor(full.targets)[indices].to(device)
    return x, y

def train_epoch(model, images, targets, opt, schedule, average):
    device = images.device
    order = torch.randperm(len(images), device=device)
    positions = torch.arange(32, device=device)
    for index in order.split(BATCH_SIZE):
        size = len(index)
        offsets = torch.randint(2 * CROP_PAD + 1, (2, size, 1), device=device)
        rows = positions + offsets[0]
        flip = torch.rand((size, 1), device=device) < 0.5
        cols = torch.where(flip, 31 - positions, positions) + offsets[1]
        x = images[index[:, None, None], rows[:, :, None], cols[:, None, :]]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x.permute(0, 3, 1, 2)), targets[index])
        loss.backward()
        opt.step()
        schedule.step()
        if average is not None:
            average.update_parameters(model)
    return loss.item()

@torch.no_grad()
def accuracy(model, images, targets):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), targets.split(256)):
        logits = model(x) + model(x.flip((-1,)))
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            shifted = padded[:, :, row:row + 32, col:col + 32]
            logits += model(shifted) + model(shifted.flip((-1,)))
        correct += (logits.argmax(1) == y).sum()
    return correct.item() / len(targets)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)
    train_x = F.pad(train_x, (CROP_PAD,) * 4, mode="reflect").permute(0, 2, 3, 1)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=EPOCHS,
        steps_per_epoch=math.ceil(len(train_y) / BATCH_SIZE),
        pct_start=0.12, div_factor=4.0, final_div_factor=25.0,
        cycle_momentum=False,
    )
    average = None
    for epoch in range(EPOCHS):
        model.train()
        if epoch == EPOCHS - 3:
            average = AveragedModel(
                model, multi_avg_fn=get_ema_multi_avg_fn(0.98), use_buffers=True,
            )
        loss = train_epoch(model, train_x, train_y, opt, schedule, average)
        print(f"epoch {epoch} train_loss {loss:.4f}")

    model = average.module
    model.fold_batch_norms()
    val_acc = accuracy(model, val_x, val_y)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()