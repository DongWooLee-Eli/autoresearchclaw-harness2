"""Train and evaluate the compact classifier on the fixed CIFAR-10 split."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 8
CROP_PADDING = 3

def load_subset(subset, device):
    indices = torch.as_tensor(subset.indices)
    images = torch.from_numpy(subset.dataset.data)[indices].to(
        device=device, dtype=torch.float32
    )
    images.div_(127.5).sub_(1)
    labels = torch.as_tensor(subset.dataset.targets)[indices].to(device)
    return images, labels

def random_crop_flip(padded, indices, pixels):
    device = padded.device
    offsets = torch.randint(2 * CROP_PADDING + 1, (2, indices.numel(), 1), device=device)
    flip = torch.rand((indices.numel(), 1), device=device) < 0.5
    rows = offsets[0] + pixels
    columns = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    return padded[indices[:, None, None], rows[:, :, None], columns[:, None, :]]

@torch.no_grad()
def accuracy(model, images, labels, shifts=((0, 0),)):
    model.eval()
    correct = torch.zeros((), device=labels.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        logits = x.new_zeros((x.shape[0], 10))
        for dy, dx in shifts:
            row, col = 1 + dy, 1 + dx
            view = padded[:, :, row:row + 32, col:col + 32]
            logits += model(view) + model(view.flip(-1))
        correct += (logits.argmax(1) == y).sum()
    return correct.item() / labels.numel()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(train, device)
    val_images, val_labels = load_subset(val, device)
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (CROP_PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [
            {"params": model.features.parameters()},
            {"params": [model.spatial_weights, *model.classifier.parameters()]},
        ],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[0.004, 0.008],
        epochs=EPOCHS,
        steps_per_epoch=(len(train) + BATCH_SIZE - 1) // BATCH_SIZE,
        pct_start=0.1,
        cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        batches = torch.randperm(len(train), device=device).split(BATCH_SIZE)
        for indices in batches:
            x = random_crop_flip(padded, indices, pixels).permute(0, 3, 1, 2)
            y = train_labels[indices]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            schedule.step()
        if epoch == EPOCHS - 1:
            model.fuse_for_inference()
            shifts = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
            val_acc = accuracy(model, val_images, val_labels, shifts)
        else:
            val_acc = accuracy(model, val_images, val_labels)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()