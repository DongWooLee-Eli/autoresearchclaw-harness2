"""Train once on the fixed CIFAR-10 split and report validation accuracy."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 8
CROP_PAD = 3

def split_tensors(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images, labels

def augmented_batch(images, indices, pixels):
    device = images.device
    count = indices.numel()
    offsets = torch.randint(0, 2 * CROP_PAD + 1, (2, count, 1), device=device)
    flipped = torch.rand((count, 1), device=device) < 0.5
    rows = pixels + offsets[0]
    cols = torch.where(flipped, 31 - pixels, pixels) + offsets[1]
    crops = images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return normalize(crops)

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0)

@torch.no_grad()
def accuracy(model, images, labels):
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        logits = 2 * (model(x) + model(x.flip((3,))))
        for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
            view = padded[:, :, row:row + 32, col:col + 32]
            logits += model(view) + model(view.flip((3,)))
        small = F.interpolate(x, size=(28, 28), mode="bilinear", align_corners=False, antialias=True)
        small = F.pad(small, (2, 2, 2, 2), mode="reflect")
        large = F.interpolate(x, size=(36, 36), mode="bilinear", align_corners=False)
        large = large[:, :, 2:34, 2:34]
        for view in (small, large):
            logits.add_(model(view) + model(view.flip((3,))), alpha=0.5)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = split_tensors(full, train, device)
    val_images, val_labels = split_tensors(full, val, device)

    padded_pixels = torch.arange(-CROP_PAD, 32 + CROP_PAD, device=device)
    reflected = torch.minimum(padded_pixels.abs(), 62 - padded_pixels)
    train_images = train_images.index_select(1, reflected).index_select(2, reflected)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.01)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0025, total_steps=EPOCHS * steps_per_epoch,
        pct_start=0.12, div_factor=10, cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augmented_batch(train_images, indices, pixels)
            loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.prepare_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()