"""Train one compact classifier on the fixed CIFAR-10 split."""
import json

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16

def load_subset(subset, device):
    indices = subset.indices
    images = torch.from_numpy(subset.dataset.data[indices]).to(device)
    images = images.float().mul_(2.0 / 255.0).sub_(1.0)
    labels = torch.tensor(subset.dataset.targets, dtype=torch.long)[indices]
    return images, labels.to(device)

def augment(padded, pixels):
    batch = padded.size(0)
    device = padded.device
    top = torch.randint(0, 5, (batch, 1, 1), device=device)
    left = torch.randint(0, 5, (batch, 1, 1), device=device)
    flip = torch.rand((batch, 1, 1), device=device) < 0.5
    rows = pixels[None, :, None] + top
    cols = torch.where(flip, 31 - pixels, pixels) + left
    image_indices = torch.arange(batch, device=device)[:, None, None]
    return padded[image_indices, rows, cols]

@torch.inference_mode()
def accuracy(model, images, labels):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        logits = model(x) + model(x.flip(dims=(3,)))
        for top in range(3):
            for left in range(3):
                crop = padded[:, :, top : top + 32, left : left + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits += model(crop) + model(crop.flip(dims=(3,)))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(train, device)
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (2, 2, 2, 2), mode="reflect"
    ).permute(0, 2, 3, 1)
    del train_images

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.004,
        total_steps=EPOCHS * steps_per_epoch,
        pct_start=0.12,
        div_factor=8.0,
        final_div_factor=20.0,
        cycle_momentum=False,
    )
    pixels = torch.arange(32, device=device)

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        epoch_loss = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            images = augment(padded[indices], pixels).permute(0, 3, 1, 2)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), train_labels[indices])
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.detach() * indices.numel()
        print(f"epoch {epoch} train_loss {epoch_loss.item() / len(train):.4f}")

    del loss, scheduler, optimizer
    model.train(False)
    model.fuse_for_inference()

    val_images, val_labels = load_subset(val, device)
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()