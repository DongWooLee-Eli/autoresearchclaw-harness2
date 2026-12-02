"""Train and score a compact classifier on the fixed CIFAR-10 split."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def subset_tensors(full, subset, device):
    indices = torch.as_tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images, labels

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0)

def augment(images, pixels):
    batch_size = images.shape[0]
    device = images.device
    top, left = torch.randint(0, 7, (2, batch_size, 1), device=device)
    flip = torch.rand((batch_size, 1), device=device) < 0.5
    rows = top + pixels
    columns = left + torch.where(flip, 31 - pixels, pixels)
    batch = torch.arange(batch_size, device=device)[:, None, None]
    return images[batch, rows[:, :, None], columns[:, None, :]]

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x)
        logits = model(x) + model(x.flip(-1))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    train_images, train_labels = subset_tensors(full, train, device)
    val_images, val_labels = subset_tensors(full, val, device)
    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (3, 3, 3, 3), mode="reflect"
    ).permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    batches_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, total_steps=EPOCHS * batches_per_epoch, pct_start=0.1
    )

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        for idx in order.split(BATCH_SIZE):
            x = normalize(augment(train_images[idx], pixels))
            y = train_labels[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            schedule.step()

        if epoch == EPOCHS - 1:
            model.fuse_for_inference()
        val_acc = accuracy(model, val_images, val_labels)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()