"""Train and validate once using the fixed CIFAR-10 split."""

import json

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_split(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device)
    labels = torch.tensor(full.targets)[indices].to(device)
    return images, labels

def augment(images, coordinates):
    batch_size = len(images)
    offsets = torch.randint(5, (batch_size, 2), device=images.device)
    flip = torch.rand((batch_size, 1), device=images.device) < 0.5
    rows = offsets[:, :1] + coordinates
    cols = offsets[:, 1:] + torch.where(flip, 31 - coordinates, coordinates)
    batch = torch.arange(batch_size, device=images.device)
    return images[batch[:, None, None], rows[:, :, None], cols[:, None, :]]

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x)
        logits = 4.0 * (model(x) + model(x.flip(dims=(-1,))))
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        for row, col in ((0, 1), (1, 0), (1, 2), (2, 1)):
            view = padded[:, :, row:row + 32, col:col + 32]
            logits += model(view) + model(view.flip(dims=(-1,)))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    del train, val, _, full

    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (2, 2, 2, 2), mode="reflect"
    ).permute(0, 2, 3, 1)
    coordinates = torch.arange(32, device=device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.004,
        epochs=EPOCHS,
        steps_per_epoch=(len(train_labels) + BATCH_SIZE - 1) // BATCH_SIZE,
        pct_start=0.2,
    )

    model.train()
    for epoch in range(EPOCHS):
        if epoch == 7:
            old_weights = tuple(model.middle[:2].parameters())
            model.compress_middle(rank=5)
            optimizer.param_groups[0]["params"] = list(model.parameters())
            for weight in old_weights:
                optimizer.state.pop(weight, None)
            del old_weights, weight

        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            x = normalize(augment(train_images[indices], coordinates))
            y = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.prepare_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()