"""Train on the fixed CIFAR-10 split and report accuracy and footprint."""
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 24

def load_subset(subset, device):
    indices = subset.indices
    images = torch.as_tensor(subset.dataset.data[indices], device=device)
    labels = torch.as_tensor(subset.dataset.targets, dtype=torch.long)[indices].to(device)
    return images, labels

def model_input(images):
    return images.permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0)

@torch.no_grad()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for batch, targets in zip(images.split(256), labels.split(256)):
        x = model_input(batch)
        logits = model(x) + model(x.flip((3,)))
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            view = padded[:, :, row:row + 32, col:col + 32]
            logits += 0.25 * (model(view) + model(view.flip((3,))))
        correct += logits.argmax(dim=1).eq(targets).sum()
    return correct.item() / len(labels)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(train, device)
    val_images, val_labels = load_subset(val, device)
    padded = F.pad(train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=3e-3,
        epochs=EPOCHS,
        steps_per_epoch=(len(train) + BATCH_SIZE - 1) // BATCH_SIZE,
        pct_start=0.15,
        cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        crop_radius = 4 if epoch < 7 else 2
        batches = torch.randperm(len(train), device=device).split(BATCH_SIZE)
        for indices in batches:
            offsets = torch.randint(
                4 - crop_radius, 5 + crop_radius, (2, len(indices), 1), device=device
            )
            flip = torch.rand(len(indices), 1, device=device) < 0.5
            rows = offsets[0] + pixels
            cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
            images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
            optimizer.zero_grad(set_to_none=True)
            logits = model(model_input(images))
            loss = F.cross_entropy(logits, train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()