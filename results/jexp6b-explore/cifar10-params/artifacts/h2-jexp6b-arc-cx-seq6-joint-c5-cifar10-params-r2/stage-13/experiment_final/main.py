"""Train and score a classifier on the fixed CIFAR-10 split."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 12

def load_tensors(subset, device):
    indices = subset.indices
    dataset = subset.dataset
    images = torch.from_numpy(dataset.data[indices]).permute(0, 3, 1, 2)
    images = images.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[indices].to(device)
    return images, labels

@torch.no_grad()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for batch, targets in zip(images.split(256), labels.split(256)):
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
        logits = model(batch) + model(batch.flip(-1))
        for row, col, weight in ((2, 0, 0.5), (2, 4, 0.5), (0, 2, 0.25), (4, 2, 0.25)):
            view = padded[:, :, row:row + 32, col:col + 32]
            logits += weight * (model(view) + model(view.flip(-1)))
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_tensors(train, device)
    val_images, val_labels = load_tensors(val, device)
    train_images = F.pad(train_images, (2, 2, 2, 2), mode="reflect")

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.005, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.15, div_factor=10, final_div_factor=100,
    )

    for epoch in range(EPOCHS):
        model.train()
        batches = torch.randperm(len(train), device=device).split(BATCH_SIZE)
        offsets = torch.randint(5, (steps_per_epoch, 2), device="cpu").tolist()
        for indices, (row, col) in zip(batches, offsets):
            images = train_images[:, :, row:row + 32, col:col + 32][indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            images = torch.where(flip, images.flip(-1), images)
            images = images.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), train_labels[indices], label_smoothing=0.04)
            loss.backward()
            optimizer.step()
            scheduler.step()

        if epoch == EPOCHS - 1:
            model.prepare_for_inference()
        val_acc = accuracy(model, val_images, val_labels)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()