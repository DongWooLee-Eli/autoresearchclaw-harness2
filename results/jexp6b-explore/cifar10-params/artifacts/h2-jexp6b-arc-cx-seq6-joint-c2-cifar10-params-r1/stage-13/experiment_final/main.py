"""Train on the fixed CIFAR-10 subset and score the fused inference model."""

import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32

def augment(images, pixels):
    batch_size = images.size(0)
    device = images.device
    offsets = torch.randint(0, 7, (2, batch_size, 1), device=device)
    flip = torch.rand((batch_size, 1), device=device) < 0.5
    rows = pixels + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    padded = F.pad(images, (3, 3, 3, 3), mode="reflect").permute(0, 2, 3, 1)
    batch = torch.arange(batch_size, device=device)[:, None, None]
    return padded[batch, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        logits = 2 * (model(x) + model(x.flip((3,))))
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            crop = padded[:, :, row:row + 32, col:col + 32]
            logits += model(crop) + model(crop.flip((3,)))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    def load_subset(subset):
        images = torch.from_numpy(full.data[subset.indices]).to(
            device=device, dtype=torch.float32
        )
        images = images.permute(0, 3, 1, 2).div_(127.5).sub_(1.0)
        labels = torch.tensor([full.targets[i] for i in subset.indices], device=device)
        return images, labels

    train_images, train_labels = load_subset(train)
    val_images, val_labels = load_subset(val)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, total_steps=EPOCHS * steps_per_epoch,
        pct_start=0.1, div_factor=5.0, final_div_factor=20.0,
        cycle_momentum=False,
    )
    pixels = torch.arange(32, device=device)
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(train_images[indices], pixels)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            opt.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.eval()
    model.fold_batch_norm()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()