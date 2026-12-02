"""Train and score a small classifier on the fixed CIFAR-10 split."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(1 / 64).sub_(2)

def augment(padded, indices, pixels):
    batch_size = indices.numel()
    offsets = torch.randint(9, (2, batch_size, 1, 1), device=indices.device)
    flips = torch.rand(batch_size, 1, 1, device=indices.device) < 0.5
    rows = pixels.view(1, 32, 1) + offsets[0]
    columns = pixels.view(1, 1, 32)
    columns = torch.where(flips, 31 - columns, columns) + offsets[1]
    return padded[indices[:, None, None], rows, columns]

@torch.no_grad()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x)
        logits = 2 * (model(x) + model(x.flip(-1)))
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
            crop = padded[:, :, row:row + 32, col:col + 32]
            logits += model(crop) + model(crop.flip(-1))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets)
    train_images = images[train.indices].to(device)
    train_labels = labels[train.indices].to(device)
    val_images = images[val.indices].to(device)
    val_labels = labels[val.indices].to(device)

    padded = F.pad(train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch
    decay_start = 4 * steps_per_epoch

    def lr_multiplier(step):
        if step < warmup_steps:
            return 0.1 + 0.9 * step / warmup_steps
        progress = max(0, step - decay_start) / (total_steps - decay_start)
        return 0.02 + 0.98 * (1 + math.cos(math.pi * progress)) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = normalize(augment(padded, indices, pixels))
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), train_labels[indices])
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    del optimizer, schedule
    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()