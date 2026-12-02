"""Train and score one model on the prescribed CIFAR-10 split."""

import json
import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    images = images.permute(0, 3, 1, 2).mul_(4.0 / 255).sub_(2.0)
    labels = torch.as_tensor([full.targets[i] for i in subset.indices], device=device)
    return images, labels

@torch.inference_mode()
def accuracy(model, images, labels):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        logits = (model(x) + model(x.flip((-1,)))) * 0.5
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    train_x = F.pad(train_x, (2, 2, 2, 2), mode="reflect")

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_y) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup = steps_per_epoch // 2

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train_y), device=device)
        for batch, idx in enumerate(order.split(BATCH_SIZE)):
            step = epoch * steps_per_epoch + batch
            if step < warmup:
                lr = 0.004 * (step + 1) / warmup
            else:
                phase = (step - warmup) / (total_steps - warmup - 1)
                lr = 0.0003 + 0.0037 * (1 + math.cos(math.pi * phase)) / 2
            optimizer.param_groups[0]["lr"] = lr

            top, left = rng.randrange(5), rng.randrange(5)
            x = train_x[idx, :, top:top + 32, left:left + 32]
            if rng.random() < 0.5:
                x = x.flip((-1,))
            x = x.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), train_y[idx])
            loss.backward()
            optimizer.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    del optimizer
    model.fold_batch_norm()
    val_acc = accuracy(model, val_x, val_y)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()