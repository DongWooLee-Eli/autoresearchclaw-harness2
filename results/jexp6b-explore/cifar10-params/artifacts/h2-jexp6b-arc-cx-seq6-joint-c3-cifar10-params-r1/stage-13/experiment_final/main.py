import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PAD = 3

def subset_tensors(full, subset, device):
    images = torch.from_numpy(full.data)[subset.indices].to(device)
    targets = torch.tensor(full.targets)[subset.indices].to(device)
    return images, targets

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(4.0 / 255.0).sub_(2.0)

def augmented_batch(images, indices, pixels):
    count = indices.numel()
    offsets = torch.randint(2 * PAD + 1, (2, count, 1, 1), device=images.device)
    flip = torch.rand(count, 1, 1, device=images.device) < 0.5
    rows = offsets[0] + pixels.view(1, 32, 1)
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    return normalize(images[indices[:, None, None], rows, cols])

@torch.inference_mode()
def accuracy(model, images, targets, translated_views=False):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), targets.split(256)):
        x = normalize(x)
        logits = model(x) + model(x.flip((-1,)))
        if translated_views:
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for top, left in ((0, 0), (0, 4), (4, 0), (4, 4)):
                crop = padded[:, :, top:top + 32, left:left + 32]
                logits += 0.5 * (model(crop) + model(crop.flip((-1,))))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(targets)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    full = torchvision.datasets.CIFAR10(DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_targets = subset_tensors(full, train, device)
    val_images, val_targets = subset_tensors(full, val, device)
    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (PAD, PAD, PAD, PAD), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=EPOCHS,
        steps_per_epoch=math.ceil(len(train) / BATCH_SIZE), pct_start=0.15,
    )
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augmented_batch(train_images, indices, pixels)
            loss = F.cross_entropy(model(x), train_targets[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        val_acc = accuracy(model, val_images, val_targets)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_targets, translated_views=True)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()