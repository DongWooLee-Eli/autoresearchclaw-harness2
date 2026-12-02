"""Train on the fixed CIFAR-10 subset and score the fused classifier."""
import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 20

def subset_tensors(full, subset, device):
    images = torch.as_tensor(full.data[subset.indices], device=device)
    images = images.float().mul_(2.0 / 255.0).sub_(1.0)
    labels = torch.as_tensor(full.targets, device=device)[subset.indices]
    return images, labels

def augment(padded, indices, pixels):
    count = indices.numel()
    offsets = torch.randint(7, (2, count, 1), device=indices.device)
    flip = torch.rand((count, 1), device=indices.device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    x = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return x.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels):
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2, 2, 0, 0), mode="reflect")
        left = padded[..., :32]
        right = padded[..., 4:]
        logits = 2.0 * (model(x) + model(x.flip(-1)))
        logits += model(left) + model(left.flip(-1))
        logits += model(right) + model(right.flip(-1))
        correct += logits.argmax(1).eq(y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(full, train, device)
    val_images, val_labels = subset_tensors(full, val, device)
    val_images = val_images.permute(0, 3, 1, 2)
    padded = F.pad(train_images.permute(0, 3, 1, 2), (3, 3, 3, 3), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    warmup = steps // 12
    step = 0
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup:
                lr = 0.004 * (0.2 + 0.8 * step / warmup)
            else:
                progress = (step - warmup) / (steps - warmup - 1)
                lr = 0.0002 + 0.0019 * (1.0 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            logits = model(augment(padded, indices, pixels))
            loss = F.cross_entropy(logits, train_labels[indices], label_smoothing=0.04)
            loss.backward()
            optimizer.step()
            step += 1
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()