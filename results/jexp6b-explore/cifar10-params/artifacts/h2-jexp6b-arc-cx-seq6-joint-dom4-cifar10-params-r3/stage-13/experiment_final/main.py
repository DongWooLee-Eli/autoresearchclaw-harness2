"""Train once on the fixed CIFAR-10 split and report the counted model size."""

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
CROP_PAD = 3

def load_split(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images, labels

def model_input(images):
    return images.permute(0, 3, 1, 2).float().mul_(4.0 / 255.0).sub_(2.0)

def augment(images, indices, pixels):
    device = images.device
    size = indices.numel()
    offsets = torch.randint(2 * CROP_PAD + 1, (2, size, 1, 1), device=device)
    flip = torch.rand((size, 1, 1), device=device) < 0.5
    rows = pixels[None, :, None] + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    return images[indices[:, None, None], rows, cols]

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = model_input(x)
        logits = model(x) + model(x.flip((3,)))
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
    del full, train, val, _

    padding = (CROP_PAD,) * 4
    # Pad through a float tensor for compatibility with reflection padding kernels.
    train_images = (
        F.pad(train_images.permute(0, 3, 1, 2).float(), padding, mode="reflect")
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .contiguous()
    )
    pixels = torch.arange(32, device=device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup = steps_per_epoch // 2

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / (total_steps - warmup)
        return 0.08 + 0.92 * (1.0 + math.cos(math.pi * progress)) / 2.0

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            x = model_input(augment(train_images, indices, pixels))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            opt.step()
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