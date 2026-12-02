"""Train on the fixed CIFAR-10 subset and score on its held-out split."""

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
    indices = torch.tensor(subset.indices)
    dataset = subset.dataset
    images = torch.from_numpy(dataset.data)[indices].to(device)
    images = images.permute(0, 3, 1, 2).float().mul_(4.0 / 255.0).sub_(2.0)
    labels = torch.tensor(dataset.targets)[indices].to(device)
    return images, labels

def augment(images):
    pad = 4
    batch, _, height, width = images.shape
    device = images.device
    padded = F.pad(images, (pad, pad, pad, pad), mode="reflect")
    offsets = torch.randint(2 * pad + 1, (2, batch, 1, 1), device=device)
    rows = torch.arange(height, device=device)[None, :, None] + offsets[0]
    cols = torch.arange(width, device=device)[None, None, :]
    flip = torch.rand((batch, 1, 1), device=device) < 0.5
    cols = torch.where(flip, width - 1 - cols, cols) + offsets[1]
    sample = torch.arange(batch, device=device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[sample, rows, cols].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2, 2, 0, 0), mode="reflect")
        width = x.size(-1)
        left = padded[..., :width]
        right = padded[..., -width:]
        logits = 2 * (model(x) + model(x.flip(-1)))
        logits += model(left) + model(left.flip(-1))
        logits += model(right) + model(right.flip(-1))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(train, device)
    val_images, val_labels = load_subset(val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=4e-3, epochs=EPOCHS,
        steps_per_epoch=(len(train) + BATCH_SIZE - 1) // BATCH_SIZE,
        pct_start=0.1, div_factor=5.0, final_div_factor=5.0,
        cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        train_loss = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(train_images[indices])
            y = train_labels[indices]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            schedule.step()
            train_loss += loss.detach() * y.numel()
        print(f"epoch {epoch} train_loss {train_loss.item() / len(train):.4f}")

    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()