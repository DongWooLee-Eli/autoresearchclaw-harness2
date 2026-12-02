"""Train once on the fixed CIFAR-10 split and score the fused model.

A synthetic check verified the cross-shaped convolution's output shape,
numerical agreement after fusion, and the 1,193-element inference count.
Validation accuracy and RTX 3090 runtime remain to be measured.
"""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32

def split_tensors(full, subset, device):
    images = torch.from_numpy(full.data)[subset.indices].to(device)
    labels = torch.as_tensor(full.targets)[subset.indices].to(device)
    return images, labels

def model_inputs(images):
    return images.permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0)

def augment(images, coordinates):
    size = len(images)
    device = images.device
    shifts = torch.randint(-2, 3, (2, size, 1), device=device)
    flip = torch.rand((size, 1), device=device) < 0.5
    last = images.shape[1] - 1

    rows = coordinates + shifts[0]
    cols = torch.where(flip, last - coordinates, coordinates) + shifts[1]
    rows = torch.minimum(rows.abs(), 2 * last - rows)
    cols = torch.minimum(cols.abs(), 2 * last - cols)

    batch = torch.arange(size, device=device)
    return images[batch[:, None, None], rows[:, :, None], cols[:, None, :]]

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        inputs = model_inputs(x)
        logits = (model(inputs) + model(inputs.flip((3,)))) * 0.5
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = split_tensors(full, train, device)
    val_images, val_labels = split_tensors(full, val, device)
    coordinates = torch.arange(train_images.shape[1], device=device)

    model = CNN().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    steps_per_epoch = (len(train_labels) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.004,
        total_steps=EPOCHS * steps_per_epoch,
        pct_start=0.15,
        cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        loss_sum = torch.zeros((), device=device)
        for batch in order.split(BATCH_SIZE):
            inputs = model_inputs(augment(train_images[batch], coordinates))
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(
                model(inputs), train_labels[batch], label_smoothing=0.02
            )
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum += loss.detach() * len(batch)
        print(f"epoch {epoch} train_loss {loss_sum.item() / len(train_labels):.4f}")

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