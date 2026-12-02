"""Train on the fixed CIFAR-10 split and score the compact inference model."""

import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.004
PRUNE_AFTER_EPOCHS = 6
FINAL_FEATURES = 6
RECOVERY_LR = 0.0022

def load_subset(subset, device):
    images = torch.from_numpy(subset.dataset.data[subset.indices]).to(device)
    targets = torch.as_tensor(subset.dataset.targets, dtype=torch.long)
    return images, targets[subset.indices].to(device)

def prepare_images(images, augment=False):
    if augment:
        batch_size = images.size(0)
        device = images.device
        offsets = torch.randint(-4, 5, (2, batch_size, 1), device=device)
        flip = torch.rand(batch_size, 1, device=device) < 0.5
        coords = torch.arange(32, device=device)
        rows = coords + offsets[0]
        columns = torch.where(flip, 31 - coords, coords) + offsets[1]

        rows = 31 - (31 - rows.abs()).abs()
        columns = 31 - (31 - columns.abs()).abs()
        batch = torch.arange(batch_size, device=device)
        images = images[batch[:, None, None], rows[:, :, None], columns[:, None, :]]

    return images.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)

@torch.inference_mode()
def accuracy(model, images, targets):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for start in range(0, len(images), 256):
        end = start + 256
        batch = prepare_images(images[start:end])
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
        logits = model(batch) + model(batch.flip(dims=(3,)))

        for row, column, weight in (
            (2, 0, 0.5),
            (2, 4, 0.5),
            (0, 2, 0.25),
            (4, 2, 0.25),
        ):
            shifted = padded[:, :, row : row + 32, column : column + 32]
            shifted = shifted.contiguous(memory_format=torch.channels_last)
            logits += weight * (model(shifted) + model(shifted.flip(dims=(3,))))

        correct += (logits.argmax(dim=1) == targets[start:end]).sum()

    return correct.item() / len(images)

def learning_rate(step, warmup_steps, prune_step, total_steps):
    if step < warmup_steps:
        return PEAK_LR * (step + 1) / warmup_steps
    if step < prune_step:
        progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
        return PEAK_LR * (0.05 + 0.95 * (1.0 + math.cos(math.pi * progress)) / 2)

    progress = (step - prune_step) / (total_steps - prune_step - 1)
    return 0.0002 + (RECOVERY_LR - 0.0002) * (1.0 + math.cos(math.pi * progress)) / 2

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_targets = load_subset(train, device)
    val_images, val_targets = load_subset(val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_images) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    prune_step = PRUNE_AFTER_EPOCHS * steps_per_epoch
    step = 0

    model.train()
    for epoch in range(EPOCHS):
        if epoch == PRUNE_AFTER_EPOCHS:
            model.prune_output_channels(FINAL_FEATURES)
            old_optimizer = optimizer
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=RECOVERY_LR, weight_decay=0.01
            )
            for parameter in optimizer.param_groups[0]["params"]:
                if parameter in old_optimizer.state:
                    optimizer.state[parameter] = old_optimizer.state[parameter]
            del old_optimizer

        order = torch.randperm(len(train_images), device=device)
        loss_sum = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            optimizer.param_groups[0]["lr"] = learning_rate(
                step, warmup_steps, prune_step, total_steps
            )

            images = prepare_images(train_images[indices], augment=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, train_targets[indices], label_smoothing=0.04)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * indices.numel()
            step += 1

        print(f"epoch {epoch} train_loss {loss_sum.item() / len(train_images):.4f}")

    del optimizer
    model.train(False)
    model.fuse_for_inference()
    val_acc = accuracy(model, val_images, val_targets)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()