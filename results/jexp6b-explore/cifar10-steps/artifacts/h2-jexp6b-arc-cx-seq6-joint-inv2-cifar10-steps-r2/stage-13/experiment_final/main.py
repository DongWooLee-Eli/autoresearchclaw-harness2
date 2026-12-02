"""Train once on the prescribed CIFAR-10 subset and stop at 50% validation accuracy."""

import json
import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
CROP_PAD = 2

def augment(padded, indices, pixels, radius):
    batch_size = indices.numel()
    shifts = torch.randint(-radius, radius + 1, (2, batch_size, 1, 1), device=padded.device)
    offsets = shifts + CROP_PAD
    flip = torch.rand((batch_size, 1, 1), device=padded.device) < 0.5
    rows = pixels[None, :, None] + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    return padded[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

def stratified_order(labels, class_counts):
    # Shuffle within classes, then interleave them in proportion to their counts.
    order = torch.randperm(labels.numel(), device=labels.device)
    grouped = order[labels[order].argsort(stable=True)]
    priorities = torch.cat([
        (torch.arange(count, device=labels.device) + 0.5) / count
        for count in class_counts if count
    ])
    return grouped[priorities.argsort(stable=True)]

@torch.no_grad()
def accuracy(model, images, labels, amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=amp):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def learning_rate(step, total_steps):
    if step <= 16:
        return 0.003 * (0.25 + 0.75 * step / 16)
    if step <= 160:
        progress = (step - 16) / 144
        return 0.0012 + 0.0009 * (1 + math.cos(math.pi * progress))
    progress = (step - 160) / (total_steps - 160)
    return 0.0002 + 0.0005 * (1 + math.cos(math.pi * progress))

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    data = torch.from_numpy(full.data)
    targets = torch.tensor(full.targets)

    def load_subset(subset):
        indices = torch.tensor(subset.indices)
        images = data[indices].to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
        return images.div_(255), targets[indices].to(device)

    train_images, train_labels = load_subset(train)
    val_images, val_labels = load_subset(val)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    padded = F.pad(train_images, (CROP_PAD,) * 4, mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_images)
    average = deepcopy(model).requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    average_params = [
        shadow for p, shadow in zip(model.parameters(), average.parameters()) if p.requires_grad
    ]
    batches_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * batches_per_epoch
    opt = torch.optim.AdamW(
        params, lr=learning_rate(1, total_steps), betas=(0.9, 0.99), weight_decay=0.02
    )

    class_counts = train_labels.bincount(minlength=10).tolist()
    steps, reached, val_acc = 0, None, 0.0
    for _ in range(EPOCHS):
        order = stratified_order(train_labels, class_counts)
        for indices in order.split(BATCH_SIZE):
            # Introduce translations after the classifier starts learning on centered images.
            radius = int(steps >= 16) + int(steps >= 64)
            x = augment(padded, indices, pixels, radius)
            opt.param_groups[0]["lr"] = learning_rate(steps + 1, total_steps)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.04)
            loss.backward()
            opt.step()
            steps += 1
            with torch.no_grad():
                # Track rapid early learning while smoothing individual updates.
                weight = max(0.30, 1 / steps)
                for shadow, param in zip(average_params, params):
                    shadow.lerp_(param, weight)

            if steps < 30:
                measure = steps == 25
            elif steps <= 75:
                measure = True
            elif steps <= 100:
                measure = steps % 5 == 0
            else:
                measure = steps % 10 == 0 or steps == total_steps
            if measure:
                with torch.no_grad():
                    for shadow, current in zip(average.buffers(), model.buffers()):
                        shadow.copy_(current)
                val_acc = accuracy(average, val_images, val_labels, amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()