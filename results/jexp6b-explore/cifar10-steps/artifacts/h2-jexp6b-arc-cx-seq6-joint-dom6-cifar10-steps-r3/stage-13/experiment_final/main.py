"""Train on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10

def subset_tensors(subset, device):
    indices = torch.as_tensor(subset.indices)
    dataset = subset.dataset
    images = torch.from_numpy(dataset.data)[indices].to(device=device, dtype=torch.float32)
    images = images.mul_(2.0 / 255.0).sub_(1.0).permute(0, 3, 1, 2)
    labels = torch.as_tensor(dataset.targets)[indices].to(device)
    return images, labels

def mixed_precision(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()

def stratified_order(class_indices):
    """Shuffle each class and interleave by fractional position in the epoch."""
    shuffled, positions = [], []
    for indices in class_indices:
        count = indices.numel()
        device = indices.device
        shuffled.append(indices[torch.randperm(count, device=device)])
        ranks = torch.arange(count, device=device)
        positions.append((ranks + torch.rand(count, device=device)) / max(1, count))
    return torch.cat(shuffled)[torch.cat(positions).argsort()]

def validation_views(images):
    if images.is_cuda:
        images = images.to(torch.bfloat16)
    padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
    views = [(images, 2.0), (images.flip((3,)), 2.0)]
    height, width = images.shape[-2:]
    for start in (0, 2):
        crop = padded[:, :, start:start + height, start:start + width]
        crop = crop.contiguous(memory_format=torch.channels_last)
        views.extend(((crop, 1.0), (crop.flip((3,)), 1.0)))
    return views

@torch.inference_mode()
def accuracy(model, views, labels):
    model.eval()
    correct = torch.zeros((), device=labels.device, dtype=torch.int64)
    with mixed_precision(labels.device):
        for start in range(0, len(labels), 512):
            stop = start + 512
            logits = model(views[0][0][start:stop]).float().mul_(views[0][1])
            for images, weight in views[1:]:
                logits.add_(model(images[start:stop]).float(), alpha=weight)
            correct += (logits.argmax(dim=1) == labels[start:stop]).sum()
    model.train()
    return correct.item() / len(labels)

def learning_rate(step):
    if step <= 6:
        return 0.002 * (0.4 + 0.6 * step / 6)
    if step <= 96:
        progress = (step - 6) / 90
        return 0.001 + 0.0005 * (1.0 + math.cos(math.pi * progress))
    progress = min((step - 96) / 224, 1.0)
    return 0.0004 + 0.0003 * (1.0 + math.cos(math.pi * progress))

def validation_interval(step, val_acc):
    if step <= 80:
        return 1 if val_acc >= 0.43 else 3
    if step <= 200:
        return 3 if val_acc >= 0.48 else 6
    return 12

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(train, device)
    val_images, val_labels = subset_tensors(val, device)
    views = validation_views(val_images)
    del val_images
    class_indices = [(train_labels == label).nonzero().flatten() for label in range(10)]

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate(1),
        fused=(device.type == "cuda"),
    )
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    steps, next_validation = 0, 12
    score, val_acc = 10**9, 0.0

    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for indices in order.split(BATCH_SIZE):
            x, y = train_images[indices], train_labels[indices]
            if steps == 0:
                model.initialize_whitening(x)
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip((3,)), x).contiguous(memory_format=torch.channels_last)

            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with mixed_precision(device):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1

            if steps == next_validation or steps == total_steps:
                val_acc = accuracy(model, views, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                next_validation = steps + validation_interval(steps, val_acc)
        if score == steps:
            break

    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()