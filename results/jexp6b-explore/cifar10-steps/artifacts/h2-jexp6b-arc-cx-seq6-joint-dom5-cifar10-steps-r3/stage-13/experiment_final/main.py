"""Train once on the fixed CIFAR-10 split and report the first threshold crossing."""

import json
from copy import deepcopy

import torch
from torch.nn import functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
SHIFT = 2

def load_subset(subset, device):
    images = torch.from_numpy(subset.dataset.data[subset.indices]).to(device)
    targets = torch.tensor([subset.dataset.targets[i] for i in subset.indices], device=device)
    return images.permute(0, 3, 1, 2).float().mul_(1 / 255), targets

def augment(images, indices, grid):
    batch_size = indices.numel()
    offsets = torch.randint(2 * SHIFT + 1, (2, batch_size, 1, 1), device=images.device)
    flip = torch.rand(batch_size, 1, 1, device=images.device) < 0.5
    rows = offsets[0] + grid[:, None]
    columns = offsets[1] + torch.where(flip, 31 - grid, grid)
    return images[indices[:, None, None], rows, columns].permute(0, 3, 1, 2)

def stratified_order(classes, device):
    """Shuffle each class and spread its images evenly across the epoch."""
    queues, positions = [], []
    for indices in classes:
        size = indices.numel()
        queues.append(indices[torch.randperm(size, device=device)])
        ranks = torch.arange(size, device=device, dtype=torch.float32)
        positions.append((ranks + torch.rand(size, device=device)) / size)
    return torch.cat(queues)[torch.cat(positions).argsort()]

@torch.inference_mode()
def accuracy(model, images, targets, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), targets.split(256)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(targets)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(train, device)
    val_x, val_y = load_subset(val, device)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x)
    average = deepcopy(model).requires_grad_(False)
    online_weights = [p.detach() for p in model.parameters() if p.requires_grad]
    average_weights = [
        avg for avg, p in zip(average.parameters(), model.parameters()) if p.requires_grad
    ]
    online_buffers = list(model.buffers())
    average_buffers = list(average.buffers())
    classes = [(train_y == label).nonzero(as_tuple=True)[0] for label in range(10)]
    padded = F.pad(train_x, (SHIFT,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    grid = torch.arange(32, device=device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.0025, weight_decay=0.01
    )

    last_step = EPOCHS * ((len(train) + BATCH_SIZE - 1) // BATCH_SIZE)
    steps, reached = 0, None
    for _ in range(EPOCHS):
        order = stratified_order(classes, device)
        for indices in order.split(BATCH_SIZE):
            steps += 1
            lr_scale = min(steps / 8, max(0.15, 1 - (steps - 8) / 320))
            optimizer.param_groups[0]["lr"] = 0.0025 * lr_scale
            x = augment(padded, indices, grid)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[indices])
            loss.backward()
            optimizer.step()
            # Ramp in averaging so early predictions use the newly learned weights.
            with torch.no_grad():
                torch._foreach_lerp_(average_weights, online_weights, max(0.25, 1 / steps))

            dense_checks = 30 <= steps <= 120
            periodic_check = steps >= 20 and steps % (5 if steps <= 360 else 15) == 0
            if dense_checks or periodic_check or steps == last_step:
                for avg, current in zip(average_buffers, online_buffers):
                    avg.copy_(current)
                val_acc = accuracy(average, val_x, val_y, use_amp)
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