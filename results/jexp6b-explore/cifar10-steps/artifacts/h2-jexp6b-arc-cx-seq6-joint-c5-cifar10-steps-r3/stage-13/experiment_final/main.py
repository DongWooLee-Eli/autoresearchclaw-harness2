import json
import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
TARGET_ACCURACY = 0.50

def load_split(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device=device, dtype=torch.float32)
    labels = torch.tensor(full.targets)[indices].to(device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def stratified_order(labels, class_starts):
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    shuffled_labels = labels[shuffled]
    grouped = shuffled_labels.argsort(stable=True)
    positions = torch.arange(labels.numel(), device=labels.device)
    # Interleave the independently shuffled classes by rank within each class.
    ranks = torch.empty_like(positions)
    ranks[grouped] = positions - class_starts[shuffled_labels[grouped]]
    return shuffled[ranks.argsort(stable=True)]

def augment(padded, indices, grid):
    device = padded.device
    count = indices.numel()
    offsets = torch.randint(5, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    rows = grid.view(1, 32, 1) + offsets[0]
    cols = torch.where(flip, 31 - grid, grid) + offsets[1]
    return padded[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, padded_images, labels, amp):
    model.train(False)
    correct = torch.zeros((), device=padded_images.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for padded, y in zip(padded_images.split(512), labels.split(512)):
            center = padded[:, :, 1:33, 1:33]
            logits = 2 * (model(center).float() + model(center.flip((3,))).float())
            for row, col in ((0, 0), (0, 2), (2, 0), (2, 2)):
                view = padded[:, :, row:row + 32, col:col + 32]
                logits += model(view).float() + model(view.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def learning_rate(step):
    if step <= 10:
        return 0.002 * (0.25 + 0.75 * step / 10)
    progress = min(1.0, max(0, step - 30) / 65)
    return 0.00035 + 0.00165 * (1 + math.cos(math.pi * progress)) / 2

def head_lr_multiplier(step):
    progress = min(1.0, max(0, step - 12) / 36)
    return 1.0 + 0.8 * (1 + math.cos(math.pi * progress)) / 2

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:
        raise RuntimeError("Training requires torchvision with CIFAR10 support.") from exc
    try:
        from model import CNN
    except ImportError as exc:
        raise RuntimeError("Training requires CNN from the companion model.py file.") from exc

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_split(full, train, device)
    val_x, val_y = load_split(full, val, device)
    class_counts = train_y.bincount(minlength=10)
    class_starts = class_counts.cumsum(0) - class_counts
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).mul_(4)
    val_x.sub_(mean).mul_(4)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_x)
    padded = F.pad(train_x, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    val_x = F.pad(val_x, (1, 1, 1, 1), mode="reflect")
    grid = torch.arange(32, device=device)
    if amp:
        padded = padded.to(torch.bfloat16)
        val_x = val_x.to(torch.bfloat16)

    head_parameters = [
        p for head in (model.head, model.spatial_head, model.detail_head)
        for p in head.parameters()
    ]
    head_ids = {id(p) for p in head_parameters}
    feature_parameters = [
        p for p in model.parameters() if p.requires_grad and id(p) not in head_ids
    ]
    opt = torch.optim.AdamW(
        [{"params": feature_parameters}, {"params": head_parameters}],
        lr=0.002, betas=(0.9, 0.99), weight_decay=0.01, fused=True if amp else None,
    )
    averaged = deepcopy(model).requires_grad_(False)
    averaged.train(False)
    weight_pairs = [
        (avg.detach(), current.detach())
        for avg, current in zip(averaged.parameters(), model.parameters())
        if current.requires_grad
    ]
    avg_weights, live_weights = zip(*weight_pairs)
    buffer_pairs = tuple(zip(averaged.buffers(), model.buffers()))

    steps, reached, val_acc = 0, None, 0.0
    next_check = 22
    final_step = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    for _ in range(EPOCHS):
        order = stratified_order(train_y, class_starts)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, grid)
            step = steps + 1
            rate = learning_rate(step)
            opt.param_groups[0]["lr"] = rate
            opt.param_groups[1]["lr"] = rate * head_lr_multiplier(step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), train_y[indices])
            loss.backward()
            opt.step()
            steps += 1
            with torch.no_grad():
                torch._foreach_lerp_(avg_weights, live_weights, max(0.30, 1 / steps))

            if steps == next_check or steps == final_step:
                # Running statistics are already averaged by batch normalization.
                for avg, current in buffer_pairs:
                    avg.copy_(current)
                val_acc = accuracy(averaged, val_x, val_y, amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET_ACCURACY:
                    reached = steps
                    break
                if (val_acc >= 0.45 or 22 <= steps <= 75) and steps < 100:
                    next_check = steps + 1
                else:
                    next_check = steps + 10
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()