"""Train once on the fixed CIFAR-10 subset and score the first 50% result."""

import json
import math

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_data(device):
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    targets = torch.tensor(full.targets)
    train_images = torch.from_numpy(full.data[train.indices]).to(device, dtype=torch.float32)
    val_images = torch.from_numpy(full.data[val.indices]).to(device, dtype=torch.float32)
    mean = train_images.mean(dim=(0, 1, 2), keepdim=True)
    train_images.sub_(mean).div_(64.0)
    val_images.sub_(mean).div_(64.0)
    return (
        train_images.permute(0, 3, 1, 2),
        targets[train.indices].to(device),
        val_images.permute(0, 3, 1, 2),
        targets[val.indices].to(device),
    )

def balanced_order(class_indices):
    # Spread each shuffled class evenly through the epoch at its original frequency.
    indices, positions = [], []
    for group in class_indices:
        count = len(group)
        indices.append(group[torch.randperm(count, device=group.device)])
        ranks = torch.arange(count, device=group.device, dtype=torch.float32)
        positions.append((ranks + torch.rand(count, device=group.device)) / count)
    return torch.cat(indices)[torch.cat(positions).argsort()]

@torch.inference_mode()
def accuracy(model, images, targets):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
        for x, y in zip(images.split(256), targets.split(256)):
            padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
            views = (x, padded[:, :, :-2, :-2], padded[:, :, 2:, 2:])
            logits = 0
            for view, weight in zip(views, (2.0, 1.0, 1.0)):
                view = view.contiguous(memory_format=torch.channels_last)
                logits = logits + weight * (model(view).float() + model(view.flip((3,))).float())
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(targets)

def learning_rate_scale(step):
    warmup = min(1.0, (step + 1) / 4)
    progress = min(1.0, max(0, step - 10) / 25)
    anneal = 0.5 * (1.0 + math.cos(math.pi * progress))
    return warmup * (0.4 + 0.6 * anneal)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    torch.backends.cudnn.allow_tf32 = True
    train_x, train_y, val_x, val_y = load_data(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [*model.stage1.parameters(), *model.stage2.parameters()],
                "lr": 0.0042,
            },
            {
                "params": [*model.stage3.parameters(), *model.head.parameters()],
                "lr": 0.0024,
            },
            {"params": model.patch_head.parameters(), "lr": 0.0045},
        ],
        betas=(0.9, 0.99),
        weight_decay=0.02,
        fused=use_cuda,
    )
    peak_lrs = tuple(group["lr"] for group in optimizer.param_groups)
    steps = 0
    next_eval = 14
    class_indices = tuple((train_y == label).nonzero(as_tuple=True)[0] for label in range(10))
    val_acc = 0.0
    for epoch in range(EPOCHS):
        batches = balanced_order(class_indices).split(BATCH_SIZE)
        for batch_index, indices in enumerate(batches, start=1):
            x = train_x[indices]
            flip = torch.rand(len(indices), 1, 1, 1, device=device) < 0.5
            x = torch.where(flip, x.flip((3,)), x).contiguous(
                memory_format=torch.channels_last
            )
            lr_scale = learning_rate_scale(steps)
            for group, peak_lr in zip(optimizer.param_groups, peak_lrs):
                group["lr"] = peak_lr * lr_scale
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(x), train_y[indices])
            loss.backward()
            optimizer.step()
            steps += 1

            last_batch = epoch == EPOCHS - 1 and batch_index == len(batches)
            if steps == next_eval or last_batch:
                val_acc = accuracy(model, val_x, val_y)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    break
                if steps < 55:
                    next_eval = steps + 1
                elif steps < 100:
                    next_eval = steps + 4
                else:
                    next_eval = steps + 12
        if val_acc >= 0.50:
            break

    reached = steps if val_acc >= 0.50 else None
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()