"""Train on the fixed CIFAR-10 subset and stop at the first passing validation."""

import copy
import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10

def subset_tensors(dataset, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].permute(0, 3, 1, 2)
    labels = torch.tensor(dataset.targets)[indices]
    return images.to(device, memory_format=torch.channels_last), labels.to(device)

def balanced_order(groups):
    indices = []
    priorities = []
    for group in groups:
        size = group.numel()
        indices.append(group[torch.randperm(size, device=group.device)])
        ranks = torch.arange(size, device=group.device)
        jitter = torch.rand(size, device=group.device)
        priorities.append((ranks + jitter) / max(size, 1))
    return torch.cat(indices)[torch.cat(priorities).argsort()]

@torch.inference_mode()
def accuracy(model, batches, use_cuda):
    model.train(False)
    correct = torch.zeros((), dtype=torch.int64, device=batches[0][2].device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        for images, flipped, labels in batches:
            logits = model(images).float() + model(flipped).float()
            correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / sum(labels.numel() for _, _, labels in batches)

def floating_state(model):
    buffers = [
        value for name, value in model.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    ]
    return [*model.parameters(), *buffers]

def main():
    try:
        import torchvision
    except (ImportError, RuntimeError, OSError) as error:
        raise RuntimeError(
            "Training requires torchvision compatible with the installed PyTorch."
        ) from error

    try:
        from model import CNN
    except ModuleNotFoundError as error:
        if error.name != "model":
            raise
        raise RuntimeError("Place the project model.py next to main.py.") from error

    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(full, train, device)
    val_images, val_labels = subset_tensors(full, val, device)
    val_images = val_images.float().mul_(2.0 / 255).sub_(1.0)
    if use_cuda:
        val_images = val_images.to(torch.bfloat16)
    val_batches = list(zip(
        val_images.split(512), val_images.flip(-1).split(512), val_labels.split(512)
    ))
    groups = [(train_labels == label).nonzero(as_tuple=True)[0] for label in range(10)]
    pixels = torch.arange(32, device=device)

    model = CNN().to(device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    averaged = copy.deepcopy(model).requires_grad_(False).train(False)
    live_state = floating_state(model)
    averaged_state = floating_state(averaged)
    feature_params = [
        param for name, param in model.named_parameters()
        if not name.startswith("classifier.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": feature_params, "lr_scale": 1.0},
            {"params": model.classifier.parameters(), "lr_scale": 0.65},
        ],
        lr=0.0025, betas=(0.9, 0.95), weight_decay=0.01, fused=use_cuda,
    )
    steps = 0
    score = 10**9
    val_acc = 0.0
    next_eval = 5
    max_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)

    model.train()
    for _ in range(EPOCHS):
        order = balanced_order(groups)
        for indices in order.split(BATCH_SIZE):
            size = indices.numel()
            images = train_images[indices].permute(0, 2, 3, 1)
            shifts = torch.randint(-1, 2, (2, size, 1), device=device)
            rows = pixels + shifts[0]
            cols = pixels + shifts[1]
            flip = torch.rand((size, 1), device=device) < 0.5
            cols = torch.where(flip, 31 - cols, cols)
            rows = torch.minimum(rows.abs(), 62 - rows)
            cols = torch.minimum(cols.abs(), 62 - cols)
            batch = torch.arange(size, device=device)[:, None, None]
            images = images[batch, rows[:, :, None], cols[:, None, :]]
            images = images.permute(0, 3, 1, 2).float().mul_(2.0 / 255).sub_(1.0)
            labels = train_labels[indices]

            steps += 1
            warmup = min(steps / 5, 1.0)
            progress = min(max(steps - 12, 0) / 44, 1.0)
            decay = 0.5 + 0.5 * math.cos(math.pi * progress)
            lr = warmup * (0.0009 + 0.0016 * decay)
            for group in optimizer.param_groups:
                group["lr"] = lr * group["lr_scale"]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                blend = max(0.3, 2.0 / (steps + 1))
                torch._foreach_lerp_(averaged_state, live_state, blend)

            if steps == next_eval or steps == max_steps:
                val_acc = accuracy(averaged, val_batches, use_cuda)
                diagnostic = ""
                if steps % 5 == 0 or val_acc >= 0.50:
                    live_acc = accuracy(model, val_batches, use_cuda)
                    diagnostic = f" live_acc {live_acc:.4f}"
                    model.train()
                print(
                    f"step {steps} train_loss {loss.item():.4f} "
                    f"val_acc {val_acc:.4f}{diagnostic}"
                )
                if val_acc >= 0.50:
                    score = steps
                    break
                interval = 1 if 20 <= steps < 110 else 5
                next_eval = steps + interval
        if score != 10**9:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()