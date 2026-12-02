"""Train on the fixed CIFAR-10 subset and stop at the first qualifying check."""
from collections import deque
import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
TRANSLATE = 2

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(1 / 255).sub_(0.5)

def augment(padded, indices, pixels):
    device = padded.device
    offsets = torch.randint(0, 2 * TRANSLATE + 1, (2, len(indices)), device=device)
    flip = torch.rand(len(indices), device=device) < 0.5
    rows = pixels[None, :] + offsets[0, :, None]
    cols = torch.where(flip[:, None], 31 - pixels, pixels) + offsets[1, :, None]
    images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return normalize(images)

@torch.inference_mode()
def accuracy(model, images, labels, amp, recent_batches):
    # Refresh BN for this check using only batches already seen by the optimizer.
    saved = [
        (layer, layer.running_mean.clone(), layer.running_var.clone(),
         layer.num_batches_tracked.clone(), layer.momentum)
        for layer in model.modules()
        if isinstance(layer, torch.nn.BatchNorm2d)
    ]
    try:
        model.train()
        for layer, *_ in saved:
            layer.momentum = 0.8
        correct = torch.zeros((), dtype=torch.long, device=images.device)
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=amp):
            # Keep autocast's weight cache separate from the validation pass.
            model(torch.cat(tuple(recent_batches)).contiguous(memory_format=torch.channels_last))
        model.train(False)
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=amp):
            for x, y in zip(images.split(512), labels.split(512)):
                logits = model(x).float() + model(x.flip((3,))).float()
                correct += (logits.argmax(dim=1) == y).sum()
        return correct.item() / len(labels)
    finally:
        for layer, mean, variance, count, momentum in saved:
            layer.running_mean.copy_(mean)
            layer.running_var.copy_(variance)
            layer.num_batches_tracked.copy_(count)
            layer.momentum = momentum
        model.train()

def learning_rate(step):
    if step <= 8:
        return 0.002 * (0.25 + 0.75 * step / 8)
    progress = min(1.0, max(0.0, (step - 80) / 240))
    return 0.0004 + 0.0008 * (1 + math.cos(math.pi * progress))

def orthogonalize(update):
    # Treat the output filters as rows and normalize their singular values.
    matrix = update.flatten(1)
    matrix = matrix / matrix.norm().clamp_min(1e-7)
    for _ in range(5):
        gram = matrix @ matrix.T
        matrix = 3.4445 * matrix + ((-4.775 * gram + 2.0315 * (gram @ gram)) @ matrix)
    return matrix.reshape_as(update) * (0.2 * math.sqrt(matrix.shape[1]))

class HybridOptimizer(torch.optim.AdamW):
    def __init__(self, model):
        conv_weights = []
        other_params = []
        for parameter in model.parameters():
            if parameter.requires_grad:
                if parameter.ndim == 4:
                    conv_weights.append(parameter)
                else:
                    other_params.append(parameter)
        super().__init__(
            other_params, lr=learning_rate(1), betas=(0.9, 0.99), weight_decay=0.01
        )
        self.add_param_group({"params": conv_weights})

    @torch.no_grad()
    def step(self):
        adam_group, conv_group = self.param_groups
        self.param_groups = [adam_group]
        try:
            super().step()
        finally:
            self.param_groups.append(conv_group)

        lr = 5 * adam_group["lr"]
        for weight in conv_group["params"]:
            gradient = weight.grad
            if gradient is None:
                continue
            state = self.state[weight]
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(weight)
            momentum = state["momentum"]
            momentum.mul_(0.9).add_(gradient)
            update = orthogonalize(gradient + 0.9 * momentum)
            weight.mul_(1 - lr * 0.01).add_(update, alpha=-lr)

def should_validate(step):
    if 18 <= step <= 56:
        return True
    if step <= 160:
        return step > 56 and step % 4 == 0
    interval = 10 if step <= 300 else 20
    return step % interval == 0

def stratified_order(labels, class_counts, class_starts):
    # Shuffle within classes, then spread each class evenly over the epoch.
    shuffled = torch.randperm(len(labels), device=labels.device)
    grouped = shuffled[labels[shuffled].argsort(stable=True)]
    classes = labels[grouped]
    ranks = torch.arange(len(labels), device=labels.device) - class_starts[classes]
    positions = (ranks.float() + 0.5) / class_counts[classes]
    return grouped[positions.argsort(stable=True)]

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets)
    train_images, train_labels = images[train.indices], labels[train.indices].to(device)
    val_images = normalize(images[val.indices].to(device))
    val_labels = labels[val.indices].to(device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(normalize(train_images.to(device)))
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (TRANSLATE,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1).contiguous().to(device)
    pixels = torch.arange(32, device=device)

    optimizer = HybridOptimizer(model)
    class_counts = train_labels.bincount(minlength=10)
    class_starts = class_counts.cumsum(dim=0) - class_counts

    recent_batches = deque(maxlen=4)
    steps = 0
    reached = None
    max_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    for _ in range(EPOCHS):
        order = stratified_order(train_labels, class_counts, class_starts)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, pixels)
            recent_batches.append(x)
            y = train_labels[indices]
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1
            if should_validate(steps) or steps == max_steps:
                val_acc = accuracy(model, val_images, val_labels, amp, recent_batches)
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