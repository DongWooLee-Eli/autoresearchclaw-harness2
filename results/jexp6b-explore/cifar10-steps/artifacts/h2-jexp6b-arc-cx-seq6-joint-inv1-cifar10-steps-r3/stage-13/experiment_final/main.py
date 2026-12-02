"""Train on the fixed CIFAR-10 subset and stop at the first qualifying check."""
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

@torch.no_grad()
def whitening_filters(images):
    patches = F.unfold(images.contiguous(), kernel_size=2, stride=3)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    patches -= patches.mean(dim=0)
    covariance = patches.T @ patches / (patches.shape[0] - 1)
    values, vectors = torch.linalg.eigh(covariance.cpu())
    filters = vectors.T * (values.clamp_min(0) + 0.001).rsqrt()[:, None]
    return torch.cat((filters, -filters), dim=0).reshape(24, 3, 2, 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), device=labels.device, dtype=torch.long)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def interleaved_order(class_indices):
    groups, positions = [], []
    for indices in class_indices:
        count = indices.numel()
        if count == 0:
            continue
        device = indices.device
        groups.append(indices[torch.randperm(count, device=device)])
        # Spread each class across the epoch in proportion to its frequency.
        slot = torch.arange(count, device=device) + torch.rand(count, device=device)
        positions.append(slot / count)
    return torch.cat(groups)[torch.cat(positions).argsort()]

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    pixels = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets)

    def load_subset(subset):
        indices = torch.tensor(subset.indices)
        images = pixels[indices].permute(0, 3, 1, 2)
        images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
        return images.div_(255), labels[indices].to(device)

    train_x, train_y = load_subset(train)
    val_x, val_y = load_subset(val)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean)
    val_x.sub_(mean)
    filters = whitening_filters(train_x)
    model = CNN(filters).to(device=device, memory_format=torch.channels_last)
    del pixels, labels, full, train, val, _
    averaged_model = deepcopy(model).requires_grad_(False)
    live_tensors = [*model.parameters(), *(b for b in model.buffers() if b.is_floating_point())]
    averaged_tensors = [
        *averaged_model.parameters(),
        *(b for b in averaged_model.buffers() if b.is_floating_point()),
    ]
    class_indices = [(train_y == label).nonzero(as_tuple=True)[0] for label in range(10)]

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, betas=(0.9, 0.99), weight_decay=0.01,
        fused=device.type == "cuda",
    )
    steps = 0
    next_check = 15
    total_steps = EPOCHS * math.ceil(len(train_y) / BATCH_SIZE)
    val_acc = 0.0
    reached = None

    for _ in range(EPOCHS):
        for indices in interleaved_order(class_indices).split(BATCH_SIZE):
            x, y = train_x[indices], train_y[indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x).contiguous(memory_format=torch.channels_last)

            update = steps + 1
            warmup = min(1.0, 0.25 + 0.75 * update / 12)
            decay = (1.0 + max(0, update - 30) / 80.0) ** -0.5
            optimizer.param_groups[0]["lr"] = 0.003 * warmup * decay
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1
            with torch.no_grad():
                weight = max(0.25, 1.0 / steps)
                torch._foreach_lerp_(averaged_tensors, live_tensors, weight)

            if steps == next_check or steps == total_steps:
                val_acc = accuracy(averaged_model, val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                near_threshold = val_acc >= 0.46 and steps < 150
                next_check = steps + (1 if near_threshold else 5)
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached else 10**9}")

if __name__ == "__main__":
    main()