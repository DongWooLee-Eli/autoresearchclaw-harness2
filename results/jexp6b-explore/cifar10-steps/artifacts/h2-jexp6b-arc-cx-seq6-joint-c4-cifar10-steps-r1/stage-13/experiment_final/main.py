"""Train on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""

import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split

from model import CNN
from optimizer import ConvMuon

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device).float()
    images = images.permute(0, 3, 1, 2)
    images.mul_(1 / 127.5).sub_(1)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images, labels

def stratified_order(class_indices, device):
    # Independently shuffle each class, then interleave their proportional ranks.
    phases = torch.rand(len(class_indices), device=device)
    shuffled_classes = []
    ranks = []
    for label, indices in enumerate(class_indices):
        count = indices.numel()
        shuffled_classes.append(indices[torch.randperm(count, device=device)])
        ranks.append((torch.arange(count, device=device) + phases[label]) / count)
    return torch.cat(shuffled_classes)[torch.cat(ranks).argsort()]

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x) + model(x.flip((3,)))
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def main():
    from torchvision.datasets import CIFAR10

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    x_train, y_train = load_subset(full, train, device)
    x_val, y_val = load_subset(full, val, device)
    del train, val, _, full

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.init_whitening(x_train[:256])
    opt = ConvMuon(model.parameters(), fused=device.type == "cuda")

    total_steps = EPOCHS * math.ceil(y_train.numel() / BATCH_SIZE)
    steps = 0
    reached = None
    val_acc = 0.0
    next_eval = 20
    class_indices = [(y_train == label).nonzero().flatten() for label in range(10)]
    for _ in range(EPOCHS):
        order = stratified_order(class_indices, device)
        for indices in order.split(BATCH_SIZE):
            x = x_train[indices].contiguous(memory_format=torch.channels_last)
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip((3,)), x)
            steps += 1
            warmup = min(steps / 5, 1.0)
            progress = min(max(steps - 12, 0) / 32, 1.0)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = warmup * (0.001 + 0.0035 * cosine)
            opt.conv_lr = warmup * (0.006 + 0.018 * cosine)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y_train[indices])
            loss.backward()
            opt.step()

            if steps == next_eval or steps == total_steps:
                val_acc = accuracy(model, x_val, y_val, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                if 22 <= steps < 60 or (val_acc >= 0.465 and steps < 110):
                    next_eval = steps + 1
                elif steps < 22:
                    next_eval = 22
                elif val_acc >= 0.40:
                    next_eval = steps + (2 if steps < 110 else 5)
                else:
                    next_eval = steps + 10
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()