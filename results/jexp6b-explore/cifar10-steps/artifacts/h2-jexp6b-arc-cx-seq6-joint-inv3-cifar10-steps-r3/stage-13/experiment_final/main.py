"""Train on the fixed CIFAR-10 subset and stop at the validation target."""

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
TARGET = 0.50

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().div_(255)
    targets = torch.tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images, targets

def stratified_order(class_indices):
    shuffled_classes = []
    positions = []
    for indices in class_indices:
        count = indices.numel()
        device = indices.device
        shuffled_classes.append(indices[torch.randperm(count, device=device)])
        # Give each class one example per equal-width interval of the epoch.
        jitter = torch.rand(count, device=device)
        positions.append((torch.arange(count, device=device) + jitter) / count)
    return torch.cat(shuffled_classes)[torch.cat(positions).argsort()]

@torch.inference_mode()
def accuracy(model, images, targets, use_amp):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), targets.split(256)):
            logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / targets.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    del full, train, val, _
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_x[:512])
    parameters = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=0.003, weight_decay=0.01, fused=device.type == "cuda")
    max_steps = EPOCHS * math.ceil(train_y.numel() / BATCH_SIZE)
    warmup = 12
    steps = 0
    reached = None
    val_acc = 0.0

    class_indices = [torch.where(train_y == label)[0] for label in range(10)]
    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for indices in order.split(BATCH_SIZE):
            x = train_x[indices]
            flip = torch.rand((indices.numel(), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x).contiguous(memory_format=torch.channels_last)
            y = train_y[indices]

            next_step = steps + 1
            if next_step <= warmup:
                scale = next_step / warmup
            else:
                progress = (next_step - warmup) / (max_steps - warmup)
                scale = 0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2
            opt.param_groups[0]["lr"] = 0.003 * scale

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            steps = next_step

            if steps == max_steps or 55 <= steps <= 120 or (steps >= 20 and steps % 5 == 0):
                val_acc = accuracy(model, val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= TARGET:
                    reached = steps
                    break
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()