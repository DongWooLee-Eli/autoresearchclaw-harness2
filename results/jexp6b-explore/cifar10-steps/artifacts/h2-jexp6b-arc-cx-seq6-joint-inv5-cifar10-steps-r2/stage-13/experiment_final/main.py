"""Train on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
PEAK_LR = 0.0024

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    images = images.permute(0, 3, 1, 2).div_(127.5).sub_(1.0)
    labels = torch.tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images, labels

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast("cuda", enabled=images.is_cuda):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip(-1)).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def learning_rate_factor(step, total_steps):
    # Reach peak LR early, then reduce update size before the first epoch ends.
    if step < 8:
        return 0.5 + 0.5 * step / 8
    if step < 56:
        progress = (step - 8) / (56 - 8)
        return 0.5 + 0.25 * (1.0 + math.cos(math.pi * progress))
    progress = (step - 56) / (total_steps - 56)
    return 0.05 + 0.225 * (1.0 + math.cos(math.pi * progress))

def make_optimizer(model, fused):
    classifiers = (
        model.classifier, model.early_classifier, model.middle_classifier,
    )
    head_params = [param for head in classifiers for param in head.parameters()]
    head_ids = {id(param) for param in head_params}
    backbone_params = [
        param for param in model.parameters()
        if param.requires_grad and id(param) not in head_ids
    ]
    # The readouts track changing features with a larger LR and shorter memory.
    return torch.optim.AdamW(
        [
            {"params": backbone_params},
            {"params": head_params, "lr": 1.75 * PEAK_LR, "betas": (0.8, 0.99)},
        ],
        lr=PEAK_LR, betas=(0.9, 0.99), weight_decay=0.02, fused=fused,
    )

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    del train, val, full

    model = CNN()
    model.fit_stem(train_images.cpu())
    model = model.to(device=device, memory_format=torch.channels_last)
    optimizer = make_optimizer(model, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=256)
    total_batches = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: learning_rate_factor(step, total_batches),
    )
    steps = 0
    batches = 0
    val_acc = 0.0
    score = 10**9
    next_validation = 20
    for _ in range(EPOCHS):
        indices = torch.randperm(len(train_labels), device=device)
        for batch in indices.split(BATCH_SIZE):
            batches += 1
            x = train_images[batch]
            flip = torch.rand((len(batch), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(x), train_labels[batch])
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                schedule.step()
                steps += 1

            if steps >= next_validation or batches == total_batches:
                val_acc = accuracy(model, val_images, val_labels)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                dense_validation = 30 <= steps < 100 or val_acc >= 0.48
                next_validation = steps + (1 if dense_validation else 5)
        if score != 10**9:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()