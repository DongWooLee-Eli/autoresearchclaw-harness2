"""Train once and measure when validation accuracy first reaches 50%."""
import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10

def subset_tensors(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device=device, dtype=torch.float32)
    labels = torch.tensor(full.targets)[indices].to(device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augment(padded, indices):
    batch = padded[indices]
    device = batch.device
    size = padded.shape[1] - 4
    pixels = torch.arange(size, device=device)
    offsets = torch.randint(5, (2, len(indices), 1), device=device)
    flipped = torch.rand((len(indices), 1), device=device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flipped, size - 1 - pixels, pixels)
    return batch[
        torch.arange(len(indices), device=device)[:, None, None],
        rows[:, :, None],
        cols[:, None, :],
    ].permute(0, 3, 1, 2)

def stratified_order(class_members):
    device = class_members[0].device
    phases = torch.rand(len(class_members), device=device)
    shuffled, positions = [], []
    for members, phase in zip(class_members, phases):
        count = members.numel()
        shuffled.append(members[torch.randperm(count, device=device)])
        # Evenly spread this class through the epoch, including the tail batch.
        positions.append((torch.arange(count, device=device) + phase) / max(count, 1))
    return torch.cat(shuffled)[torch.cat(positions).argsort()]

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def learning_rate(step):
    if step <= 8:
        return 0.0025 * (0.2 + 0.8 * step / 8)
    progress = min(1.0, max(0.0, (step - 18) / 65))
    return 0.0005 + 0.002 * (1 + math.cos(math.pi * progress)) / 2

def make_optimizer(model, device):
    groups = [
        {
            "params": [*model.stage1.parameters(), *model.stage2.parameters(),
                       *model.stage3.parameters()],
            "lr_scale": 1.0,
        },
        {"params": model.classifier.parameters(), "lr_scale": 0.65},
        {
            "params": [*model.patch_classifier.parameters(),
                       *model.texture_classifier.parameters()],
            "lr_scale": 1.6,
        },
    ]
    return torch.optim.AdamW(
        groups, lr=learning_rate(1), betas=(0.9, 0.99),
        weight_decay=0.01, fused=device.type == "cuda",
    )

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000],
                                 generator=torch.Generator().manual_seed(0))
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x[:1024])
    padded = F.pad(train_x, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1)
    opt = make_optimizer(model, device)

    steps = 0
    reached = None
    val_acc = 0.0
    next_check = 18
    class_members = [(train_y == label).nonzero(as_tuple=True)[0] for label in range(10)]
    for epoch in range(EPOCHS):
        order = stratified_order(class_members)
        for batch_index, indices in enumerate(order.split(BATCH_SIZE)):
            x = augment(padded, indices)
            base_lr = learning_rate(steps + 1)
            for group in opt.param_groups:
                group["lr"] = base_lr * group["lr_scale"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[indices])
            loss.backward()
            opt.step()
            steps += 1

            final_batch = epoch == EPOCHS - 1 and (batch_index + 1) * BATCH_SIZE >= len(train_y)
            if steps == next_check or final_batch:
                val_acc = accuracy(model, val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                if steps < 60:
                    interval = 1
                elif steps < 120:
                    interval = 3
                else:
                    interval = 10
                next_check = steps + interval
        if reached is not None:
            break

    score = reached if reached is not None else 10**9
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()