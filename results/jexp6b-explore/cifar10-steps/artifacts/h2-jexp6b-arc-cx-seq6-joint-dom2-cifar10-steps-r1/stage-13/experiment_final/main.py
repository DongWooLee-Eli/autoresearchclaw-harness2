"""Train once and score the first full-validation accuracy of at least 50%."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
THRESHOLD = 0.50
FAILURE_SCORE = 10**9
PEAK_LR = 0.002
WARMUP_STEPS = 4
DECAY_END = 450
TRAIN_PAD = 2

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device)
    images = images.permute(0, 3, 1, 2).float().div_(255)
    labels = torch.tensor(full.targets)[indices].to(device)
    return images, labels

def augment(padded, indices, grid, radius):
    device = padded.device
    draw_shape = (indices.numel(), 1, 1)
    span = 2 * radius + 1
    first_offset = TRAIN_PAD - radius
    rows = torch.randint(span, draw_shape, device=device) + first_offset + grid
    flipped = torch.rand(draw_shape, device=device) < 0.5
    columns = torch.where(flipped, 31 - grid, grid)
    columns = torch.randint(span, draw_shape, device=device) + first_offset + columns
    return padded[indices[:, None, None], rows, columns.transpose(1, 2)].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, padded_images, labels, use_cuda):
    model.eval()
    device = padded_images.device
    correct = torch.zeros((), dtype=torch.int64, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
        for padded, y in zip(padded_images.split(256), labels.split(256)):
            center = padded[:, :, 1:33, 1:33].contiguous(memory_format=torch.channels_last)
            logits = model(center).float() + model(center.flip((3,))).float()
            # Give the original views half the weight and the shifted views the rest.
            for offset in (0, 2):
                crop = padded[:, :, offset:offset + 32, offset:offset + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                shifted_logits = model(crop).float() + model(crop.flip((3,))).float()
                logits.add_(shifted_logits, alpha=0.5)
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def should_validate(step, total_steps):
    return 31 <= step <= 120 or step % 5 == 0 or step == total_steps

def stratified_order(labels, class_counts, class_starts):
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    grouped = shuffled[labels[shuffled].argsort(stable=True)]
    classes = labels[grouped]
    ranks = torch.arange(labels.numel(), device=labels.device) - class_starts[classes]
    # Interleave shuffled classes in proportion to their training-set frequencies.
    offsets = torch.rand(class_counts.numel(), device=labels.device)
    positions = (ranks + offsets[classes]) / class_counts[classes]
    return grouped[positions.argsort(stable=True)]

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    class_counts = train_labels.bincount(minlength=10)
    class_starts = class_counts.cumsum(dim=0) - class_counts

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    val_padded = F.pad(val_images, (1, 1, 1, 1), mode="reflect")
    padded = F.pad(train_images, (TRAIN_PAD,) * 4, mode="reflect").permute(0, 2, 3, 1)
    grid = torch.arange(32, device=device).view(1, 32, 1)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=0.01, fused=use_cuda)
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    steps = 0
    val_acc = 0.0
    score = FAILURE_SCORE

    for epoch in range(EPOCHS):
        radius = 1 if epoch == 0 else TRAIN_PAD
        order = stratified_order(train_labels, class_counts, class_starts)
        for indices in order.split(BATCH_SIZE):
            if steps == 0:
                model.fit_stem(train_images[indices])
            step = steps + 1
            warmup = min(1.0, step / WARMUP_STEPS)
            progress = min(1.0, max(0.0, (step - WARMUP_STEPS) / (DECAY_END - WARMUP_STEPS)))
            lr_factor = warmup * (0.2 + 0.4 * (1 + math.cos(math.pi * progress)))
            opt.param_groups[0]["lr"] = PEAK_LR * lr_factor

            x = augment(padded, indices, grid, radius)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), train_labels[indices])
            loss.backward()
            opt.step()
            steps = step

            if should_validate(steps, total_steps):
                val_acc = accuracy(model, val_padded, val_labels, use_cuda)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= THRESHOLD:
                    score = steps
                    break
        if score != FAILURE_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()