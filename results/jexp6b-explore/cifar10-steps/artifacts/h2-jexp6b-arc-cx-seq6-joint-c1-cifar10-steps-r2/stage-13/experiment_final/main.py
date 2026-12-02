import json
import math
from time import monotonic

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
VALIDATION_BATCH_SIZE = 256
EPOCHS = 10
PADDING = 2
FAILURE_SCORE = 10**9

def load_subset(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device=device, dtype=torch.float32)
    mean = images.new_tensor([0.4914, 0.4822, 0.4465])
    std = images.new_tensor([0.2470, 0.2435, 0.2616])
    images.div_(255.0).sub_(mean).div_(std)
    labels = torch.tensor([dataset.targets[i] for i in indices], device=device)
    return images, labels

def augment(images, indices, coordinates):
    batch_size = indices.numel()
    offsets = torch.randint(2 * PADDING + 1, (2, batch_size, 1), device=images.device)
    flip = torch.rand((batch_size, 1), device=images.device) < 0.5
    rows = coordinates + offsets[0]
    cols = torch.where(flip, 31 - coordinates, coordinates) + offsets[1]
    crops = images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return crops.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, batches, num_examples, device, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for images, flipped, labels in batches:
            logits = model(images).float() + model(flipped).float()
            correct += (logits.argmax(dim=1) == labels).sum()
    model.train()
    return correct.item() / num_examples

def learning_rate(step, total_steps):
    peak = 0.0025
    if step <= 12:
        return peak * (0.2 + 0.8 * step / 12)
    if step <= 150:
        progress = (step - 12) / (150 - 12)
        return 0.0009 + (peak - 0.0009) * (1 + math.cos(math.pi * progress)) / 2
    progress = (step - 150) / (total_steps - 150)
    return 0.0002 + 0.0007 * (1 + math.cos(math.pi * progress)) / 2

def validation_interval(step, val_acc):
    if step < 40:
        return min(4, 40 - step)
    if step < 110:
        return 1
    if step < 160 and val_acc >= 0.47:
        return 2
    return 8

def main():
    deadline = monotonic() + 280.0
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, unused = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train.indices, device)
    val_images, val_labels = load_subset(full, val.indices, device)
    del full, train, val, unused

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[:1024].permute(0, 3, 1, 2))
    padded_train = F.pad(
        train_images.permute(0, 3, 1, 2), (PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    del train_images
    coordinates = torch.arange(32, device=device)

    val_images = val_images.permute(0, 3, 1, 2)
    if use_amp:
        val_images = val_images.to(torch.bfloat16)
    validation_batches = tuple(zip(
        val_images.split(VALIDATION_BATCH_SIZE),
        val_images.flip(-1).split(VALIDATION_BATCH_SIZE),
        val_labels.split(VALIDATION_BATCH_SIZE),
    ))

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=0.0025,
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    total_steps = EPOCHS * math.ceil(train_labels.numel() / BATCH_SIZE)
    steps = 0
    score = FAILURE_SCORE
    next_validation = 20
    time_limit_reached = False

    for _ in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1, total_steps)
            images = augment(padded_train, indices, coordinates)
            targets = train_labels[indices]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(images).float(), targets)
            loss.backward()
            optimizer.step()
            steps += 1

            if steps == next_validation or steps == total_steps or monotonic() >= deadline:
                val_acc = accuracy(
                    model, validation_batches, val_labels.numel(), device, use_amp
                )
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                if monotonic() >= deadline:
                    time_limit_reached = True
                    break
                next_validation = steps + validation_interval(steps, val_acc)
        if score != FAILURE_SCORE or time_limit_reached:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()