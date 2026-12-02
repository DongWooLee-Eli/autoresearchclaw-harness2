import json
import math
import time

START = time.monotonic()

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
VALIDATION_BATCH_SIZE = 256
THRESHOLD = 0.50
FAILURE_SCORE = 10**9
TIME_BUDGET = 280

def load_subset(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device, dtype=torch.float32)
    targets = torch.as_tensor(dataset.targets, dtype=torch.long)[indices].to(device)
    return images.permute(0, 3, 1, 2).div_(255), targets

def augment(padded_images, indices, coordinates):
    size = indices.numel()
    shifts = torch.randint(0, 5, (2, size, 1, 1), device=indices.device)
    flip = torch.rand((size, 1, 1), device=indices.device) < 0.5
    rows = coordinates.view(1, 32, 1) + shifts[0]
    columns = coordinates.view(1, 1, 32)
    columns = torch.where(flip, 31 - columns, columns) + shifts[1]
    return padded_images[indices[:, None, None], rows, columns].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, batches, device, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=device)
    count = 0
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        for images, flipped, targets in batches:
            logits = model(images).float() + model(flipped).float()
            correct += (logits.argmax(dim=1) == targets).sum()
            count += targets.numel()
    model.train()
    return correct.item() / count

def learning_rate(step):
    peak = 0.002
    if step <= 8:
        return peak * (0.25 + 0.75 * step / 8)
    progress = min(1.0, max(0.0, (step - 80) / 400))
    return peak * (0.2 + 0.8 * (1 + math.cos(math.pi * progress)) / 2)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_amp = use_cuda and torch.cuda.is_bf16_supported()
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, validation, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train.indices, device)
    val_x, val_y = load_subset(full, validation.indices, device)

    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)

    model = CNN(train_x).to(device=device, memory_format=torch.channels_last)
    padded_images = F.pad(train_x, (2, 2, 2, 2), mode="reflect")
    padded_images = padded_images.permute(0, 2, 3, 1).contiguous()
    coordinates = torch.arange(32, device=device)
    val_batches = [
        (images, images.flip((3,)), targets)
        for images, targets in zip(
            val_x.split(VALIDATION_BATCH_SIZE), val_y.split(VALIDATION_BATCH_SIZE)
        )
    ]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.02, fused=use_cuda
    )

    steps = 0
    last_check = 0
    val_acc = 0.0
    score = FAILURE_SCORE
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    deadline = START + TIME_BUDGET

    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            if time.monotonic() >= deadline:
                break

            images = augment(padded_images, indices, coordinates)
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                loss = F.cross_entropy(model(images), train_y[indices])
            loss.backward()
            optimizer.step()
            steps += 1

            interval = 5
            if val_acc >= 0.475:
                interval = 1
            elif val_acc >= 0.45:
                interval = 2
            if steps == total_steps or (steps >= 20 and steps - last_check >= interval):
                val_acc = accuracy(model, val_batches, device, use_amp)
                last_check = steps
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= THRESHOLD:
                    score = steps
                    break

        if score != FAILURE_SCORE or time.monotonic() >= deadline:
            break

    if score == FAILURE_SCORE and (steps != last_check or last_check == 0):
        val_acc = accuracy(model, val_batches, device, use_amp)
        if val_acc >= THRESHOLD:
            score = steps

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()