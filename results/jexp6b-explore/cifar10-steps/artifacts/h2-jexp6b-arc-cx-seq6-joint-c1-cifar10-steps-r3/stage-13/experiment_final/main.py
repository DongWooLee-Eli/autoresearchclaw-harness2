"""Train on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
TARGET = 0.50
FAILURE_SCORE = 10**9

def subset_tensors(dataset, subset, device):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data).index_select(0, indices)
    labels = torch.tensor(dataset.targets, dtype=torch.long).index_select(0, indices)
    return images.to(device), labels.to(device)

def augmented_batch(images, indices, coordinates):
    count = indices.numel()
    offsets = torch.randint(0, 3, (2, count, 1), device=images.device)
    flip = torch.rand((count, 1), device=images.device) < 0.5
    rows = coordinates + offsets[0]
    columns = torch.where(flip, 31 - coordinates, coordinates) + offsets[1]
    batch = images[indices[:, None, None], rows[:, :, None], columns[:, None, :]]
    return batch.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, inputs, flipped_inputs, labels):
    correct = torch.zeros((), dtype=torch.long, device=inputs.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=inputs.is_cuda):
        for batch, flipped, targets in zip(
            inputs.split(256), flipped_inputs.split(256), labels.split(256)
        ):
            logits = model(batch).float() + model(flipped).float()
            correct += logits.argmax(dim=1).eq(targets).sum()
    return correct.item() / labels.numel()

def learning_rate(step, last_step):
    if step <= 6:
        return 0.0006 + 0.0019 * (step - 1) / 5
    if step <= 24:
        return 0.0025
    if step <= 86:
        progress = (step - 24) / (86 - 24)
        return 0.0009 + 0.0008 * (1.0 + math.cos(math.pi * progress))
    progress = (step - 86) / (last_step - 86)
    return 0.0002 + 0.00035 * (1.0 + math.cos(math.pi * progress))

def train_until_target(model, train_images, train_labels, val_inputs, val_labels):
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters()},
            {"params": model.classifier.parameters()},
        ],
        lr=0.0006,
        betas=(0.9, 0.99),
        weight_decay=0.02,
        fused=train_images.is_cuda,
    )
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.68))
    averaged.train(False)

    device = train_images.device
    coordinates = torch.arange(32, device=device)
    flipped_inputs = val_inputs.flip((3,))
    last_step = EPOCHS * math.ceil(train_labels.numel() / BATCH_SIZE)
    steps = 0
    val_acc = 0.0

    for _ in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            inputs = augmented_batch(train_images, indices, coordinates)
            rate = learning_rate(steps + 1, last_step)
            optimizer.param_groups[0]["lr"] = rate
            optimizer.param_groups[1]["lr"] = 1.25 * rate
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=inputs.is_cuda):
                logits = model(inputs)
                loss = F.cross_entropy(logits.float(), train_labels[indices])
            loss.backward()
            optimizer.step()
            averaged.update_parameters(model)
            steps += 1

            early_check = steps in (20, 24) or 28 <= steps <= 100
            later_check = steps > 100 and steps % 8 == 0
            if early_check or later_check or steps == last_step:
                val_acc = accuracy(averaged, val_inputs, flipped_inputs, val_labels)
                if val_acc >= TARGET:
                    return val_acc, steps

    return val_acc, FAILURE_SCORE

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(full, train, device)
    val_images, val_labels = subset_tensors(full, val, device)

    stats_images = train_images[:1024].float()
    mean = stats_images.mean(dim=(0, 1, 2))
    std = stats_images.std(dim=(0, 1, 2)).clamp_min(1.0)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(((stats_images - mean) / std).permute(0, 3, 1, 2))

    train_inputs = ((train_images.float() - mean) / std).permute(0, 3, 1, 2)
    train_inputs = F.pad(train_inputs, (1, 1, 1, 1), mode="reflect")
    train_inputs = train_inputs.permute(0, 2, 3, 1).contiguous()
    val_inputs = ((val_images.float() - mean) / std).permute(0, 3, 1, 2)
    if device.type == "cuda":
        train_inputs = train_inputs.to(dtype=torch.bfloat16)
        val_inputs = val_inputs.to(dtype=torch.bfloat16)

    val_acc, score = train_until_target(
        model, train_inputs, train_labels, val_inputs, val_labels
    )
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()