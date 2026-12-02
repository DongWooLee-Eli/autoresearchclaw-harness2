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
FAILURE_SCORE = 10**9
PADDING = 2
PEAK_LR = 0.0025
TAIL_BATCHES = 9

def cache_subset(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[subset.indices].to(device)
    return images, labels

@torch.no_grad()
def training_statistics(images):
    sample = images[::4].float().div_(255)
    mean = sample.mean(dim=(0, 1, 2), keepdim=True)
    std = sample.std(dim=(0, 1, 2), keepdim=True)
    sample.sub_(mean).div_(std)

    patches = F.unfold(sample.permute(0, 3, 1, 2), kernel_size=2, stride=3)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    patches -= patches.mean(dim=0)
    covariance = patches.T @ patches / patches.size(0)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    scales = (eigenvalues.clamp_min(0) + 0.01).rsqrt()
    filters = (eigenvectors.T * scales[:, None]).reshape(12, 3, 2, 2)
    return mean, std, torch.cat((filters, -filters), dim=0)

def normalize(images, mean, std, dtype):
    images = images.float().div_(255).sub_(mean).div_(std)
    return images.to(dtype).permute(0, 3, 1, 2)

def stratified_order(labels, class_counts, class_starts, positions):
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    grouped = shuffled[labels[shuffled].argsort(stable=True)]
    grouped_labels = labels[grouped]
    within_class = positions - class_starts[grouped_labels]
    interleave_keys = (within_class + 0.5) / class_counts[grouped_labels]
    return grouped[interleave_keys.argsort(stable=True)]

def epoch_batches(order, batches_per_epoch):
    tail_count = min(TAIL_BATCHES, batches_per_epoch)
    tail_start = (batches_per_epoch - tail_count) * BATCH_SIZE
    for start in range(0, tail_start, BATCH_SIZE):
        yield order[start:start + BATCH_SIZE]
    yield from order[tail_start:].tensor_split(tail_count)

def augment(padded, indices, coordinates, max_shift):
    batch_size = indices.numel()
    offsets = torch.randint(
        PADDING - max_shift,
        PADDING + max_shift + 1,
        (2, batch_size, 1),
        device=padded.device,
    )
    flipped = torch.rand((batch_size, 1), device=padded.device) < 0.5
    rows = offsets[0] + coordinates
    columns = offsets[1] + torch.where(flipped, 31 - coordinates, coordinates)
    crops = padded[indices[:, None, None], rows[:, :, None], columns[:, None, :]]
    return crops.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, batches, image_count, use_cuda):
    model.train(False)
    correct = batches[0][2].new_zeros(())
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        for images, flipped, labels in batches:
            logits = model(images).float() + model(flipped).float()
            correct += logits.argmax(dim=1).eq(labels).sum()
    model.train()
    return correct.item() / image_count

def learning_rate(step, max_steps):
    if step <= 55:
        return PEAK_LR * min(1.0, step / 10)
    if step <= 110:
        progress = (step - 55) / 55
        return PEAK_LR * (0.75 + 0.25 * math.cos(math.pi * progress))
    progress = (step - 110) / (max_steps - 110)
    return PEAK_LR * (0.5 - 0.35 * progress)

def validation_interval(step, val_acc):
    if step < 50:
        return min(5, 50 - step)
    if step < 115:
        return 1
    return 3 if val_acc >= 0.48 else 10

def main():
    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if use_cuda else torch.float32

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = cache_subset(full, train, device)
    val_images, val_labels = cache_subset(full, val, device)
    mean, std, filters = training_statistics(train_images)

    train_images = normalize(train_images, mean, std, dtype)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    coordinates = torch.arange(32, device=device)

    val_images = normalize(val_images, mean, std, dtype)
    val_flipped = val_images.flip((3,)).contiguous(memory_format=torch.channels_last)
    val_batches = tuple(
        zip(val_images.split(256), val_flipped.split(256), val_labels.split(256))
    )

    class_counts = train_labels.bincount(minlength=10)
    class_starts = class_counts.cumsum(dim=0) - class_counts
    positions = torch.arange(len(train), device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    with torch.no_grad():
        model.whitening.weight.copy_(filters)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=PEAK_LR,
        betas=(0.9, 0.99),
        weight_decay=0.02,
        fused=use_cuda,
    )

    batches_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    max_steps = EPOCHS * batches_per_epoch
    steps = 0
    next_validation = 40
    val_acc = 0.0
    score = FAILURE_SCORE

    for epoch in range(EPOCHS):
        max_shift = 1 if epoch == 0 else PADDING
        order = stratified_order(train_labels, class_counts, class_starts, positions)
        for indices in epoch_batches(order, batches_per_epoch):
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1, max_steps)
            images = augment(padded, indices, coordinates, max_shift)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(images), train_labels[indices])
            loss.backward()
            optimizer.step()
            steps += 1

            if steps == next_validation or steps == max_steps:
                val_acc = accuracy(model, val_batches, len(val), use_cuda)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                next_validation = steps + validation_interval(steps, val_acc)

        if score != FAILURE_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()