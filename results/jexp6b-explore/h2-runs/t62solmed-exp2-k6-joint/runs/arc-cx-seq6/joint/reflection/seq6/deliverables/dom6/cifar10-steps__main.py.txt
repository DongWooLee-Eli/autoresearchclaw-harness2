"""Train once on the fixed CIFAR-10 split and report the first passing step."""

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
TARGET = 0.50
FAILURE_SCORE = 10**9

def split_tensors(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().div_(255)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[subset.indices].to(device)
    return images, labels

def whitened_basis(images, size, components):
    patches = F.unfold(images, kernel_size=size, stride=2)
    patches = patches.transpose(1, 2).reshape(-1, 3 * size * size)
    patches = patches - patches.mean(dim=0)
    covariance = (patches.T @ patches) / patches.size(0)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
    scales = eigenvalues[-components:].clamp_min(0).add(0.025).rsqrt()
    return (eigenvectors[:, -components:].T * scales[:, None]).reshape(
        components, 3, size, size
    )

@torch.no_grad()
def patch_filters(images):
    sample = images[:1024].contiguous()
    fine = F.pad(whitened_basis(sample, 2, 12), (1, 1, 1, 1))
    wide = whitened_basis(sample, 4, 16)
    # A single convolution applies both scales at the same spatial locations.
    filters = torch.cat((fine, -fine, wide, -wide), dim=0)
    return filters.to(device=images.device, memory_format=torch.channels_last)

def stratified_order(class_indices):
    """Interleave independently shuffled classes in proportion to their sizes."""
    indices, positions = [], []
    for group in class_indices:
        count = group.numel()
        device = group.device
        indices.append(group[torch.randperm(count, device=device)])
        ranks = torch.arange(count, device=device)
        positions.append((ranks + torch.rand(count, device=device)) / count)
    return torch.cat(indices)[torch.cat(positions).argsort()]

@torch.no_grad()
def update_averaged_model(averaged, model):
    # Keep the average responsive during the first epoch.
    torch._foreach_lerp_(list(averaged.parameters()), list(model.parameters()), 0.4)
    # Copy the running statistics from the training model.
    for dst, src in zip(averaged.buffers(), model.buffers()):
        dst.copy_(src)

def crop_offsets(batch_size, step, device):
    # Keep early examples centered while the model learns coarse spatial cues.
    radius = int(step >= 12) + int(step >= 48)
    return torch.randint(-radius, radius + 1, (2, batch_size, 1, 1), device=device) + 2

@torch.inference_mode()
def accuracy(model, images, flipped_images, labels, use_amp):
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, flipped_x, y in zip(images.split(512), flipped_images.split(512), labels.split(512)):
            logits = model(x).float() + model(flipped_x).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def learning_rate(step):
    peak = 0.002
    if step <= 8:
        return peak * (0.25 + 0.75 * step / 8)
    progress = min((step - 8) / 392, 1.0)
    return peak * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress)))

def report(val_acc, reached):
    score = reached if reached is not None else FAILURE_SCORE
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = split_tensors(full, train, device)
    val_x, val_y = split_tensors(full, val, device)
    del train, val, _, full

    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    model = CNN(patch_filters(train_x)).to(device=device, memory_format=torch.channels_last)
    if use_amp:
        torch.backends.cudnn.allow_tf32 = True
        val_x = val_x.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    else:
        val_x = val_x.contiguous(memory_format=torch.channels_last)

    flipped_val_x = val_x.flip(-1)
    averaged = deepcopy(model).requires_grad_(False).train(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    padded = F.pad(train_x, (2, 2, 2, 2), mode="reflect").permute(0, 2, 3, 1).contiguous()
    num_train = train_y.numel()
    del train_x

    class_indices = [(train_y == label).nonzero(as_tuple=True)[0] for label in range(10)]
    pixels = torch.arange(32, device=device)
    steps = 0
    max_steps = EPOCHS * math.ceil(num_train / BATCH_SIZE)
    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for ids in order.split(BATCH_SIZE):
            batch_size = ids.numel()
            offsets = crop_offsets(batch_size, steps + 1, device)
            flip = torch.rand((batch_size, 1, 1), device=device) < 0.5
            rows = pixels[None, :, None] + offsets[0]
            cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
            x = padded[ids[:, None, None], rows, cols].permute(0, 3, 1, 2)
            y = train_y[ids]

            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1
            update_averaged_model(averaged, model)

            interval = 5 if steps <= 150 else 10
            if 20 <= steps <= 75 or (steps > 75 and steps % interval == 0) or steps == max_steps:
                val_acc = accuracy(averaged, val_x, flipped_val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}", flush=True)
                if val_acc >= TARGET:
                    report(val_acc, steps)
                    return

    report(val_acc, None)

if __name__ == "__main__":
    main()