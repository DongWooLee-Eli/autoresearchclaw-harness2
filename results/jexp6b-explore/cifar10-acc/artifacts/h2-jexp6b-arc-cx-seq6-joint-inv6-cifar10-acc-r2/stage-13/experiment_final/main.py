"""Train on the fixed CIFAR-10 subset and score the validation split."""

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PAD = 4

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device, dtype=torch.float32)
    images = images.permute(0, 3, 1, 2).mul_(1 / 255)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images, labels

@torch.no_grad()
def whitening_filters(images):
    patches = F.unfold(images, kernel_size=2, stride=4)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    patches = patches - patches.mean(dim=0)
    covariance = (patches.T @ patches) / patches.size(0)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

def augment(padded, indices, pixels):
    device = padded.device
    count = indices.numel()
    top, left = torch.randint(2 * PAD + 1, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    rows = top + pixels.view(1, 32, 1)
    cols = left + torch.where(flip, 31 - pixels, pixels)
    images = padded[indices.view(-1, 1, 1), rows, cols]

    center_y, center_x = torch.randint(32, (2, count, 1, 1), device=device)
    cutout = (pixels.view(1, 32, 1) - center_y).abs() < 5
    cutout = cutout & ((pixels - center_x).abs() < 5)
    cutout = cutout & (torch.rand((count, 1, 1), device=device) < 0.5)
    return images.masked_fill_(cutout.unsqueeze(-1), 0).permute(0, 3, 1, 2)

def precision(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()

def ema_average(average, current, _):
    if average.is_floating_point():
        return average.lerp(current, 0.01)
    return current

@torch.inference_mode()
def accuracy(model, final_model, images, labels):
    model.eval()
    final_model.eval()
    correct = torch.zeros(3, dtype=torch.long, device=images.device)
    offsets = ((0, 2), (4, 2), (2, 0), (2, 4))
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2,) * 4, mode="reflect")
        with precision(images.device):
            flip_logits = model(x).float() + model(x.flip(-1)).float()
            final_logits = final_model(x).float() + final_model(x.flip(-1)).float()
            logits = 2 * flip_logits
            for i, (row, col) in enumerate(offsets):
                view = padded[:, :, row:row + 32, col:col + 32]
                if i >= 2:
                    view = view.flip(-1)
                logits += model(view.contiguous(memory_format=torch.channels_last)).float()
        correct[0] += (flip_logits.argmax(1) == y).sum()
        correct[1] += (logits.argmax(1) == y).sum()
        correct[2] += (final_logits.argmax(1) == y).sum()
    return (correct / labels.numel()).tolist()

def lr_multiplier(step, steps_per_epoch):
    progress = step / steps_per_epoch
    if progress < 0.8:
        return 0.125 + 0.875 * progress / 0.8
    if progress < 3:
        return 1.0
    decay = (progress - 3) / (EPOCHS - 3)
    return 0.12 + 0.88 * (1 + math.cos(math.pi * decay)) / 2

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    padded = F.pad(train_x, (PAD,) * 4, mode="reflect").permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    filters = whitening_filters(train_x)
    model = CNN(filters.cpu()).to(device=device, memory_format=torch.channels_last)
    averaged = AveragedModel(model, avg_fn=ema_average, use_buffers=True)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.001, weight_decay=0.02
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_multiplier(step, steps_per_epoch)
    )
    for epoch in range(EPOCHS):
        report = epoch in (4, EPOCHS - 1)
        if report:
            train_correct = torch.zeros((), dtype=torch.long, device=device)
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(steps_per_epoch):
            x = augment(padded, indices, pixels)
            targets = train_y[indices]
            optimizer.zero_grad(set_to_none=True)
            with precision(device):
                logits = model(x)
                loss = F.cross_entropy(logits, targets, label_smoothing=0.05)
            if report:
                train_correct += (logits.detach().argmax(1) == targets).sum()
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= 2:
                averaged.update_parameters(model)
        if report:
            train_acc = train_correct.item() / len(train)
            print(f"epoch {epoch + 1} augmented training accuracy = {train_acc:.4f}")

    flip_acc, val_acc, final_flip_acc = accuracy(averaged, model, val_x, val_y)
    print(f"final weights flip-only accuracy = {final_flip_acc:.4f}")
    print(f"flip-only accuracy = {flip_acc:.4f}")
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()