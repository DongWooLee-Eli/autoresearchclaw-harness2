"""Train on the fixed CIFAR-10 subset and score the fixed validation split."""

import copy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 8
PEAK_LR = 0.0008

def load_split(full, split, device):
    indices = torch.as_tensor(split.indices)
    images = torch.from_numpy(full.data)[indices].to(device, dtype=torch.float32)
    images = images.mul_(1.0 / 255).permute(0, 3, 1, 2)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images, labels

def augment(images, indices):
    # Gather translated and optionally flipped 32 by 32 crops in one operation.
    count = indices.numel()
    device = images.device
    pixels = torch.arange(32, device=device)
    offsets = torch.randint(0, 9, (2, count, 1), device=device)
    flip = torch.rand(count, 1, device=device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    crops = images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

    centers = torch.randint(0, 32, (2, count, 1), device=device)
    erase_rows = (pixels - centers[0]).abs() < 4
    erase_cols = (pixels - centers[1]).abs() < 4
    erase = erase_rows[:, :, None] & erase_cols[:, None, :]
    erase &= torch.rand(count, 1, 1, device=device) < 0.5
    # Vary contrast and channel balance before filling erased pixels.
    contrast = torch.empty(count, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    color_shift = torch.empty(count, 1, 1, 3, device=device).uniform_(-0.15, 0.15)
    crops.mul_(contrast).add_(color_shift)
    return crops.masked_fill_(erase[..., None], 0).permute(0, 3, 1, 2)

def cosine_scale(progress):
    return 0.03 + 0.97 * (1 + math.cos(math.pi * progress)) / 2

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float() + model(x.flip((-1,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = use_cuda and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images)
    padded = F.pad(train_images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    averaged = copy.deepcopy(model).train(False).requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    # Preserve approximately the same second-moment window in images.
    optimizer = torch.optim.AdamW(
        params, lr=PEAK_LR, betas=(0.9, 0.9995), weight_decay=0.014, fused=use_cuda
    )
    average_tensors = [
        target for target, source in zip(averaged.parameters(), model.parameters())
        if source.requires_grad
    ]
    source_tensors = [p.detach() for p in params]
    for target, source in zip(averaged.buffers(), model.buffers()):
        if target.is_floating_point():
            average_tensors.append(target)
            source_tensors.append(source)

    batches_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * batches_per_epoch
    warmup_steps = total_steps // 12
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = torch.zeros((), device=device)
        shuffled = torch.randperm(len(train), device=device)
        for indices in shuffled.tensor_split(batches_per_epoch):
            step += 1
            if step <= warmup_steps:
                lr_scale = 0.1 + 0.9 * step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                lr_scale = cosine_scale(progress)
            optimizer.param_groups[0]["lr"] = PEAK_LR * lr_scale

            x = augment(padded, indices)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                epoch_loss.add_(loss.detach() * indices.numel())
                torch._foreach_lerp_(average_tensors, source_tensors, max(0.00375, 1.0 / step))

        print(f"epoch {epoch + 1} train_loss {epoch_loss.item() / len(train):.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()