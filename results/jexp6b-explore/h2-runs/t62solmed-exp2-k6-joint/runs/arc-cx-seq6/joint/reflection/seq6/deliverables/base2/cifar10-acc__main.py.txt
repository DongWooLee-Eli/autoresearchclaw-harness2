"""Train one CIFAR-10 classifier and score the fixed validation split."""

from copy import deepcopy

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25

def load_subset(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[subset.indices].to(device)
    return images.permute(0, 3, 1, 2), labels

@torch.no_grad()
def whitening_filters(images):
    patches = F.unfold(images[:1024].contiguous(), kernel_size=2, stride=2)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    patches = patches - patches.mean(dim=0)
    covariance = patches.T @ patches / (patches.shape[0] - 1)
    values, vectors = torch.linalg.eigh(covariance)
    filters = (vectors * (values.clamp_min(0) + 0.005).rsqrt()).T
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

def rotate_and_scale(images):
    count = images.shape[0]
    device = images.device
    angle = torch.empty(count, device=device).uniform_(-0.21, 0.21)
    scale = torch.empty(count, device=device).uniform_(0.88, 1.12)
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    zero = torch.zeros_like(angle)
    theta = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    inputs = images.permute(0, 3, 1, 2)
    grid = F.affine_grid(theta.reshape(count, 2, 3), inputs.shape, align_corners=False)
    transformed = F.grid_sample(
        inputs, grid, mode="bicubic", padding_mode="reflection", align_corners=False
    )
    return transformed.permute(0, 2, 3, 1)

def augment(padded, indices, rows, cols, use_affine, cutout_probability, late):
    device = padded.device
    shape = (indices.numel(), 1, 1)
    radius = 2 if late else 4
    top = torch.randint(4 - radius, 5 + radius, shape, device=device)
    left = torch.randint(4 - radius, 5 + radius, shape, device=device)
    flip = torch.rand(shape, device=device) < 0.5
    source_cols = torch.where(flip, 31 - cols, cols)
    images = padded[indices[:, None, None], top + rows, left + source_cols]
    if use_affine:
        images = rotate_and_scale(images)

    jitter = 0.08 if late else 0.15
    contrast = torch.empty((*shape, 1), device=device).uniform_(1 - jitter, 1 + jitter)
    offset = torch.empty((*shape, 3), device=device).uniform_(-jitter, jitter)
    images = images * contrast + offset

    if cutout_probability:
        dy = rows - torch.randint(0, 32, shape, device=device)
        dx = cols - torch.randint(0, 32, shape, device=device)
        erase = (dy >= -4) & (dy < 4) & (dx >= -4) & (dx < 4)
        erase &= torch.rand(shape, device=device) < cutout_probability
        images = images.masked_fill(erase[..., None], 0)
    return images

def cutmix(images, rows, cols):
    device = images.device
    shape = (images.shape[0], 1, 1)
    dy = rows - torch.randint(0, 32, shape, device=device)
    dx = cols - torch.randint(0, 32, shape, device=device)
    half_height = torch.randint(5, 11, shape, device=device)
    half_width = torch.randint(5, 11, shape, device=device)
    mask = (dy.abs() < half_height) & (dx.abs() < half_width)
    mixed = torch.where(mask[..., None], images.roll(1, dims=0), images)
    return mixed, mask.float().mean(dim=(1, 2))

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    views = (
        (0, 0, 8.0),
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-2, 0, 1.0), (2, 0, 1.0), (0, -2, 1.0), (0, 2, 1.0),
        (-1, -1, 0.5), (-1, 1, 0.5), (1, -1, 0.5), (1, 1, 0.5),
    )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for batch, targets in zip(images.split(128), labels.split(128)):
            padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
            scores = torch.zeros((batch.shape[0], 10), device=batch.device)
            for dy, dx, weight in views:
                top, left = 2 + dy, 2 + dx
                crop = padded[:, :, top:top + 32, left:left + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                scores += weight * (model(crop).float() + model(crop.flip(-1)).float())
            correct += (scores.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, unused = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    del full, train, val, unused

    train_images = train_images.float().div_(255)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images = val_images.float().div_(255).sub_(mean).div_(std)

    model = CNN(whitening_filters(train_images)).to(
        device=device, memory_format=torch.channels_last
    )
    padded = F.pad(train_images, (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    del train_images
    rows = torch.arange(32, device=device).view(1, 32, 1)
    cols = torch.arange(32, device=device).view(1, 1, 32)

    decay, no_decay = [], []
    for parameter in model.parameters():
        group = decay if parameter.ndim > 1 else no_decay
        group.append(parameter)

    peak_lr = 0.0014
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.025},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        fused=device.type == "cuda",
    )
    train_size = train_labels.numel()
    steps_per_epoch = (train_size + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=peak_lr,
        total_steps=EPOCHS * steps_per_epoch,
        pct_start=0.10,
        cycle_momentum=False,
        div_factor=10,
        final_div_factor=20,
    )

    averaged = None
    for epoch in range(EPOCHS):
        late = epoch >= 8
        cutout_probability = 0.20 if late else 0.50
        smoothing = 0.025 if late else 0.04
        order = torch.randperm(train_size, device=device)

        for step, indices in enumerate(order.split(BATCH_SIZE), start=1):
            use_cutmix = 1 <= epoch < 7 and (step + epoch) % 5 == 0
            use_affine = 1 <= epoch < 8 and (step + epoch) % 3 == 0 and not use_cutmix
            images = augment(
                padded,
                indices,
                rows,
                cols,
                use_affine,
                0.0 if use_cutmix else cutout_probability,
                late,
            )
            targets = train_labels[indices]
            if use_cutmix:
                images, replaced_fraction = cutmix(images, rows, cols)

            inputs = images.permute(0, 3, 1, 2).contiguous(
                memory_format=torch.channels_last
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(inputs)

            logits = logits.float()
            losses = F.cross_entropy(
                logits, targets, label_smoothing=smoothing, reduction="none"
            )
            if use_cutmix:
                donor_losses = F.cross_entropy(
                    logits, targets.roll(1), label_smoothing=smoothing, reduction="none"
                )
                losses = losses.lerp(donor_losses, replaced_fraction)
            losses.mean().backward()
            optimizer.step()
            scheduler.step()

            if epoch >= 6 and (step % 8 == 0 or step == steps_per_epoch):
                if averaged is None:
                    averaged = deepcopy(model).requires_grad_(False)
                    averages = list(averaged.parameters())
                    sources = list(model.parameters())
                    for average, source in zip(averaged.buffers(), model.buffers()):
                        if average.is_floating_point():
                            averages.append(average)
                            sources.append(source)
                else:
                    with torch.no_grad():
                        weight = 0.10 if late else 0.075
                        torch._foreach_lerp_(averages, sources, weight)

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()