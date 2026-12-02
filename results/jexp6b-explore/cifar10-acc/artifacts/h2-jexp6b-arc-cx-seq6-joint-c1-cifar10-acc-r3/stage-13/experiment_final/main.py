"""Train a shared-backbone CIFAR-10 classifier on the fixed split."""

import copy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.00145
LABEL_SMOOTHING = 0.04

def load_data(device):
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    def select(indices):
        images = torch.from_numpy(full.data[indices]).to(device, dtype=torch.float32)
        targets = torch.tensor([full.targets[i] for i in indices], device=device)
        return images.div_(255), targets

    train_images, train_targets = select(train.indices)
    val_images, val_targets = select(val.indices)
    mean = train_images.mean(dim=(0, 1, 2), keepdim=True)
    std = train_images.std(dim=(0, 1, 2), keepdim=True).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    return (
        train_images.permute(0, 3, 1, 2),
        train_targets,
        val_images.permute(0, 3, 1, 2),
        val_targets,
    )

class Augment:
    def __init__(self, images):
        self.images = images
        self.pixels = torch.arange(32, device=images.device)

    def __call__(self, indices, strength):
        count = indices.numel()
        device = indices.device
        distort = (torch.rand(count, device=device) < 0.50).float() * strength
        angle = torch.empty(count, device=device).uniform_(-0.22, 0.22) * distort
        scale = 1 + torch.empty(count, device=device).uniform_(-0.18, 0.18) * distort
        shear = torch.empty(count, device=device).uniform_(-0.10, 0.10) * distort
        flip = 2 * torch.randint(2, (count,), device=device) - 1
        dx, dy = torch.randint(-4, 5, (2, count), device=device).float() / 16
        cosine = angle.cos() * scale
        sine = angle.sin() * scale
        affine = torch.stack(
            (flip * cosine, shear - sine, dx, flip * sine, cosine, dy), dim=1
        ).reshape(count, 2, 3)

        images = self.images.index_select(0, indices)
        grid = F.affine_grid(affine, images.shape, align_corners=False)
        images = F.grid_sample(
            images, grid, mode="bilinear", padding_mode="reflection", align_corners=False
        )

        contrast = torch.empty(count, 1, 1, 1, device=device).uniform_(-0.18, 0.18)
        brightness = torch.empty(count, 1, 1, 1, device=device).uniform_(-0.18, 0.18)
        color = torch.empty(count, 3, 1, 1, device=device).uniform_(-0.10, 0.10)
        saturation = torch.empty(count, 1, 1, 1, device=device).uniform_(-0.15, 0.15)
        images.add_(strength * saturation * (images - images.mean(dim=1, keepdim=True)))
        images.mul_(1 + strength * contrast).add_(strength * (brightness + color))

        centers = torch.randint(0, 32, (2, count, 1), device=device)
        rows = (self.pixels - centers[0]).abs() <= 4
        cols = (self.pixels - centers[1]).abs() <= 4
        erase = torch.rand(count, 1, 1, device=device) < 0.55 * strength
        mask = rows[:, :, None] & cols[:, None, :] & erase
        return images.masked_fill_(mask[:, None], 0).contiguous(
            memory_format=torch.channels_last
        )

def learning_rate(step, total_steps):
    warmup = total_steps // 12
    decay_start = total_steps * 3 // 20
    if step < warmup:
        return PEAK_LR * (0.15 + 0.85 * step / warmup)
    progress = max(0, step - decay_start) / (total_steps - decay_start - 1)
    return PEAK_LR * (0.06 + 0.94 * (1 + math.cos(math.pi * progress)) / 2)

@torch.no_grad()
def update_average(average, model):
    torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 0.0125)
    for target, source in zip(average.buffers(), model.buffers()):
        if target.is_floating_point():
            target.lerp_(source, 0.025)

def paired_logits(model, images):
    return 0.5 * (model(images) + model(images.flip(-1)))

@torch.inference_mode()
def accuracy(model, earlier, images, targets, use_amp):
    model.train(False)
    earlier.train(False)

    views = (
        (1.0, 0.0, -1, 0, 1.0),
        (1.0, 0.0, 1, 0, 1.0),
        (1.0, 0.0, 0, -1, 1.0),
        (1.0, 0.0, 0, 1, 1.0),
        (1.0, 0.0, -2, -2, 0.5),
        (1.0, 0.0, -2, 2, 0.5),
        (1.0, 0.0, 2, -2, 0.5),
        (1.0, 0.0, 2, 2, 0.5),
        (0.91, 0.0, 0, 0, 1.0),
        (1.09, 0.0, 0, 0, 1.0),
        (1.0, -0.09, 0, 0, 0.75),
        (1.0, 0.09, 0, 0, 0.75),
    )
    transforms = []
    for scale, angle, dx, dy, _ in views:
        cosine = scale * math.cos(angle)
        sine = scale * math.sin(angle)
        transforms.append([[cosine, -sine, dx / 16], [sine, cosine, dy / 16]])
    grids = F.affine_grid(
        images.new_tensor(transforms), (len(views), 3, 32, 32), align_corners=False
    )

    center_weight = 4.0
    total_weight = center_weight + sum(spec[-1] for spec in views)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for batch, labels in zip(images.split(128), targets.split(128)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            scores = center_weight * paired_logits(model, batch)
            earlier_scores = paired_logits(earlier, batch)
            for grid, spec in zip(grids, views):
                view = F.grid_sample(
                    batch,
                    grid.expand(len(batch), -1, -1, -1),
                    mode="bilinear",
                    padding_mode="reflection",
                    align_corners=False,
                ).contiguous(memory_format=torch.channels_last)
                scores.add_(paired_logits(model, view), alpha=spec[-1])
            scores.div_(total_weight).lerp_(earlier_scores, 0.15)
        correct += (scores.argmax(dim=1) == labels).sum()
    return correct.item() / targets.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_images, train_targets, val_images, val_targets = load_data(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[:2048])
    augment = Augment(train_images)

    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.045},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        fused=device.type == "cuda",
    )

    total_steps = EPOCHS * math.ceil(train_targets.numel() / BATCH_SIZE)
    step = 0
    average = None
    earlier = None
    model.train()

    for epoch in range(EPOCHS):
        strength = 1.0 - 0.12 * max(0, epoch - 6)
        permutation = torch.randperm(train_targets.numel(), device=device)
        epoch_loss = torch.zeros((), device=device)

        for indices in permutation.split(BATCH_SIZE):
            lr = learning_rate(step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            images = augment(indices, strength)
            labels = train_targets[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                combined, primary, secondary = model(images, return_heads=True)
            joint_loss = F.cross_entropy(combined, labels, label_smoothing=LABEL_SMOOTHING)
            primary_loss = F.cross_entropy(primary, labels, label_smoothing=LABEL_SMOOTHING)
            secondary_loss = F.cross_entropy(
                secondary, labels, label_smoothing=LABEL_SMOOTHING
            )
            loss = 0.6 * joint_loss + 0.2 * primary_loss + 0.2 * secondary_loss
            loss.backward()
            optimizer.step()

            epoch_loss += loss.detach() * indices.numel()
            step += 1
            if average is not None:
                update_average(average, model)

        if epoch == 3:
            average = copy.deepcopy(model).requires_grad_(False)
        if epoch == 7:
            earlier = copy.deepcopy(average)
        mean_loss = epoch_loss.item() / train_targets.numel()
        print(f"epoch {epoch + 1}/{EPOCHS} train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(average, earlier, val_images, val_targets, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()