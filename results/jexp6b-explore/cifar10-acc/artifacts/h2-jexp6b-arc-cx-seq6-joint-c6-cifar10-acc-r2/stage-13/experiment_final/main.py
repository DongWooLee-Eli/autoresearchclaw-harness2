"""Train once on the fixed CIFAR-10 subset and score the full validation split."""

import copy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 24
CROP_PAD = 4
PEAK_LR = 0.00125

def load_split(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device=device, dtype=torch.float32)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images.div_(255), labels

def augment(images, indices, strength):
    x = images[indices]
    count = indices.numel()
    device = indices.device
    offset = torch.randint(-CROP_PAD, CROP_PAD + 1, (count, 2), device=device)
    flip = 2 * torch.randint(0, 2, (count,), device=device) - 1
    jitter = 2 * torch.rand(5, count, device=device) - 1
    apply = torch.rand(count, device=device) < 0.75
    jitter = jitter * (strength * apply)

    angle = jitter[0] * math.radians(12)
    scale = 1 + 0.15 * jitter[1]
    cosine = scale * angle.cos()
    sine = scale * angle.sin()
    theta = torch.stack(
        (flip * cosine, -sine, offset[:, 0] / 16,
         flip * sine, cosine, offset[:, 1] / 16),
        dim=1,
    ).reshape(count, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)

    contrast = 1 + 0.20 * jitter[2, :, None, None, None]
    saturation = 1 + 0.25 * jitter[3, :, None, None, None]
    brightness = 0.20 * jitter[4, :, None, None, None]
    gray = x.mean(dim=1, keepdim=True)
    x = gray + saturation * (x - gray)
    return (x * contrast + brightness).contiguous(memory_format=torch.channels_last)

def learning_rate(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return PEAK_LR * (0.1 + 0.9 * step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return PEAK_LR * (0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2)

@torch.inference_mode()
def accuracy(model, images, labels, amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=amp):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    val_images = val_images.permute(0, 3, 1, 2)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images[:512].permute(0, 3, 1, 2))
    train_images = train_images.permute(0, 3, 1, 2)

    averaged = copy.deepcopy(model).requires_grad_(False)
    live_state = [t for t in model.state_dict().values() if t.is_floating_point()]
    avg_state = [t for t in averaged.state_dict().values() if t.is_floating_point()]
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=PEAK_LR, weight_decay=0.02, fused=device.type == "cuda",
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    step = 0
    model.train()

    for epoch in range(EPOCHS):
        strength = 0.5 if epoch < 2 or epoch >= 8 else 1.0
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(steps_per_epoch):
            x = augment(train_images, indices, strength)
            optimizer.param_groups[0]["lr"] = learning_rate(step, total_steps, steps_per_epoch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            step += 1

            if step == steps_per_epoch:
                with torch.no_grad():
                    torch._foreach_copy_(avg_state, live_state)
            elif step > steps_per_epoch and (step % 4 == 0 or step == total_steps):
                with torch.no_grad():
                    torch._foreach_lerp_(avg_state, live_state, 0.04)

    val_acc = accuracy(averaged, val_images, val_labels, amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()