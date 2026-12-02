"""Train on the fixed CIFAR-10 subset and score the full validation split."""

import math
import random

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
PADDING = 4
EVAL_SHIFT = 2

class ConvMuon(torch.optim.Optimizer):
    """Momentum with Newton–Schulz updates on flattened convolution kernels."""

    def __init__(self, params, lr, use_bfloat16):
        super().__init__(params, dict(lr=lr, momentum=0.95, weight_decay=0.04))
        self.use_bfloat16 = use_bfloat16

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue

                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                buffer = state["momentum_buffer"]
                buffer.lerp_(gradient, 1.0 - momentum)
                update = gradient.lerp(buffer, momentum).flatten(1)
                rows, cols = update.shape
                if rows > cols:
                    update = update.T
                update = update / update.norm().clamp_min(1e-7)
                if self.use_bfloat16:
                    update = update.to(torch.bfloat16)

                for _ in range(5):
                    gram = update @ update.T
                    correction = -4.7750 * gram + 2.0315 * (gram @ gram)
                    update = 3.4445 * update + correction @ update

                if rows > cols:
                    update = update.T
                scale = 0.2 * math.sqrt(max(rows, cols))
                parameter.mul_(1.0 - lr * group["weight_decay"])
                parameter.add_(update.reshape_as(parameter), alpha=-lr * scale)

def load_split(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device, dtype=torch.float32)
    labels = torch.tensor([dataset.targets[i] for i in indices], device=device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augment(padded, indices, pixels):
    device = padded.device
    shape = (len(indices), 1, 1)
    row = pixels[:, None] + torch.randint(0, 2 * PADDING + 1, shape, device=device)
    flip = torch.rand(shape, device=device) < 0.5
    col = torch.where(flip, 31 - pixels, pixels)
    col = col + torch.randint(0, 2 * PADDING + 1, shape, device=device)
    images = padded[indices[:, None, None], row, col]

    images = images.permute(0, 3, 1, 2)

    # Preserve some crops at native resolution while training for small pose changes.
    angle, zoom, apply = torch.rand(3, len(indices), device=device).unbind()
    angle = (angle - 0.5) * math.radians(24)
    scale = 0.90 + 0.20 * zoom
    cosine, sine = scale * angle.cos(), scale * angle.sin()
    zero = torch.zeros_like(cosine)
    theta = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    grid = F.affine_grid(theta.reshape(-1, 2, 3), images.shape, align_corners=False)
    warped = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
    images = torch.where((apply < 0.65)[:, None, None, None], warped, images)

    brightness = 0.24 * (torch.rand((len(indices), 1, 1, 1), device=device) - 0.5)
    gain = 0.90 + 0.20 * torch.rand((len(indices), 3, 1, 1), device=device)
    images = images * gain + brightness

    center_y = torch.randint(0, 32, shape, device=device)
    center_x = torch.randint(0, 32, shape, device=device)
    erase = (pixels[:, None] - center_y).abs() < 4
    erase = erase & ((pixels - center_x).abs() < 4)
    erase = erase & (torch.rand(shape, device=device) < 0.25)
    return images.masked_fill_(erase[:, None], 0).contiguous(memory_format=torch.channels_last)

def cutmix(images, pixels, rng):
    side = round(32 * math.sqrt(1.0 - rng.betavariate(1.0, 1.0)))
    top = rng.randrange(32) - side // 2
    left = rng.randrange(32) - side // 2
    bottom, right = min(top + side, 32), min(left + side, 32)
    top, left = max(0, top), max(0, left)

    rows = (pixels >= top) & (pixels < bottom)
    cols = (pixels >= left) & (pixels < right)
    mask = rows[:, None] & cols
    mixed = torch.where(mask, images.flip(0), images)
    fraction = (bottom - top) * (right - left) / (32 * 32)
    return mixed.contiguous(memory_format=torch.channels_last), fraction

@torch.inference_mode()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    shift = EVAL_SHIFT
    offsets = ((0, shift), (2 * shift, shift), (shift, 0), (shift, 2 * shift))
    for start in range(0, len(labels), 256):
        batch = images[start:start + 256]
        padded = F.pad(batch, (shift,) * 4, mode="reflect")
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            logits = model(batch).float() + model(batch.flip(-1)).float()
            for row, col in offsets:
                crop = padded[:, :, row:row + 32, col:col + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                pair = model(crop).float() + model(crop.flip(-1)).float()
                logits.add_(pair, alpha=0.25)
        correct += (logits.argmax(dim=1) == labels[start:start + len(batch)]).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train.indices, device)
    val_images, val_labels = load_split(full, val.indices, device)
    mean = train_images.mean((0, 2, 3), keepdim=True)
    std = train_images.std((0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    kernels, other = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (kernels if parameter.ndim == 4 else other).append(parameter)

    optimizers = (
        ConvMuon(kernels, lr=0.009, use_bfloat16=mixed_precision),
        torch.optim.AdamW(
            other, lr=0.0015, weight_decay=0.02, fused=device.type == "cuda"
        ),
    )
    schedules = [
        torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]["lr"],
            epochs=EPOCHS,
            steps_per_epoch=(len(train) + BATCH_SIZE - 1) // BATCH_SIZE,
            pct_start=0.10,
            cycle_momentum=False,
            div_factor=10,
            final_div_factor=100,
        )
        for optimizer in optimizers
    ]
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.985))
    model.train()
    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(train), device=device)
        for indices in permutation.split(BATCH_SIZE):
            images = augment(padded, indices, pixels)
            labels = train_labels[indices]
            mix_fraction = 0.0
            if 0 < epoch < EPOCHS - 2 and rng.random() < 0.25:
                images, mix_fraction = cutmix(images, pixels, rng)
            model.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
                if mix_fraction:
                    partner_loss = F.cross_entropy(
                        logits, labels.flip(0), label_smoothing=0.05
                    )
                    loss = torch.lerp(loss, partner_loss, mix_fraction)
            loss.backward()
            for optimizer, schedule in zip(optimizers, schedules):
                optimizer.step()
                schedule.step()
            if epoch >= EPOCHS // 2:
                averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_images, val_labels, mixed_precision)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()