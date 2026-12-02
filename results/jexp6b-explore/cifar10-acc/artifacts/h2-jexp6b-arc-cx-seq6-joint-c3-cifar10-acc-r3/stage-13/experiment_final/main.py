"""Train on the fixed CIFAR-10 subset and score the held-out split."""

import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 40
PAD = 4
IMAGE_SIZE = 32

def materialize(full, subset, device):
    indices = subset.indices
    images = torch.from_numpy(full.data[indices]).permute(0, 3, 1, 2)
    images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
    labels = torch.as_tensor(full.targets, device=device)[indices]
    return images.div_(255), labels

def augment(padded, indices, axis, mix):
    batch_size = indices.numel()
    device = padded.device
    offsets = torch.randint(2 * PAD + 1, (2, batch_size, 1), device=device)
    rows = axis + offsets[0]
    flip = torch.rand(batch_size, 1, device=device) < 0.5
    cols = torch.where(flip, IMAGE_SIZE - 1 - axis, axis) + offsets[1]
    crops = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    gain = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.8, 1.2)
    bias = torch.empty(batch_size, 1, 1, 3, device=device).uniform_(-0.15, 0.15)
    crops = crops * gain + bias

    centers = torch.randint(IMAGE_SIZE, (2, batch_size, 1), device=device)
    delta_y, delta_x = axis - centers[0], axis - centers[1]
    draw = torch.rand(batch_size, 1, 1, device=device)
    in_rows = (delta_y >= -4) & (delta_y < 4)
    in_cols = (delta_x >= -4) & (delta_x < 4)
    erase = (draw >= 0.45) if mix else (draw < 0.75)
    cutout = in_rows[:, :, None] & in_cols[:, None, :] & erase
    crops.masked_fill_(cutout[..., None], 0)

    if not mix:
        return crops.permute(0, 3, 1, 2), None

    radii = torch.randint(6, 12, (2, batch_size, 1), device=device)
    mix_rows = (delta_y >= -radii[0]) & (delta_y < radii[0])
    mix_cols = (delta_x >= -radii[1]) & (delta_x < radii[1])
    mask = mix_rows[:, :, None] & mix_cols[:, None, :] & (draw < 0.45)
    fraction = mask.float().mean(dim=(1, 2))
    crops = torch.where(mask[..., None], crops.roll(1, dims=0), crops)
    return crops.permute(0, 3, 1, 2), fraction

class ConvMuon(torch.optim.Optimizer):
    """Orthogonalize momentum updates across the output filters of each convolution."""

    def __init__(self, parameters, lr, weight_decay, bf16):
        super().__init__(parameters, dict(lr=lr, weight_decay=weight_decay))
        self.work_dtype = torch.bfloat16 if bf16 else torch.float32

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                state = self.state[parameter]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(parameter)
                momentum = state["momentum"]
                momentum.lerp_(gradient, 0.05)
                matrix = gradient.lerp(momentum, 0.95).flatten(1)
                rows, cols = matrix.shape
                if rows > cols:
                    matrix = matrix.T
                matrix = (matrix / matrix.norm().clamp_min(1e-7)).to(self.work_dtype)
                for _ in range(5):
                    gram = matrix @ matrix.T
                    polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
                    matrix = 3.4445 * matrix + polynomial @ matrix
                if rows > cols:
                    matrix = matrix.T
                scale = 0.2 * math.sqrt(max(rows, cols))
                parameter.mul_(1 - lr * group["weight_decay"])
                parameter.add_(matrix.reshape(parameter.shape), alpha=-lr * scale)

@torch.inference_mode()
def accuracy(model, images, labels, amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    views = (
        (2, 2, 0.28),
        (1, 2, 0.08), (3, 2, 0.08), (2, 1, 0.08), (2, 3, 0.08),
        (1, 1, 0.05), (1, 3, 0.05), (3, 1, 0.05), (3, 3, 0.05),
        (0, 2, 0.05), (4, 2, 0.05), (2, 0, 0.05), (2, 4, 0.05),
    )
    for x, y in zip(images.split(128), labels.split(128)):
        padded = F.pad(x, (2,) * 4, mode="reflect")
        logits = torch.zeros(x.size(0), 10, device=images.device)
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=amp):
            for row, col, weight in views:
                crop = padded[:, :, row:row + IMAGE_SIZE, col:col + IMAGE_SIZE]
                logits.add_(model(crop).float(), alpha=weight)
                logits.add_(model(crop.flip(-1)).float(), alpha=weight)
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
    train_images, train_labels = materialize(full, train, device)
    val_images, val_labels = materialize(full, val, device)
    del full, train, val

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images)
    padded = F.pad(train_images, (PAD,) * 4, mode="reflect").permute(0, 2, 3, 1)
    del train_images
    axis = torch.arange(IMAGE_SIZE, device=device)
    conv_weights = [p for p in model.parameters() if p.requires_grad and p.ndim == 4]
    other_weights = [p for p in model.parameters() if p.requires_grad and p.ndim != 4]
    conv_optimizer = ConvMuon(conv_weights, lr=0.0035, weight_decay=0.05, bf16=amp)
    optimizer = torch.optim.AdamW(
        other_weights,
        lr=0.0018,
        weight_decay=0.03,
        fused=device.type == "cuda",
    )
    steps = EPOCHS * math.ceil(train_labels.numel() / BATCH_SIZE)
    warmup = steps // 12

    def lr_scale(step):
        if step < warmup:
            return 0.15 + 0.85 * step / warmup
        progress = (step - warmup) / (steps - warmup - 1)
        return 0.06 + 0.94 * (1 + math.cos(math.pi * progress)) / 2

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    conv_schedule = torch.optim.lr_scheduler.LambdaLR(conv_optimizer, lr_scale)
    averaged = AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(0.984), use_buffers=True
    )
    model.train()
    for epoch in range(EPOCHS):
        mix = 1 <= epoch < 7
        indices = torch.randperm(train_labels.numel(), device=device)
        epoch_loss = torch.zeros((), device=device)
        for batch in indices.split(BATCH_SIZE):
            x, fraction = augment(padded, batch, axis, mix)
            y = train_labels[batch]
            model.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            logits = logits.float()
            losses = F.cross_entropy(logits, y, label_smoothing=0.05, reduction="none")
            if fraction is not None:
                donor_losses = F.cross_entropy(
                    logits, y.roll(1), label_smoothing=0.05, reduction="none"
                )
                losses = torch.lerp(losses, donor_losses, fraction)
            loss = losses.mean()
            epoch_loss.add_(loss.detach() * batch.numel())
            loss.backward()
            optimizer.step()
            conv_optimizer.step()
            schedule.step()
            conv_schedule.step()
            if epoch >= 6:
                averaged.update_parameters(model)
        mean_loss = epoch_loss.item() / train_labels.numel()
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_labels, amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()