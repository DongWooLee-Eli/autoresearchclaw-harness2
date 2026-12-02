"""Train once on the fixed CIFAR-10 split and score all validation images."""

import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 50
CONV_LR = 0.008
HEAD_LR = 0.0018
EMA_WEIGHT = 0.018

class OrthogonalMomentum(torch.optim.Optimizer):
    """Apply momentum and a Newton–Schulz update to convolution kernels."""

    def __init__(self, parameters, lr, weight_decay, matrix_dtype):
        super().__init__(parameters, {"lr": lr, "weight_decay": weight_decay})
        self.matrix_dtype = matrix_dtype

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue

                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                momentum = state["momentum_buffer"]
                momentum.lerp_(gradient, 0.05)
                direction = gradient.lerp(momentum, 0.95).flatten(1)
                rows, cols = direction.shape
                transposed = rows > cols
                if transposed:
                    direction = direction.T

                scale = direction.norm().clamp_min(1e-7)
                matrix = (direction / scale).to(self.matrix_dtype)
                for _ in range(4):
                    gram = matrix @ matrix.T
                    polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
                    matrix = 3.4445 * matrix + polynomial @ matrix

                if transposed:
                    matrix = matrix.T
                update = matrix.reshape_as(parameter).to(parameter.dtype)
                parameter.mul_(1 - lr * group["weight_decay"])
                parameter.add_(update, alpha=-lr * 0.2 * math.sqrt(max(rows, cols)))

def load_subset(dataset, subset, device):
    indices = torch.as_tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data).index_select(0, indices)
    images = images.to(device=device, dtype=torch.float32).div_(255)
    labels = torch.as_tensor(dataset.targets, dtype=torch.long)
    return images, labels.index_select(0, indices).to(device)

def spatial_augment(images, coordinates, use_affine):
    batch_size = len(images)
    device = images.device
    padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1)

    offsets = torch.randint(0, 9, (batch_size, 2), device=device)
    flip = torch.rand(batch_size, 1, device=device) < 0.5
    rows = offsets[:, :1] + coordinates
    cols = offsets[:, 1:] + torch.where(flip, 31 - coordinates, coordinates)
    batch = torch.arange(batch_size, device=device)
    cropped = padded[batch[:, None, None], rows[:, :, None], cols[:, None, :]]

    if use_affine:
        count = batch_size // 3
        angle = (torch.rand(count, device=device) * 2 - 1) * math.radians(12)
        scale = torch.rand(count, device=device) * 0.24 + 0.88
        cosine = scale * angle.cos()
        sine = scale * angle.sin()
        zero = torch.zeros_like(cosine)
        theta = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
        selected = cropped[:count].permute(0, 3, 1, 2)
        grid = F.affine_grid(theta.reshape(count, 2, 3), selected.shape, align_corners=False)
        warped = F.grid_sample(
            selected, grid, mode="bilinear", padding_mode="reflection", align_corners=False
        )
        cropped[:count] = warped.permute(0, 2, 3, 1)

    return cropped

def augment(images, labels, coordinates, epoch):
    batch_size = len(images)
    device = images.device
    images = spatial_augment(images, coordinates, use_affine=1 <= epoch < 9)

    contrast = torch.rand(batch_size, 1, 1, 1, device=device) * 0.24 + 0.88
    brightness = torch.rand(batch_size, 1, 1, 1, device=device) * 0.24 - 0.12
    channel_shift = torch.rand(batch_size, 1, 1, 3, device=device) * 0.14 - 0.07
    images = images * contrast + brightness + channel_shift

    targets = F.one_hot(labels, num_classes=10).float()
    if epoch >= 1:
        choices = torch.rand(batch_size, device=device)
        mix_probability = 0.25 if 2 <= epoch < 8 else 0.0
        mix = choices < mix_probability
        erase = (choices >= mix_probability) & (choices < mix_probability + 0.50)

        centers = torch.randint(0, 32, (batch_size, 2), device=device)
        mix_radius = torch.randint(5, 14, (batch_size,), device=device)
        radius = torch.where(mix, mix_radius, 4)[:, None]
        row_delta = coordinates - centers[:, :1]
        col_delta = coordinates - centers[:, 1:]
        inside_rows = (row_delta >= -radius) & (row_delta < radius)
        inside_cols = (col_delta >= -radius) & (col_delta < radius)
        rectangle = inside_rows[:, :, None] & inside_cols[:, None, :]

        mix_mask = rectangle & mix[:, None, None]
        erase_mask = rectangle & erase[:, None, None]
        images = torch.where(mix_mask[..., None], images.roll(1, dims=0), images)
        images = images.masked_fill(erase_mask[..., None], 0.0)
        donor_fraction = mix_mask.float().mean(dim=(1, 2)).unsqueeze(1)
        targets = targets.lerp(targets.roll(1, dims=0), donor_fraction)

    return images.permute(0, 3, 1, 2), targets * 0.97 + 0.003

def lr_multiplier(step, steps_per_epoch):
    warmup = int(0.8 * steps_per_epoch)
    if step < warmup:
        return 0.1 + 0.9 * step / warmup
    progress = (step - warmup) / (EPOCHS * steps_per_epoch - warmup - 1)
    return 0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2

def update_average(average, current, _):
    if average.is_floating_point():
        return average.lerp(current, EMA_WEIGHT)
    return current

@torch.inference_mode()
def accuracy(model, images, targets, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)

    for batch, labels in zip(images.split(256), targets.split(256)):
        batch = batch.permute(0, 3, 1, 2)
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")

        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(batch).float() + model(batch.flip((3,))).float()
            for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
                crop = padded[:, :, row:row + 32, col:col + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits.add_(model(crop).float(), alpha=0.25)
                logits.add_(model(crop.flip((3,))).float(), alpha=0.25)

        correct += (logits.argmax(dim=1) == labels).sum()

    return correct.item() / len(targets)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images.permute(0, 3, 1, 2))
    average = AveragedModel(model, avg_fn=update_average, use_buffers=True)

    kernels = [p for p in model.parameters() if p.requires_grad and p.ndim == 4]
    affine_parameters = [p for p in model.parameters() if p.requires_grad and p.ndim == 1]
    conv_optimizer = OrthogonalMomentum(
        kernels, lr=CONV_LR, weight_decay=0.015,
        matrix_dtype=torch.bfloat16 if use_amp else torch.float32,
    )
    head_optimizer = torch.optim.AdamW(
        [
            {"params": [model.classifier.weight], "weight_decay": 0.04},
            {"params": affine_parameters, "weight_decay": 0.0},
        ],
        lr=HEAD_LR,
        fused=device.type == "cuda",
    )

    coordinates = torch.arange(32, device=device)
    steps_per_epoch = math.ceil(len(train_images) / BATCH_SIZE)

    model.train()
    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(train_images), device=device)
        for batch_number, indices in enumerate(permutation.split(BATCH_SIZE)):
            images, targets = augment(
                train_images[indices], train_labels[indices], coordinates, epoch
            )
            multiplier = lr_multiplier(epoch * steps_per_epoch + batch_number, steps_per_epoch)
            conv_optimizer.param_groups[0]["lr"] = CONV_LR * multiplier
            for group in head_optimizer.param_groups:
                group["lr"] = HEAD_LR * multiplier
            model.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), targets)
            loss.backward()
            conv_optimizer.step()
            head_optimizer.step()

            if epoch >= EPOCHS // 2:
                average.update_parameters(model)

    val_images, val_labels = load_subset(full, val, device)
    val_images.sub_(mean).div_(std)
    val_acc = accuracy(average, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()