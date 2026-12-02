"""Train a CIFAR-10 CNN with orthogonalized updates and multiscale pooling."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.0015
EMA_DECAY = 0.9875
CONV_PEAK_LR = 0.008
CONV_MOMENTUM = 0.95
CONV_WEIGHT_DECAY = 0.01

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.1)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.branch(x))

class Stage(nn.Sequential):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            *(ResidualBlock(out_channels) for _ in range(depth)),
        )

class CNN(nn.Module):
    def __init__(self, filters):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1, bias=True)
        with torch.no_grad():
            self.whiten.weight.copy_(filters)
            self.whiten.bias.zero_()
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            Stage(24, 128, 2),
            Stage(128, 256, 3),
        )
        self.final_stage = Stage(256, 512, 2)
        self.classifier = nn.Linear(1280, 10)

    def forward(self, x):
        middle = self.features(self.whiten(x))
        deep = self.final_stage(middle)
        pooled = torch.cat(
            (deep.amax(dim=(2, 3)), deep.mean(dim=(2, 3)), middle.mean(dim=(2, 3))),
            dim=1,
        )
        return self.classifier(pooled)

def load_subset(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device)
    labels = torch.tensor([dataset.targets[i] for i in indices], device=device)
    return images.float().div_(255), labels

def whitening_filters(images):
    patches = images.unfold(2, 2, 4).unfold(3, 2, 4)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, 12)
    patches = patches - patches.mean(dim=0)
    covariance = patches.T @ patches / (patches.shape[0] - 1)
    values, vectors = torch.linalg.eigh(covariance)
    filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
    return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

def augment(images, indices, grid, cutout):
    count = indices.numel()
    device = images.device
    shifts = torch.randint(-4, 5, (count, 2), device=device).float() / 15.5
    flip = torch.randint(0, 2, (count,), device=device).float().mul_(2).sub_(1)
    warp = (torch.rand(count, device=device) < 0.5).float()
    angle = (torch.rand(count, device=device) * 2 - 1) * (math.pi / 15) * warp
    scale = 1 + (torch.rand(count, device=device) * 2 - 1) * 0.15 * warp
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    theta = torch.stack(
        (flip * cosine, -sine, shifts[:, 0], flip * sine, cosine, shifts[:, 1]),
        dim=1,
    ).reshape(count, 2, 3)
    batch = images[indices]
    sampling_grid = F.affine_grid(theta, batch.shape, align_corners=True)
    images = F.grid_sample(
        batch, sampling_grid, padding_mode="reflection", align_corners=True
    ).permute(0, 2, 3, 1).contiguous()

    gain = torch.rand((count, 1, 1, 1), device=device).mul_(0.3).add_(0.85)
    color = torch.rand((count, 1, 1, 3), device=device).mul_(0.24).sub_(0.12)
    images.mul_(gain).add_(color)

    if cutout:
        centers = torch.randint(0, 32, (2, count, 1, 1), device=device)
        row_delta = grid[None, :, None] - centers[0]
        col_delta = grid[None, None, :] - centers[1]
        square = (row_delta >= -4) & (row_delta < 4)
        square = square & (col_delta >= -4) & (col_delta < 4)
        apply = torch.rand((count, 1, 1), device=device) < 0.5
        images.masked_fill_((square & apply)[..., None], 0)
    return images.permute(0, 3, 1, 2)

def learning_rate(step, total_steps):
    warmup = total_steps // 10
    if step < warmup:
        return PEAK_LR * (0.1 + 0.9 * step / warmup)
    progress = (step - warmup) / (total_steps - warmup - 1)
    return PEAK_LR * (0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2)

def orthogonalized_update(matrix, use_amp):
    update = matrix / matrix.norm().clamp_min(1e-7)
    if use_amp:
        update = update.to(torch.bfloat16)
    # Convolution kernels are flattened with output channels as rows.
    for _ in range(5):
        gram = update @ update.T
        polynomial = -4.775 * gram + 2.0315 * (gram @ gram)
        update = 3.4445 * update + polynomial @ update
    return update.float()

@torch.no_grad()
def step_convolutions(parameters, momentum_buffers, lr, use_amp):
    for parameter, momentum in zip(parameters, momentum_buffers):
        gradient = parameter.grad.flatten(1)
        momentum.lerp_(gradient, 1 - CONV_MOMENTUM)
        lookahead = gradient.lerp(momentum, CONV_MOMENTUM)
        update = orthogonalized_update(lookahead, use_amp)
        scale = 0.2 * math.sqrt(max(update.shape))
        parameter.mul_(1 - lr * CONV_WEIGHT_DECAY)
        parameter.add_(update.reshape_as(parameter), alpha=-lr * scale)
        parameter.grad = None

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = (padded[:, :, :32, :32], padded[:, :, 2:, 2:])
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float()
            logits.add_(model(x.flip((3,))).float())
            for view in views:
                logits.add_(model(view).float(), alpha=0.5)
                logits.add_(model(view.flip((3,))).float(), alpha=0.5)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        import torchvision
    except ImportError as error:
        raise RuntimeError("TorchVision is required to load CIFAR-10.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = device.type == "cuda"
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train.indices, device)
    mean = train_images.mean(dim=(0, 1, 2), keepdim=True)
    std = train_images.std(dim=(0, 1, 2), keepdim=True)
    train_images.sub_(mean).div_(std)
    train_images = train_images.permute(0, 3, 1, 2)
    model = CNN(whitening_filters(train_images).cpu()).to(
        device=device, memory_format=torch.channels_last
    )

    params = [param for param in model.parameters() if param.requires_grad]
    conv_params = [param for param in params if param.ndim == 4]
    other_params = [param for param in params if param.ndim != 4]
    momentum_buffers = [
        torch.zeros((param.size(0), param.numel() // param.size(0)), device=device)
        for param in conv_params
    ]
    opt = torch.optim.AdamW(
        other_params, lr=PEAK_LR, weight_decay=0.02, fused=(device.type == "cuda")
    )
    grid = torch.arange(32, device=device)
    steps_per_epoch = len(train) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    ema = None

    for epoch in range(EPOCHS):
        if epoch == EPOCHS // 2:
            ema = copy.deepcopy(model).requires_grad_(False).train(False)
            live = params + [buf for buf in model.buffers() if buf.is_floating_point()]
            averaged = [
                dst
                for dst, src in zip(ema.parameters(), model.parameters())
                if src.requires_grad
            ]
            averaged += [buf for buf in ema.buffers() if buf.is_floating_point()]

        order = torch.randperm(len(train), device=device)
        for i, indices in enumerate(order.split(BATCH_SIZE)):
            step = epoch * steps_per_epoch + i
            lr = learning_rate(step, total_steps)
            opt.param_groups[0]["lr"] = lr
            x = augment(train_images, indices, grid, cutout=epoch > 0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            opt.step()
            step_convolutions(conv_params, momentum_buffers, CONV_PEAK_LR * lr / PEAK_LR, use_amp)
            if ema is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(averaged, live, 1 - EMA_DECAY)

        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)

    val_images, val_labels = load_subset(full, val.indices, device)
    val_images.sub_(mean).div_(std)
    val_acc = accuracy(ema, val_images.permute(0, 3, 1, 2), val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()