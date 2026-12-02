"""Train one CIFAR-10 classifier and report validation accuracy.

Batches of 25 yield 2,000 updates over ten epochs. Peak learning rates use
square-root batch-size scaling, and the EMA spans roughly the same number of
images as the 83.16% reference. Synthetic checks passed. Validation accuracy
and RTX 3090 runtime await pipeline measurement.
"""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
MAX_LR = 0.0020 * math.sqrt(BATCH_SIZE / 40)
EMA_WEIGHT = 1 - 0.98 ** (BATCH_SIZE / 40)
TRANSLATE = 4
AUGMENTATION = [(4, 8, 1.0)] * 7 + [(3, 6, 0.75), (3, 4, 0.5), (2, 0, 0.25)]

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.refine = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.mix = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm3 = nn.BatchNorm2d(out_channels)
        nn.init.constant_(self.norm3.weight, 0.2)

    def forward(self, x):
        x = F.max_pool2d(self.project(x), 2)
        x = F.gelu(self.norm1(x))
        residual = F.gelu(self.norm2(self.refine(x)))
        return F.gelu(x + self.norm3(self.mix(residual)))

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, 0.1)

    def forward(self, x):
        return x + self.branch(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1)
        self.whiten.weight.requires_grad_(False)
        nn.init.zeros_(self.whiten.bias)
        self.stages = nn.Sequential(
            ConvStage(24, 96),
            ConvStage(96, 192),
            ResidualBlock(192),
            ConvStage(192, 384),
        )
        self.classifier = nn.Linear(384, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].contiguous(), kernel_size=2, stride=2)
        patches = patches.transpose(0, 1).reshape(12, -1)
        mean = patches.mean(dim=1, keepdim=True)
        centered = patches - mean
        covariance = centered @ centered.T / centered.size(1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters))
        self.whiten.weight.copy_(filters.reshape_as(self.whiten.weight))
        self.whiten.bias.copy_(-(filters @ mean).flatten())

    def forward(self, x):
        x = self.stages(F.gelu(self.whiten(x)))
        x = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.classifier(x)

def subset_tensors(subset, device):
    images = torch.from_numpy(subset.dataset.data[subset.indices]).to(device)
    images = images.float().mul_(1 / 255).sub_(0.5)
    labels = torch.as_tensor(subset.dataset.targets, device=device)[subset.indices]
    return images.permute(0, 3, 1, 2), labels

def augment(padded, indices, coordinates, translate, cutout, strength):
    size = indices.numel()
    device = padded.device
    offsets = torch.randint(-translate, translate + 1, (2, size, 1, 1), device=device)
    offsets += TRANSLATE
    rows = coordinates[None, :, None]
    cols = coordinates[None, None, :]
    flip = torch.rand((size, 1, 1), device=device) < 0.5
    crop_cols = torch.where(flip, 31 - cols, cols)
    images = padded[indices[:, None, None], rows + offsets[0], crop_cols + offsets[1]]
    gain = 1 + 0.30 * strength * (torch.rand((size, 1, 1, 1), device=device) - 0.5)
    offset = 0.08 * strength * (torch.rand((size, 1, 1, 3), device=device) - 0.5)
    images.mul_(gain).add_(offset)
    if cutout:
        centers = torch.randint(32, (2, size, 1, 1), device=device)
        half = cutout // 2
        mask = (
            (rows >= centers[0] - half)
            & (rows < centers[0] + half)
            & (cols >= centers[1] - half)
            & (cols < centers[1] + half)
        )
        images.masked_fill_(mask[..., None], 0)
    return images.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

def learning_rate(step, total_steps):
    warmup = total_steps // 20
    if step < warmup:
        return MAX_LR * (0.1 + 0.9 * step / warmup)
    progress = (step - warmup) / (total_steps - warmup - 1)
    return MAX_LR * (0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2)

def orthogonalized_update(matrix):
    # Work with the smaller Gram matrix. Normalize in FP32 before iteration.
    transposed = matrix.size(0) > matrix.size(1)
    if transposed:
        matrix = matrix.T
    update = matrix / matrix.norm().clamp_min(1e-7)
    if update.is_cuda:
        update = update.bfloat16()
    for _ in range(5):
        gram = update @ update.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        update = 3.4445 * update + polynomial @ update
    return update.T if transposed else update

@torch.no_grad()
def step_convolutions(kernels, momentum, lr):
    for kernel, velocity in zip(kernels, momentum):
        gradient = kernel.grad
        velocity.lerp_(gradient, 0.1)
        direction = gradient.lerp(velocity, 0.9).flatten(1)
        update = orthogonalized_update(direction)
        scale = 0.2 * math.sqrt(max(direction.shape))
        kernel.mul_(1 - lr * 0.025)
        kernel.add_(update.reshape(kernel.shape), alpha=-lr * scale)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), labels.split(256)):
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            logits = 2 * (model(x).float() + model(x.flip(-1)).float())
            for top, left in ((0, 2), (4, 2), (2, 0), (2, 4)):
                view = padded[:, :, top:top + 32, left:left + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits += model(view).float() + model(view.flip(-1)).float()
            correct += logits.argmax(dim=1).eq(y).sum()
    return correct.item() / labels.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("Training requires torchvision with CIFAR10 support.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(train, device)
    val_images, val_labels = subset_tensors(val, device)
    padded = F.pad(train_images, (TRANSLATE,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    coordinates = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    parameters = [p for p in model.parameters() if p.requires_grad]
    kernels = [p for p in parameters if p.ndim == 4]
    momentum = [torch.zeros_like(p) for p in kernels]
    other_parameters = [p for p in parameters if p.ndim != 4]
    optimizer = torch.optim.AdamW(other_parameters, lr=MAX_LR, weight_decay=0.025)
    average = copy.deepcopy(model).train(False).requires_grad_(False)
    average_parameters = [
        target for target, source in zip(average.parameters(), model.parameters())
        if source.requires_grad
    ]
    model_stats = [b for b in model.buffers() if b.is_floating_point()]
    average_stats = [b for b in average.buffers() if b.is_floating_point()]

    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    step = 0
    for epoch in range(EPOCHS):
        translate, cutout, strength = AUGMENTATION[epoch]
        order = torch.randperm(len(train), device=device)
        sum_loss = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            lr = learning_rate(step, total_steps)
            optimizer.param_groups[0]["lr"] = lr
            images = augment(padded, indices, coordinates, translate, cutout, strength)
            model.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits.float(), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            step_convolutions(kernels, momentum, 1.5 * lr)
            with torch.no_grad():
                weight = max(EMA_WEIGHT, 1.0 / (step + 1))
                torch._foreach_lerp_(average_parameters, parameters, weight)
                torch._foreach_lerp_(average_stats, model_stats, weight)
                sum_loss += loss.detach() * indices.numel()
            step += 1
        print(f"epoch {epoch + 1} train_loss {sum_loss.item() / len(train):.4f}")

    val_acc = accuracy(average, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()