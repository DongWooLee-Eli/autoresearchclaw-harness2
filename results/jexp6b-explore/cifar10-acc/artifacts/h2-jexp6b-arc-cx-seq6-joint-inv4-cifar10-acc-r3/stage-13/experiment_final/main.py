"""Train once on the fixed CIFAR-10 subset and report validation accuracy."""

import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 10
IMAGE_SIZE = 32
PADDING = 4

class WhiteningStem(nn.Conv2d):
    def __init__(self):
        super().__init__(3, 24, 2, padding=1)
        self.weight.requires_grad_(False)
        nn.init.zeros_(self.bias)

    @torch.no_grad()
    def fit(self, images):
        patches = F.unfold(images[:1024], kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / patches.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.05).rsqrt()[:, None]
        filters = filters.reshape(12, 3, 2, 2)
        self.weight.copy_(torch.cat((filters, -filters), dim=0))

def conv_bn(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class Stage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            conv_bn(in_channels, out_channels),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.residual = nn.Sequential(
            conv_bn(out_channels, out_channels),
            nn.GELU(),
            conv_bn(out_channels, out_channels),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        x = self.down(x)
        return self.activation(x + self.residual(x))

class Refinement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = nn.Sequential(
            conv_bn(channels, channels),
            nn.GELU(),
            conv_bn(channels, channels),
        )
        nn.init.constant_(self.residual[-1][-1].weight, 0.1)

    def forward(self, x):
        return x + self.residual(x)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = WhiteningStem()
        self.stage1 = Stage(24, 64)
        self.stage2 = nn.Sequential(Stage(64, 128), Refinement(128))
        self.stage3 = nn.Sequential(Stage(128, 256), Refinement(256))
        self.head = nn.Linear(64 + 128 + 4 * 256, 10)

    def forward(self, x):
        fine = self.stage1(F.gelu(self.stem(x)))
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        features = torch.cat(
            (
                fine.mean(dim=(2, 3)),
                middle.mean(dim=(2, 3)),
                F.avg_pool2d(coarse, 2).flatten(1),
            ),
            dim=1,
        )
        return self.head(features)

def subset_tensors(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    targets = torch.tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images, targets

def augment(padded, indices, axis, cutout_probability):
    count = indices.numel()
    device = padded.device
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1), device=device)
    rows = axis + offsets[0]
    flip = torch.rand((count, 1), device=device) < 0.5
    cols = torch.where(flip, IMAGE_SIZE - 1 - axis, axis) + offsets[1]
    images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

    centers = torch.randint(IMAGE_SIZE, (2, count, 1), device=device)
    row_distance = axis - centers[0]
    col_distance = axis - centers[1]
    cut_rows = (row_distance >= -4) & (row_distance < 4)
    cut_cols = (col_distance >= -4) & (col_distance < 4)
    apply_cutout = torch.rand((count, 1, 1), device=device) < cutout_probability
    cutout = cut_rows[:, :, None] & cut_cols[:, None, :] & apply_cutout
    return images.masked_fill(cutout[..., None], 0).permute(0, 3, 1, 2)

def view_logits(model, x, shifted_views):
    logits = model(x).float() + model(x.flip((3,))).float()
    for view in shifted_views:
        logits += 0.25 * (model(view).float() + model(view.flip((3,))).float())
    return logits

@torch.inference_mode()
def accuracy(final_model, snapshot, images, targets, use_amp):
    final_model.train(False)
    snapshot.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    shift = 2
    offsets = ((0, 0), (0, 4), (4, 0), (4, 4))
    for x, y in zip(images.split(256), targets.split(256)):
        padded = F.pad(x, (shift,) * 4, mode="reflect")
        shifted_views = [
            padded[:, :, top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]
            .contiguous(memory_format=torch.channels_last)
            for top, left in offsets
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = view_logits(final_model, x, shifted_views)
            logits.lerp_(view_logits(snapshot, x, shifted_views), 0.25)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / targets.numel()

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError("A compatible torchvision installation is required to load CIFAR-10.") from error

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_targets = subset_tensors(full, train, device)
    val_images, val_targets = subset_tensors(full, val, device)
    del full, train, val, _

    std, mean = torch.std_mean(train_images, dim=(0, 1, 2), unbiased=False)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    val_images = val_images.permute(0, 3, 1, 2)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    train_images = train_images.permute(0, 3, 1, 2)
    model.stem.fit(train_images)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    del train_images
    axis = torch.arange(IMAGE_SIZE, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.00085,
        betas=(0.9, 0.99975),
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995), use_buffers=True)
    steps_per_epoch = math.ceil(train_targets.numel() / BATCH_SIZE)
    warmup_steps = steps_per_epoch // 2
    decay_start = 4 * steps_per_epoch
    total_steps = EPOCHS * steps_per_epoch

    def lr_scale(step):
        if step < warmup_steps:
            return 0.1 + 0.9 * step / warmup_steps
        progress = max(0, step - decay_start) / (total_steps - decay_start)
        return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    model.train()
    for epoch in range(EPOCHS):
        cutout_probability = 0.5 * min(1.0, (EPOCHS - 1 - epoch) / 3)
        order = torch.randperm(train_targets.numel(), device=device)
        epoch_loss = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, axis, cutout_probability)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_targets[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if epoch >= EPOCHS // 2:
                averaged.update_parameters(model)
            epoch_loss += loss.detach() * indices.numel()
        if epoch + 1 == EPOCHS - 2:
            snapshot = deepcopy(averaged.module)
        print(f"epoch {epoch + 1} train_loss {epoch_loss.item() / train_targets.numel():.4f}", flush=True)

    print(f"val_acc: {accuracy(averaged, snapshot, val_images, val_targets, use_amp):.4f}")

if __name__ == "__main__":
    main()