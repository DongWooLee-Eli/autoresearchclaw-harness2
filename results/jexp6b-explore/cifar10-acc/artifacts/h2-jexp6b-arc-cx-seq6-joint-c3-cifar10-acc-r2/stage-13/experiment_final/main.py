"""Train once on the fixed CIFAR-10 subset and report final validation accuracy."""

import copy
import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
EARLY_BATCH_SIZE = 8
LATE_BATCH_SIZE = 16
SWITCH_EPOCH = 7
PEAK_LR = 0.00105

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.project_norm = nn.BatchNorm2d(out_channels)
        self.conv1 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.norm2 = nn.BatchNorm2d(out_channels)
        nn.init.constant_(self.norm2.weight, 0.3)

    def forward(self, x):
        x = F.max_pool2d(self.project(x), 2, ceil_mode=True)
        x = F.gelu(self.project_norm(x))
        residual = F.gelu(self.norm1(self.conv1(x)))
        return F.gelu(x + self.norm2(self.conv2(residual)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 54, 3, bias=True)
        self.whiten.weight.requires_grad_(False)
        self.blocks = nn.Sequential(Block(54, 80), Block(80, 160), Block(160, 320))
        self.head = nn.Linear(320, 10)

    @torch.no_grad()
    def fit_whitening(self, images):
        patches = F.unfold(images[:1024].float(), kernel_size=3, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        mean = patches.mean(dim=0)
        patches = patches - mean
        covariance = patches.T @ patches / (len(patches) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.double())
        filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.01).sqrt()[:, None]
        filters = torch.cat((filters, -filters)).float()
        self.whiten.weight.copy_(filters.reshape(54, 3, 3, 3))
        self.whiten.bias.copy_(-(filters @ mean))

    def forward(self, x):
        # Extend the input by one pixel to retain a 31×31 stem output.
        x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        x = self.blocks(F.gelu(self.whiten(x)))
        spatial_max = x.amax(dim=(2, 3))
        spatial_mean = x.mean(dim=(2, 3))
        return self.head(0.7 * spatial_max + 0.3 * spatial_mean)

def preprocess(images):
    return images.float().div_(255).sub_(0.5).div_(0.25)

def augment(padded, positions):
    batch_size = len(padded)
    device = padded.device
    offsets = torch.randint(9, (2, batch_size, 1, 1), device=device)
    row = positions.view(1, 32, 1)
    col = positions.view(1, 1, 32)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    images = padded[
        torch.arange(batch_size, device=device)[:, None, None],
        row + offsets[0],
        torch.where(flip, 31 - col, col) + offsets[1],
    ]
    centers = torch.randint(32, (2, batch_size, 1, 1), device=device)
    dy, dx = row - centers[0], col - centers[1]
    erased = (dy >= -3) & (dy < 3) & (dx >= -3) & (dx < 3)
    return images.masked_fill_(erased[..., None], 0).permute(0, 3, 1, 2)

def validation_logits(model, images):
    # Average the center view and nearby translations, with both orientations.
    logits = model(images).float() + model(images.flip(-1)).float()
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
    for dy, dx, weight in (
        (-2, 0, 0.25), (2, 0, 0.25), (0, -2, 0.25), (0, 2, 0.25),
        (-2, -2, 0.125), (-2, 2, 0.125), (2, -2, 0.125), (2, 2, 0.125),
    ):
        row, col = dy + 2, dx + 2
        view = padded[:, :, row:row + 32, col:col + 32].contiguous(
            memory_format=torch.channels_last
        )
        logits.add_(model(view).float(), alpha=weight)
        logits.add_(model(view.flip(-1)).float(), alpha=weight)
    return logits

def main():
    from torchvision.datasets import CIFAR10

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    torch.backends.cudnn.benchmark = use_cuda

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    pixels = torch.from_numpy(full.data)
    targets = torch.tensor(full.targets)
    train_images = preprocess(pixels[train.indices]).permute(0, 3, 1, 2)
    train_labels = targets[train.indices].to(device)
    val_images = pixels[val.indices]
    val_labels = targets[val.indices].to(device)

    model = CNN()
    model.fit_whitening(train_images)
    model = model.to(device=device, memory_format=torch.channels_last)
    padded = F.pad(train_images.to(device), (4, 4, 4, 4), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    positions = torch.arange(32, device=device)
    ema = copy.deepcopy(model).train(False).requires_grad_(False)

    params = [p for p in model.parameters() if p.requires_grad]
    ema_params = [p for p, source in zip(ema.parameters(), model.parameters())
                  if source.requires_grad]
    stats = [b for b in model.buffers() if b.is_floating_point()]
    ema_stats = [b for b in ema.buffers() if b.is_floating_point()]
    opt = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=0.025, fused=use_cuda)

    def precision():
        return torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()

    scheduled_peak = PEAK_LR * math.sqrt(EARLY_BATCH_SIZE / LATE_BATCH_SIZE)
    step = 0
    for epoch in range(EPOCHS):
        batch_size = EARLY_BATCH_SIZE if epoch < SWITCH_EPOCH else LATE_BATCH_SIZE
        batches_per_epoch = math.ceil(len(train) / batch_size)
        ema_rate = 1 / (0.32 * batches_per_epoch)
        order = torch.randperm(len(train), device=device)
        for batch, indices in enumerate(order.split(batch_size)):
            time = epoch + batch / max(1, batches_per_epoch - 1)
            if time < 0.8:
                scale = 0.15 + 0.85 * time / 0.8
            elif time < 4:
                scale = 1.0
            else:
                progress = (time - 4) / (EPOCHS - 4)
                scale = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            opt.param_groups[0]["lr"] = scheduled_peak * scale

            x = augment(padded[indices], positions)
            opt.zero_grad(set_to_none=True)
            with precision():
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            opt.step()
            with torch.no_grad():
                update = max(ema_rate, 1 / (step + 1))
                torch._foreach_lerp_(ema_params, params, update)
                torch._foreach_lerp_(ema_stats, stats, update)
            step += 1
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)

    correct = torch.zeros((), dtype=torch.long, device=device)
    with torch.inference_mode(), precision():
        for pixels_batch, labels in zip(val_images.split(256), val_labels.split(256)):
            x = preprocess(pixels_batch.to(device)).permute(0, 3, 1, 2)
            logits = validation_logits(ema, x)
            correct += (logits.argmax(dim=1) == labels).sum()
    print(f"val_acc: {correct.item() / len(val):.4f}")

if __name__ == "__main__":
    main()