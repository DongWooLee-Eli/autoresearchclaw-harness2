"""Train once on the fixed CIFAR-10 split and report final validation accuracy."""

import math

import torch
import torchvision
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16

class ConvMuon(torch.optim.Optimizer):
    def __init__(self, params, lr):
        super().__init__(params, dict(lr=lr, momentum=0.95, weight_decay=0.02))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buffer = state["momentum_buffer"]
                buffer.lerp_(grad, 1 - momentum)
                direction = grad.lerp(buffer, momentum)
                update = orthogonalize(direction.flatten(1))
                scale = 0.2 * math.sqrt(max(update.shape))
                param.mul_(1 - lr * group["weight_decay"])
                param.add_(update.reshape_as(param), alpha=-lr * scale)

def orthogonalize(matrix):
    # Each row represents one convolution filter. Normalize before Newton-Schulz.
    dtype = torch.bfloat16 if matrix.is_cuda and torch.cuda.is_bf16_supported() else torch.float32
    norm = matrix.norm().clamp_min(1e-7)
    x = (matrix / norm).to(dtype)
    for _ in range(5):
        gram = x @ x.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + polynomial @ x
    return x

def load_split(device):
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, dtype=torch.long)

    def gather(split):
        indices = torch.tensor(split.indices, dtype=torch.long)
        x = images[indices].to(device).float().div_(255)
        return x, labels[indices].to(device)

    train_x, train_y = gather(train)
    val_x, val_y = gather(val)
    mean = train_x.mean(dim=(0, 1, 2))
    std = train_x.std(dim=(0, 1, 2))
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    return train_x.permute(0, 3, 1, 2), train_y, val_x.permute(0, 3, 1, 2), val_y

def random_crop_flip(padded, indices, pixels):
    count = len(indices)
    offsets = torch.randint(0, 9, (2, count, 1), device=padded.device)
    rows = pixels + offsets[0]
    flip = torch.rand((count, 1), device=padded.device) < 0.5
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    x = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]
    return x.permute(0, 3, 1, 2)

def cutmix(images, targets, pixels):
    count = len(images)
    device = images.device
    # One rectangle per image, with its realized area determining the label weight.
    sizes = torch.randint(12, 19, (2, count, 1), device=device)
    centers = torch.randint(0, 32, (2, count, 1), device=device)
    starts = centers - sizes // 2
    ends = starts + sizes
    inside = (pixels >= starts) & (pixels < ends)
    mask = inside[0, :, :, None] & inside[1, :, None, :]
    donor = torch.randperm(count, device=device)
    mixed = torch.where(mask[:, None], images[donor], images)
    fraction = mask.float().mean(dim=(1, 2))
    return mixed, targets[donor], fraction

@torch.inference_mode()
def accuracy(model, images, targets, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), targets.split(256)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = 4 * (model(x).float() + model(x.flip(-1)).float())
            for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
                view = padded[:, :, row:row + 32, col:col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                logits += model(view).float() + model(view.flip(-1)).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(targets)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    train_x, train_y, val_x, val_y = load_split(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    padded = F.pad(train_x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(32, device=device)

    conv_weights = []
    other_params = []
    for param in model.parameters():
        if param.requires_grad:
            (conv_weights if param.ndim == 4 else other_params).append(param)
    conv_optimizer = ConvMuon(conv_weights, lr=0.003)
    optimizer = torch.optim.AdamW(
        other_params,
        lr=0.0012,
        weight_decay=0.015,
        fused=device.type == "cuda",
    )
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.975))
    steps_per_epoch = math.ceil(len(train_y) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch

    warmup_steps = steps_per_epoch // 2
    decay_start = 2 * steps_per_epoch

    def lr_factor(step):
        if step < warmup_steps:
            return 0.2 + 0.8 * step / warmup_steps
        progress = max(0, step - decay_start) / (total_steps - decay_start)
        return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    conv_scheduler = torch.optim.lr_scheduler.LambdaLR(conv_optimizer, lr_factor)
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_y), device=device)
        for batch, indices in enumerate(order.split(BATCH_SIZE)):
            x = random_crop_flip(padded, indices, pixels)
            targets = train_y[indices]
            use_cutmix = 2 <= epoch < 8 and (batch + epoch) % 3 == 0
            if use_cutmix:
                x, donor_targets, fraction = cutmix(x, targets, pixels)

            conv_optimizer.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                if use_cutmix:
                    original_loss = F.cross_entropy(
                        logits, targets, label_smoothing=0.05, reduction="none"
                    )
                    donor_loss = F.cross_entropy(
                        logits, donor_targets, label_smoothing=0.05, reduction="none"
                    )
                    loss = torch.lerp(original_loss, donor_loss, fraction).mean()
                else:
                    loss = F.cross_entropy(logits, targets, label_smoothing=0.05)
            loss.backward()
            conv_optimizer.step()
            optimizer.step()
            conv_scheduler.step()
            scheduler.step()
            if epoch >= 6 and (batch % 4 == 0 or batch + 1 == steps_per_epoch):
                averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_x, val_y, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()