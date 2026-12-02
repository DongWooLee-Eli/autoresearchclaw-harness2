"""Train once on the fixed CIFAR-10 subset and report validation accuracy."""

import torch
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 12
CONV_LR = 0.0033
OTHER_LR = 0.0010

def orthogonalize(matrix):
    """Approximate the polar factor of a flattened convolution update."""
    transpose = matrix.shape[0] > matrix.shape[1]
    if transpose:
        matrix = matrix.T
    matrix = matrix / matrix.norm().clamp_min(1e-7)
    if matrix.is_cuda and torch.cuda.is_bf16_supported():
        matrix = matrix.to(torch.bfloat16)
    for _ in range(5):
        gram = matrix @ matrix.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        matrix = 3.4445 * matrix + polynomial @ matrix
    return matrix.T if transpose else matrix

class ConvMomentum(Optimizer):
    def __init__(self, params, lr, weight_decay):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=0.975))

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
                matrix = grad.lerp(buffer, momentum).flatten(1)
                update = orthogonalize(matrix).float().reshape_as(param)
                scale = 0.2 * max(matrix.shape) ** 0.5
                param.mul_(1 - lr * group["weight_decay"])
                param.add_(update, alpha=-lr * scale)

def load_data(device):
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    images = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, dtype=torch.long)
    train_x = images[train.indices].contiguous().to(device, dtype=torch.float32).div_(255)
    val_x = images[val.indices].contiguous().to(device, dtype=torch.float32).div_(255)
    mean = train_x.mean(dim=(0, 1, 2))
    std = train_x.std(dim=(0, 1, 2)).clamp_min_(1e-6)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    train_y = labels[train.indices].to(device)
    val_y = labels[val.indices].to(device)
    return train_x.permute(0, 3, 1, 2), train_y, val_x.permute(0, 3, 1, 2), val_y

def augment(x, pixels, cutout_prob, strength):
    count = len(x)
    device = x.device
    rotate_scale = torch.rand(count, device=device) < 0.6
    angle = (torch.rand(count, device=device) * 0.42 - 0.21) * rotate_scale * strength
    scale = 1 + (torch.rand(count, device=device) * 0.30 - 0.15) * rotate_scale * strength
    cos = angle.cos() * scale
    sin = angle.sin() * scale
    flip = torch.randint(0, 2, (count,), device=device) * 2 - 1
    max_shift = round(4 * strength)
    dx, dy = torch.randint(-max_shift, max_shift + 1, (2, count), device=device) / 15.5
    theta = torch.stack((cos * flip, -sin, dx, sin * flip, cos, dy), dim=1)
    grid = F.affine_grid(theta.reshape(count, 2, 3), x.shape, align_corners=True)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=True)
    contrast = torch.rand(count, 1, 1, 1, device=device) * 0.4 + 0.8
    brightness = torch.rand(count, 1, 1, 1, device=device) * 0.3 - 0.15
    x = x * contrast + brightness
    if cutout_prob:
        centers = torch.randint(0, 32, (2, count, 1), device=device)
        mask_rows = (pixels - centers[0]).abs() < 5
        mask_cols = (pixels - centers[1]).abs() < 5
        enabled = torch.rand(count, 1, 1, device=device) < cutout_prob
        mask = mask_rows[:, :, None] & mask_cols[:, None, :] & enabled
        x.masked_fill_(mask[:, None, :, :], 0)
    return x.contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def accuracy(model, images, labels, mixed_precision):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            logits = model(x).float() + model(x.flip((-1,))).float()
            for top, left in ((0, 2), (4, 2), (2, 0), (2, 4)):
                view = padded[:, :, top:top + 32, left:left + 32]
                view = view.contiguous(memory_format=torch.channels_last)
                logits += 0.25 * (model(view).float() + model(view.flip((-1,))).float())
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    train_x, train_y, val_x, val_y = load_data(device)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x)
    pixels = torch.arange(32, device=device)

    conv_params = []
    other_params = []
    for param in model.parameters():
        if param.requires_grad:
            (conv_params if param.ndim == 4 else other_params).append(param)
    conv_optimizer = ConvMomentum(conv_params, lr=CONV_LR, weight_decay=0.02)
    other_optimizer = torch.optim.AdamW(
        other_params, lr=OTHER_LR, weight_decay=0.02, fused=device.type == "cuda"
    )
    steps_per_epoch = (len(train_y) + BATCH_SIZE - 1) // BATCH_SIZE
    optimizers = (conv_optimizer, other_optimizer)
    schedules = tuple(
        torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=peak_lr, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
            pct_start=0.10, div_factor=10, final_div_factor=20, cycle_momentum=False,
        )
        for optimizer, peak_lr in zip(optimizers, (CONV_LR, OTHER_LR))
    )
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9925), use_buffers=True)

    for epoch in range(EPOCHS):
        model.train()
        strength = 0.5 if epoch >= 8 else 1.0
        cutout_prob = 0.5 * strength if epoch > 0 else 0.0
        order = torch.randperm(len(train_y), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(train_x[indices], pixels, cutout_prob, strength)
            model.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.05)
            loss.backward()
            for optimizer, schedule in zip(optimizers, schedules):
                optimizer.step()
                schedule.step()
            averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_x, val_y, mixed_precision)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()