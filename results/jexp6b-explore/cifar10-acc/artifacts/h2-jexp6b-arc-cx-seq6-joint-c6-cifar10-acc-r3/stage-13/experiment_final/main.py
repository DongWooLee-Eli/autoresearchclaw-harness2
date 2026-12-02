"""Train and evaluate a CIFAR-10 classifier on the fixed split."""

import copy
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

class Muon(torch.optim.Optimizer):
    """Apply momentum with an orthogonalized update to convolution kernels."""

    def __init__(self, parameters, lr, momentum=0.95, weight_decay=0.03):
        super().__init__(
            parameters, dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        )

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            for weight in group["params"]:
                grad = weight.grad
                if grad is None:
                    continue
                state = self.state[weight]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(weight)
                buffer = state["momentum_buffer"]
                buffer.lerp_(grad, 1 - momentum)
                update = grad.lerp(buffer, momentum).flatten(1)
                rows, cols = update.shape
                # Convolution kernels here have at least as many inputs as outputs.
                update = update / update.norm().clamp_min(1e-7)
                if update.is_cuda:
                    update = update.to(torch.bfloat16)
                for _ in range(5):
                    gram = update @ update.T
                    polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
                    update = 3.4445 * update + polynomial @ update
                weight.mul_(1 - lr * group["weight_decay"])
                step_size = lr * 0.2 * math.sqrt(max(rows, cols))
                weight.add_(update.reshape_as(weight), alpha=-step_size)

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    images = images.permute(0, 3, 1, 2).div_(255)
    labels = torch.as_tensor(full.targets, device=device)[subset.indices]
    return images, labels

def augment(padded, positions):
    batch_size = len(padded)
    device = padded.device
    crop_offsets = torch.randint(9, (2, batch_size, 1, 1), device=device)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    rows = positions.view(1, 32, 1)
    cols = positions.view(1, 1, 32)
    batch = torch.arange(batch_size, device=device).view(-1, 1, 1)
    images = padded[
        batch,
        rows + crop_offsets[0],
        torch.where(flip, 31 - cols, cols) + crop_offsets[1],
    ]
    # Jitter exposure and contrast around the training-set channel means.
    contrast = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    brightness = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.12, 0.12)
    images.mul_(contrast).add_(brightness)

    cutout_centers = torch.randint(32, (2, batch_size, 1, 1), device=device)
    cutout = (
        ((rows - cutout_centers[0]).abs() < 4)
        & ((cols - cutout_centers[1]).abs() < 4)
        & (torch.rand(batch_size, 1, 1, device=device) < 0.5)
    )
    return images.masked_fill_(cutout[..., None], 0).permute(0, 3, 1, 2)

def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()

@torch.inference_mode()
def accuracy(checkpoints, images, labels):
    for model, _ in checkpoints:
        model.eval()
    views = (
        (2, 2, 0.60),
        (0, 2, 0.10),
        (4, 2, 0.10),
        (2, 0, 0.10),
        (2, 4, 0.10),
    )
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(128), labels.split(128)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        logits = torch.zeros((len(x), 10), device=images.device, dtype=torch.float32)
        with autocast(images.device):
            for row, col, view_weight in views:
                view = padded[:, :, row : row + 32, col : col + 32].contiguous(
                    memory_format=torch.channels_last
                )
                flipped = view.flip((3,))
                for model, model_weight in checkpoints:
                    prediction = model(view).float() + model(flipped).float()
                    logits.add_(prediction, alpha=0.5 * view_weight * model_weight)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    padded = F.pad(train_images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    positions = torch.arange(32, device=device)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    muon = Muon([p for p in parameters if p.ndim == 4], lr=0.0025)
    adam = torch.optim.AdamW(
        [p for p in parameters if p.ndim != 4], lr=0.0025, weight_decay=0.03
    )
    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch

    def lr_multiplier(step):
        if step < warmup_steps:
            return 0.15 + 0.85 * step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2

    muon_schedule = torch.optim.lr_scheduler.LambdaLR(muon, lr_multiplier)
    adam_schedule = torch.optim.lr_scheduler.LambdaLR(adam, lr_multiplier)
    average = copy.deepcopy(model)
    average_values = [
        parameter for parameter in average.parameters() if parameter.requires_grad
    ] + [buffer for buffer in average.buffers() if buffer.is_floating_point()]
    average.requires_grad_(False)
    current_values = [parameter.detach() for parameter in parameters] + [
        buffer for buffer in model.buffers() if buffer.is_floating_point()
    ]

    snapshot_weights = {7: 0.08, 8: 0.14, 9: 0.23}
    checkpoints = []
    model.train()
    for epoch in range(EPOCHS):
        permutation = torch.randperm(len(train_labels), device=device)
        loss_sum = torch.zeros((), device=device)
        for indices in permutation.split(BATCH_SIZE):
            images = augment(padded[indices], positions)
            model.zero_grad(set_to_none=True)
            with autocast(device):
                loss = F.cross_entropy(
                    model(images), train_labels[indices], label_smoothing=0.05
                )
            loss.backward()
            muon.step()
            adam.step()
            muon_schedule.step()
            adam_schedule.step()
            loss_sum.add_(loss.detach() * len(indices))
            if epoch > 0:
                torch._foreach_lerp_(average_values, current_values, 0.035)
        if epoch == 0:
            average.load_state_dict(model.state_dict())
        if epoch + 1 in snapshot_weights:
            checkpoints.append((copy.deepcopy(average), snapshot_weights[epoch + 1]))
        mean_loss = loss_sum.item() / len(train_labels)
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}", flush=True)

    checkpoints.append((average, 0.55))
    val_acc = accuracy(checkpoints, val_images, val_labels)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()