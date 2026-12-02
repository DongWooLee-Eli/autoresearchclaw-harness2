"""Find the first measured 50% validation accuracy on the fixed CIFAR-10 split."""
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10

def subset_tensors(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().mul_(4.0 / 255).sub_(2.0)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[indices].to(device)
    return images.contiguous(memory_format=torch.channels_last), labels

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
        for x, y in zip(images.split(512), labels.split(512)):
            logits = model(x).float() + model(x.flip((3,))).float()
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in ((0, 0), (4, 4)):
                shifted = padded[:, :, row:row + 32, col:col + 32]
                logits += 0.5 * (model(shifted).float() + model(shifted.flip((3,))).float())
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def learning_rate(step):
    if step <= 12:
        return 0.003 * (0.2 + 0.8 * step / 12)
    progress = min(1.0, (step - 12) / 260)
    return 0.0006 + 0.0012 * (1.0 + math.cos(math.pi * progress))

def conv_learning_rate(step):
    if step <= 6:
        return 0.0042 * (0.2 + 0.8 * step / 6)
    if step <= 36:
        progress = (step - 6) / 30
        return 0.0020 + 0.0011 * (1.0 + math.cos(math.pi * progress))
    progress = min(1.0, (step - 36) / 200)
    return 0.0006 + 0.0007 * (1.0 + math.cos(math.pi * progress))

def orthogonal_update(matrix):
    # Work on the smaller Gram matrix for wide convolutional kernels.
    update = matrix.to(torch.bfloat16 if matrix.is_cuda else torch.float32)
    update = update / (matrix.norm() + 1e-7)
    for _ in range(5):
        gram = update @ update.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        update = 3.4445 * update + polynomial @ update
    return update

class ConvMuonAdamW(torch.optim.AdamW):
    def __init__(self, model, lr, fused):
        trainable = [p for p in model.parameters() if p.requires_grad]
        super().__init__(
            [
                {"params": [p for p in trainable if p.ndim != 4]},
                {"params": [p for p in trainable if p.ndim == 4]},
            ],
            lr=lr, weight_decay=0.01, fused=fused,
        )

    @torch.no_grad()
    def step(self):
        conv_group = self.param_groups[1]
        lr = conv_group["lr"]
        for weight in conv_group["params"]:
            grad = weight.grad
            if grad is None:
                continue
            state = self.state[weight]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(weight)
            momentum = state["momentum_buffer"]
            momentum.lerp_(grad, 0.15)
            direction = grad.lerp(momentum, 0.85).flatten(1)
            update = orthogonal_update(direction).reshape_as(weight)
            scale = 0.8 * math.sqrt(max(direction.shape))
            weight.mul_(1.0 - lr * conv_group["weight_decay"])
            weight.add_(update, alpha=-lr * scale)
            # The convolution weights have already received their update.
            weight.grad = None
        super().step()

def main():
    start = time.monotonic()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = subset_tensors(full, train.indices, device)
    val_x, val_y = subset_tensors(full, val.indices, device)
    del full, train, val, _

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_x)
    optimizer = ConvMuonAdamW(model, lr=0.003, fused=device.type == "cuda")

    steps = 0
    score = 10**9
    val_acc = 0.0
    next_check = 10
    steps_per_epoch = math.ceil(train_y.numel() / BATCH_SIZE)
    for _ in range(EPOCHS):
        permutation = torch.randperm(train_y.numel(), device=device)
        for indices in permutation.split(BATCH_SIZE):
            x, y = train_x[indices], train_y[indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip((3,)), x)
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.param_groups[1]["lr"] = conv_learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            steps += 1

            time_limit = time.monotonic() - start >= 265
            if steps == next_check or steps == EPOCHS * steps_per_epoch or time_limit:
                val_acc = accuracy(model, val_x, val_y)
                if val_acc >= 0.50:
                    score = steps
                    break
                if time_limit:
                    break
                next_check = steps + (1 if steps < 64 or val_acc >= 0.48 else 4)
        else:
            continue
        break

    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()