"""Train on the fixed CIFAR-10 subset and report the first validation hit."""
from copy import deepcopy
import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
EMA_UPDATE_WEIGHT = 0.125

class ExplicitPaddingCNN(CNN):
    def __init__(self):
        super().__init__()
        self.stem.padding = (0, 0)

    def forward(self, x):
        # A 2x2 stride-one stem needs one zero column and row on the far edges.
        return super().forward(F.pad(x, (0, 1, 0, 1)))

def load_subset(full, subset, device, dtype):
    indices = torch.as_tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].permute(0, 3, 1, 2)
    images = images.to(device=device, dtype=dtype, memory_format=torch.channels_last)
    images.mul_(1 / 255).sub_(0.5)
    labels = torch.as_tensor(full.targets)[indices].to(device)
    return images, labels

@torch.inference_mode()
def accuracy(model, images, labels, use_cuda):
    model.eval()
    correct = labels.new_zeros(())
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x).float() + model(x.flip((-1,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(0)
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    dtype = torch.bfloat16 if use_cuda else torch.float32
    train_x, train_y = load_subset(full, train, device, dtype)
    val_x, val_y = load_subset(full, val, device, dtype)

    model = ExplicitPaddingCNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_x)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=0.002,
        weight_decay=0.01,
        fused=use_cuda,
    )
    averaged_model = deepcopy(model).requires_grad_(False)
    live_weights = [p.detach() for p in model.parameters() if p.requires_grad]
    averaged_weights = [
        average
        for live, average in zip(model.parameters(), averaged_model.parameters())
        if live.requires_grad
    ]
    live_buffers = list(model.buffers())
    averaged_buffers = list(averaged_model.buffers())
    steps = 0
    reached = None
    val_acc = 0.0
    next_validation = 30
    final_step = EPOCHS * math.ceil(len(train) / BATCH_SIZE)

    for _ in range(EPOCHS):
        order = torch.randperm(train_y.numel(), device=device)
        for batch in order.split(BATCH_SIZE):
            steps += 1
            x = train_x[batch]
            flip = torch.rand((batch.numel(), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip((-1,)), x).contiguous(
                memory_format=torch.channels_last
            )
            progress = min(1.0, max(0.0, (steps - 8) / 172))
            lr = 0.0004 + 0.0008 * (1 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = lr * min(1.0, steps / 8)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(x), train_y[batch])
            loss.backward()
            optimizer.step()
            torch._foreach_lerp_(averaged_weights, live_weights, EMA_UPDATE_WEIGHT)

            if steps in (next_validation, final_step):
                # BatchNorm already maintains running statistics during training.
                torch._foreach_copy_(averaged_buffers, live_buffers)
                val_acc = accuracy(averaged_model, val_x, val_y, use_cuda)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                if 60 <= steps < 120:
                    next_validation = steps + 1
                elif steps < 180:
                    next_validation = steps + 5
                else:
                    next_validation = steps + 10
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()