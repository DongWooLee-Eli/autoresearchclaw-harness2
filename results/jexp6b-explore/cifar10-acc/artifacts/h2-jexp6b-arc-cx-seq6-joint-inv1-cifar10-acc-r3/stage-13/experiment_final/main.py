"""Train once on the fixed CIFAR-10 subset and score the final model."""

import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 100

def load_subset(full, indices, device):
    images = torch.from_numpy(full.data[indices]).to(device, dtype=torch.float32)
    labels = torch.as_tensor(full.targets, dtype=torch.long)[indices].to(device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augment(padded, indices, grid):
    # Each image gets an independent reflected crop and horizontal flip.
    batch = len(indices)
    row, col = torch.randint(9, (2, batch, 1, 1), device=padded.device)
    flip = torch.rand(batch, 1, 1, device=padded.device) < 0.5
    cols = torch.where(flip, 31 - grid, grid) + col
    rows = grid.view(1, 32, 1) + row
    crops = padded[indices[:, None, None], rows, cols]
    return crops.permute(0, 3, 1, 2)

def validation_logits(model, x):
    # Give the centered pair half the weight and share the rest across shifts.
    logits = model(x).float() + model(x.flip((3,))).float()
    padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
    for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
        crop = padded[:, :, row:row + 32, col:col + 32].contiguous(
            memory_format=torch.channels_last
        )
        shifted = model(crop).float() + model(crop.flip((3,))).float()
        logits.add_(shifted, alpha=0.25)
    return logits

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train.indices, device)
    val_x, val_y = load_subset(full, val.indices, device)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)
    padded = F.pad(train_x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
    grid = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_x)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=0.002,
        weight_decay=0.02,
        fused=use_amp,
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.002, total_steps=EPOCHS * steps_per_epoch,
        pct_start=0.15, div_factor=10, final_div_factor=100, cycle_momentum=False,
    )

    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, grid)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            schedule.step()

    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    with torch.inference_mode(), torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=use_amp
    ):
        for x, y in zip(val_x.split(250), val_y.split(250)):
            logits = validation_logits(model, x)
            correct += (logits.argmax(dim=1) == y).sum()
    print(f"val_acc: {correct.item() / len(val):.4f}")

if __name__ == "__main__":
    main()