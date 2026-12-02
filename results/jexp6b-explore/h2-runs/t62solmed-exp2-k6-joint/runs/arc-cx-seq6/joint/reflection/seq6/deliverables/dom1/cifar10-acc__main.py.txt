import copy
from itertools import product

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 10
PADDING = 4
EMA_START_EPOCH = 5
EMA_WEIGHT = 1.0 - 0.975 ** (BATCH_SIZE / 100)
EVAL_PADDING = 2
EVAL_AXIS_WEIGHTS = (2, 2, 3, 2, 2)

def load_subset(dataset, subset, device):
    indices = subset.indices
    images = torch.from_numpy(dataset.data[indices]).to(
        device=device, dtype=torch.float32
    )
    images = images.div_(255).sub_(0.5)
    targets = torch.tensor(dataset.targets, dtype=torch.long)[indices].to(device)
    return images, targets

def augment(images, coordinates):
    count = images.shape[0]
    device = images.device
    shifts = torch.randint(2 * PADDING + 1, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    rows = coordinates.view(1, 32, 1) + shifts[0]
    columns = coordinates.view(1, 1, 32)
    columns = torch.where(flip, 31 - columns, columns) + shifts[1]
    batch_indices = torch.arange(count, device=device).view(-1, 1, 1)
    return images[batch_indices, rows, columns].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, targets, mixed_precision):
    model.train(False)
    views = [
        (row, col, row_weight * col_weight)
        for (row, row_weight), (col, col_weight) in product(
            enumerate(EVAL_AXIS_WEIGHTS), repeat=2
        )
    ]
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
        for batch, labels in zip(images.split(256), targets.split(256)):
            batch = batch.permute(0, 3, 1, 2)
            height, width = batch.shape[-2:]
            padded = F.pad(batch, (EVAL_PADDING,) * 4, mode="reflect")
            logits = torch.zeros(
                (batch.shape[0], 10), device=images.device, dtype=torch.float32
            )
            for row, col, weight in views:
                crop = padded[:, :, row:row + height, col:col + width]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits.add_(model(crop).float(), alpha=weight)
                logits.add_(model(crop.flip((-1,))).float(), alpha=weight)
            correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / targets.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full,
        [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )
    train_images, train_targets = load_subset(full, train, device)
    val_images, val_targets = load_subset(full, val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[::5].permute(0, 3, 1, 2))

    padded_train = F.pad(
        train_images.permute(0, 3, 1, 2),
        (PADDING,) * 4,
        mode="reflect",
    ).permute(0, 2, 3, 1).contiguous()
    coordinates = torch.arange(32, device=device)

    decay_parameters = []
    other_parameters = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            group = decay_parameters if parameter.ndim > 1 else other_parameters
            group.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": 0.02},
            {"params": other_parameters, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.99),
        fused=device.type == "cuda",
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.0010,
        epochs=EPOCHS,
        steps_per_epoch=(len(train) + BATCH_SIZE - 1) // BATCH_SIZE,
        pct_start=0.15,
        div_factor=12,
        final_div_factor=30,
        cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        if epoch == EMA_START_EPOCH:
            averaged = copy.deepcopy(model).requires_grad_(False)
            source = [p.detach() for p in model.parameters() if p.requires_grad]
            destination = [
                avg for p, avg in zip(model.parameters(), averaged.parameters())
                if p.requires_grad
            ]
            source_stats = [
                buf for buf in model.buffers() if buf.is_floating_point()
            ]
            destination_stats = [
                buf for buf in averaged.buffers() if buf.is_floating_point()
            ]

        order = torch.randperm(len(train), device=device)
        loss_sum = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            batch = augment(padded_train[indices], coordinates)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=mixed_precision
            ):
                logits = model(batch)
                loss = F.cross_entropy(
                    logits, train_targets[indices], label_smoothing=0.05
                )
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum.add_(loss.detach(), alpha=indices.numel())

            if epoch >= EMA_START_EPOCH:
                torch._foreach_lerp_(destination, source, EMA_WEIGHT)
                torch._foreach_lerp_(destination_stats, source_stats, EMA_WEIGHT)

        mean_loss = loss_sum.item() / len(train)
        print(f"epoch {epoch + 1} mean_train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_targets, mixed_precision)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()