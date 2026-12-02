"""Train on the fixed EuroSAT subset and report held-out validation accuracy."""
from copy import deepcopy
from itertools import product
from math import cos, pi

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from model import CNN

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 16
PEAK_LR = 0.0012
RESTART_EPOCH = 7

def augment(images):
    shape = (images.size(0), 1, 1, 1)
    device = images.device
    for dims in ((-1,), (-2,)):
        mask = torch.rand(shape, device=device) < 0.5
        images = torch.where(mask, images.flip(dims), images)
    mask = torch.rand(shape, device=device) < 0.5
    images = torch.where(mask, images.transpose(-1, -2), images)

    contrast = 0.85 + 0.30 * torch.rand(shape, device=device)
    brightness = 0.16 * (torch.rand(shape, device=device) - 0.5)
    return images * contrast + brightness

def learning_rate(step, steps_per_epoch):
    restart_step = RESTART_EPOCH * steps_per_epoch
    if step < restart_step:
        warmup_steps = max(1, steps_per_epoch // 2)
        if step < warmup_steps:
            return PEAK_LR * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / (restart_step - warmup_steps - 1)
        peak = PEAK_LR
    else:
        progress = (step - restart_step) / ((EPOCHS - RESTART_EPOCH) * steps_per_epoch - 1)
        peak = 0.5 * PEAK_LR
    return peak * (0.05 + 0.95 * (1 + cos(pi * progress)) / 2)

def floating_state(model):
    return [
        value for value in (*model.parameters(), *model.buffers())
        if value.is_floating_point()
    ]

@torch.inference_mode()
def accuracy(checkpoints, loader, device, mean, std):
    for model, _ in checkpoints:
        model.eval()
    correct = torch.zeros((), device=device, dtype=torch.long)
    for images, labels in loader:
        images = (images.to(device, non_blocking=True) - mean) / std
        labels = labels.to(device, non_blocking=True)
        logits = torch.zeros((images.size(0), 10), device=device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            for transpose, flip_rows, flip_cols in product((False, True), repeat=3):
                view = images.transpose(-1, -2) if transpose else images
                dims = tuple(dim for dim, flip in ((-2, flip_rows), (-1, flip_cols)) if flip)
                if dims:
                    view = view.flip(dims)
                view = view.contiguous(memory_format=torch.channels_last)
                for model, weight in checkpoints:
                    logits.add_(model(view).float(), alpha=weight)
        correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True

    x, y = torch.load(DATA_PATH, map_location="cpu")
    dataset = TensorDataset(x.float() / 255, y)
    train, val, _, _ = random_split(
        dataset, [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    train_images = dataset.tensors[0][train.indices]
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True).to(device)
    std = train_images.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6).to(device)
    del train_images, x, y
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, pin_memory=use_cuda)
    val_loader = DataLoader(val, batch_size=128, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.015)
    averaged = deepcopy(model).requires_grad_(False)
    source = floating_state(model)
    target = floating_state(averaged)
    steps_per_epoch = len(train_loader)

    model.train()
    for epoch in range(EPOCHS):
        for batch_idx, (images, labels) in enumerate(train_loader):
            step = epoch * steps_per_epoch + batch_idx
            optimizer.param_groups[0]["lr"] = learning_rate(step, steps_per_epoch)
            images = (augment(images.to(device, non_blocking=True)) - mean) / std
            images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                loss = F.cross_entropy(model(images), labels, label_smoothing=0.03)
            loss.backward()
            optimizer.step()

            if epoch >= 2:
                weight = 1.0 if step == 2 * steps_per_epoch else 0.006
                with torch.no_grad():
                    torch._foreach_lerp_(target, source, weight)
        print(f"epoch {epoch + 1} train_loss {loss.item():.4f}", flush=True)
        if epoch + 1 == RESTART_EPOCH:
            first_checkpoint = deepcopy(averaged)

    checkpoints = ((first_checkpoint, 0.30), (averaged, 0.70))
    val_acc = accuracy(checkpoints, val_loader, device, mean, std)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()