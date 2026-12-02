"""Train on the fixed CIFAR-10 subset and report full validation accuracy."""
import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN, whitening_filters

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PEAK_LR = 0.001
EMA_DECAY = 0.995
WHITENING_LR_SCALE = 0.15
PAD = 4

def load_subset(subset, device):
    images = torch.from_numpy(subset.dataset.data[subset.indices]).to(device)
    labels = torch.tensor(subset.dataset.targets, device=device)[subset.indices]
    return images, labels

def augment(padded, indices, pixels):
    count = indices.numel()
    device = padded.device
    offsets = torch.randint(2 * PAD + 1, (2, count, 1, 1), device=device)
    rows = pixels[None, :, None] + offsets[0]
    columns = pixels[None, None, :]
    flip = torch.rand(count, 1, 1, device=device) < 0.5
    columns = torch.where(flip, 31 - columns, columns) + offsets[1]
    return padded[indices[:, None, None], rows, columns]

def cutout(images, pixels):
    device = images.device
    count = images.size(0)
    centers = torch.randint(32, (2, count, 1, 1), device=device)
    rows = pixels[None, :, None] - centers[0]
    columns = pixels[None, None, :] - centers[1]
    erase = (rows >= -4) & (rows < 4) & (columns >= -4) & (columns < 4)
    erase &= torch.rand(count, 1, 1, device=device) < 0.5
    return images.masked_fill(erase[..., None], 0.0)

def normalize(images, mean, std):
    return ((images.float() / 255.0 - mean) / std).permute(0, 3, 1, 2)

def ema_update(averaged, current, num_averaged):
    if averaged[0].is_floating_point():
        torch._foreach_lerp_(averaged, current, 1.0 - EMA_DECAY)
    else:
        for dst, src in zip(averaged, current):
            dst.copy_(src)

@torch.no_grad()
def accuracy(model, images, labels, mean, std, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x, mean, std)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x).float() + model(x.flip(-1)).float()
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for top, left in ((0, 2), (4, 2), (2, 0), (2, 4)):
                view = padded[:, :, top:top + 32, left:left + 32]
                view = view.contiguous(memory_format=torch.channels_last)
                logits += 0.25 * (model(view).float() + model(view.flip(-1)).float())
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(train, device)
    val_images, val_labels = load_subset(val, device)

    train_float = train_images.float() / 255.0
    mean = train_float.mean(dim=(0, 1, 2))
    std = train_float.std(dim=(0, 1, 2), unbiased=False)
    train_float.sub_(mean).div_(std)
    train_nchw = train_float.permute(0, 3, 1, 2)
    filters = whitening_filters(train_nchw)
    padded = F.pad(
        train_nchw, (PAD, PAD, PAD, PAD), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    del train_images, train_float, train_nchw
    pixels = torch.arange(32, device=device)

    model = CNN(filters).to(device=device, memory_format=torch.channels_last)
    average = AveragedModel(model, multi_avg_fn=ema_update, use_buffers=True)
    backbone = [param for param in model.parameters() if param is not model.whitening]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr_scale": 1.0},
            {
                "params": [model.whitening],
                "lr_scale": WHITENING_LR_SCALE,
                "weight_decay": 0.0,
            },
        ],
        lr=PEAK_LR, weight_decay=0.02, fused=device.type == "cuda",
    )
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    decay_start = 3 * steps_per_epoch
    step = 0
    model.train()

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        epoch_loss = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                multiplier = (step + 1) / warmup_steps
            elif step < decay_start:
                multiplier = 1.0
            else:
                progress = (step - decay_start) / (total_steps - decay_start - 1)
                multiplier = 0.05 + 0.95 * (1.0 + math.cos(math.pi * progress)) / 2.0
            for group in optimizer.param_groups:
                group["lr"] = PEAK_LR * multiplier * group["lr_scale"]

            x = augment(padded, indices, pixels)
            if epoch >= 2:
                x = cutout(x, pixels)
            x = x.permute(0, 3, 1, 2)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(x), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            if epoch >= 2:
                average.update_parameters(model)
            epoch_loss += loss.detach() * indices.numel()
            step += 1

        print(f"epoch {epoch + 1} train_loss {epoch_loss.item() / len(train):.4f}")

    val_acc = accuracy(average, val_images, val_labels, mean, std, device)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()