"""Train on the fixed CIFAR-10 subset and score the held-out split."""

import math

import torch
import torchvision
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 40
PEAK_LR = 0.0016
PADDING = 4
ERASE_SIZE = 8
ERASE_PROBABILITY = 0.5

def split_tensors(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device, dtype=torch.float32)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[subset.indices].to(device)
    return images / 255.0, labels

def augment(padded_images, indices, coordinates):
    device = indices.device
    batch_size = len(indices)
    offsets = torch.randint(2 * PADDING + 1, (2, batch_size, 1, 1), device=device)
    flip = torch.rand(batch_size, 1, 1, device=device) < 0.5
    rows = offsets[0] + coordinates.view(1, 32, 1)
    columns = coordinates.view(1, 1, 32)
    columns = offsets[1] + torch.where(flip, 31 - columns, columns)
    images = padded_images[indices[:, None, None], rows, columns]

    corners = torch.randint(33 - ERASE_SIZE, (2, batch_size, 1, 1), device=device)
    erase = torch.rand(batch_size, 1, 1, device=device) < ERASE_PROBABILITY
    patch_rows = coordinates.view(1, 32, 1) - corners[0]
    patch_columns = coordinates.view(1, 1, 32) - corners[1]
    mask = erase & (patch_rows >= 0) & (patch_rows < ERASE_SIZE)
    mask = mask & (patch_columns >= 0) & (patch_columns < ERASE_SIZE)
    images.masked_fill_(mask.unsqueeze(-1), 0.0)
    return images.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(250), labels.split(250)):
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            logits = model(x).float() + model(x.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = device.type == "cuda"

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))
    train_images, train_labels = split_tensors(full, train, device)
    val_images, val_labels = split_tensors(full, val, device)
    std, mean = torch.std_mean(train_images, dim=(0, 1, 2))
    train_images = ((train_images - mean) / std).permute(0, 3, 1, 2)
    val_images = ((val_images - mean) / std).permute(0, 3, 1, 2)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1).contiguous()
    coordinates = torch.arange(32, device=device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.992), use_buffers=True)

    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim > 1]},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    for epoch in range(EPOCHS):
        indices = torch.randperm(len(train_labels), device=device)
        loss_sum = torch.zeros((), device=device)
        for batch, selection in enumerate(indices.split(BATCH_SIZE)):
            step = epoch * steps_per_epoch + batch
            if step < steps_per_epoch:
                lr_scale = 0.1 + 0.9 * step / steps_per_epoch
            else:
                progress = (step - steps_per_epoch) / (total_steps - steps_per_epoch - 1)
                lr_scale = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = PEAK_LR * lr_scale

            x = augment(padded, selection, coordinates)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), train_labels[selection], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(selection)
            if epoch >= EPOCHS // 2:
                ema.update_parameters(model)
        mean_loss = loss_sum.item() / len(train_labels)
        print(f"epoch {epoch + 1:02d} train_loss {mean_loss:.4f}", flush=True)

    val_acc = accuracy(ema, val_images, val_labels)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()