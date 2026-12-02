"""Train once on the CIFAR-10 subset and score the full validation split."""

from math import ceil

import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PEAK_LR = 0.0011
STEM_PEAK_LR = 0.00015
EMA_INTERVAL = 20
PADDING = 4

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(full.data)[indices].to(device, dtype=torch.float32)
    labels = torch.tensor(full.targets, dtype=torch.long)[indices].to(device)
    return images.div_(255), labels

def augment(padded, indices, pixels):
    batch_size = indices.numel()
    device = padded.device
    shifts = torch.randint(2 * PADDING + 1, (2, batch_size, 1), device=device)
    rows = pixels + shifts[0]
    flip = torch.rand(batch_size, 1, device=device) < 0.5
    cols = torch.where(flip, 31 - pixels, pixels) + shifts[1]
    images = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

    centers = torch.randint(32, (2, batch_size, 1), device=device)
    row_offset = pixels - centers[0]
    masked_rows = (row_offset >= -4) & (row_offset < 4)
    col_offset = pixels - centers[1]
    masked_cols = (col_offset >= -4) & (col_offset < 4)
    use_mask = torch.rand(batch_size, 1, 1, device=device) < 0.5
    mask = masked_rows[:, :, None] & masked_cols[:, None, :] & use_mask

    channel_mean = images.mean(dim=-1, keepdim=True)
    saturation = 0.8 + 0.4 * torch.rand(batch_size, 1, 1, 1, device=device)
    images = channel_mean + saturation * (images - channel_mean)
    return images.masked_fill_(mask[..., None], 0).permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for batch, targets in zip(images.split(256), labels.split(256)):
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = 3 * (model(batch).float() + model(batch.flip(-1)).float())
            for top, left in ((0, 0), (0, 4), (4, 0), (4, 4)):
                crop = padded[:, :, top : top + 32, left : left + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                logits += model(crop).float() + model(crop.flip(-1)).float()
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2))
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    train_images = train_images.permute(0, 3, 1, 2)
    val_images = val_images.permute(0, 3, 1, 2)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    stem_weight = model.stem.weight
    other_parameters = [
        parameter for parameter in model.parameters() if parameter is not stem_weight
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_parameters},
            {"params": [stem_weight], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        weight_decay=0.02,
    )
    batches_per_epoch = ceil(len(train) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[PEAK_LR, STEM_PEAK_LR],
        epochs=EPOCHS,
        steps_per_epoch=batches_per_epoch,
        pct_start=0.15,
        cycle_momentum=False,
        div_factor=5,
        final_div_factor=10,
    )
    averaged = AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(0.9), use_buffers=True
    )

    steps = 0
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        loss_sum = torch.zeros((), device=device)
        for indices in order.tensor_split(batches_per_epoch):
            images = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(
                    logits.float(), train_labels[indices], label_smoothing=0.05
                )
            loss.backward()
            optimizer.step()
            schedule.step()
            steps += 1
            if epoch >= 5 and steps % EMA_INTERVAL == 0:
                averaged.update_parameters(model)
            loss_sum += loss.detach() * indices.numel()
        print(f"epoch {epoch + 1} train_loss {loss_sum.item() / len(train):.4f}", flush=True)

    if steps % EMA_INTERVAL:
        averaged.update_parameters(model)
    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()