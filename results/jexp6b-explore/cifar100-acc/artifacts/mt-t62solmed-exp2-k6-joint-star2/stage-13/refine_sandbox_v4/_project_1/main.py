"""Train on the fixed CIFAR-100 subset and score the full validation split."""

import random

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 40
PAD = 4
SIZE = 32

def prepare_split(dataset, subset, device, mean, std):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device=device, dtype=torch.float32)
    images = (images.div_(255) - mean) / std
    labels = torch.tensor([dataset.targets[i] for i in subset.indices], device=device)
    return images, labels

def augment(images, indices, pixels, strong):
    device = images.device
    batch = indices.numel()
    offsets = torch.randint(2 * PAD + 1, (2, batch, 1, 1), device=device)
    flip = torch.rand(batch, 1, 1, device=device) < 0.5
    rows = pixels.view(1, SIZE, 1)
    cols = pixels.view(1, 1, SIZE)
    crop = images[
        indices.view(-1, 1, 1),
        offsets[0] + rows,
        offsets[1] + torch.where(flip, SIZE - 1 - cols, cols),
    ]

    if not strong:
        return crop.permute(0, 3, 1, 2)

    geometry = torch.rand(2, batch, device=device) * 2 - 1
    warp = torch.rand(batch, device=device) < 0.6
    angle = 0.22 * geometry[0] * warp
    scale = 1 + 0.16 * geometry[1] * warp
    cosine, sine = scale * angle.cos(), scale * angle.sin()
    zeros = torch.zeros_like(cosine)
    theta = torch.stack((cosine, -sine, zeros, sine, cosine, zeros), dim=1)
    x = crop.permute(0, 3, 1, 2)
    grid = F.affine_grid(theta.reshape(batch, 2, 3), x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    crop = x.permute(0, 2, 3, 1).contiguous()

    jitter = torch.rand(3, batch, 1, 1, 1, device=device) * 2 - 1
    gray = crop.mean(dim=-1, keepdim=True)
    crop = crop + 0.20 * jitter[0] * (crop - gray)
    crop = crop * (1 + 0.18 * jitter[1]) + 0.23 * jitter[2]

    centers = torch.randint(SIZE, (2, batch, 1, 1), device=device)
    erase = torch.rand(batch, 1, 1, device=device) < 0.35
    row_delta = rows - centers[0]
    col_delta = cols - centers[1]
    mask = erase & (row_delta >= -4) & (row_delta < 4) & (col_delta >= -4) & (col_delta < 4)
    return crop.masked_fill_(mask.unsqueeze(-1), 0).permute(0, 3, 1, 2)

def cutmix(images, labels, pixels):
    batch = images.shape[0]
    device = images.device
    partners = torch.randperm(batch, device=device)
    centers = torch.randint(SIZE, (2, batch, 1, 1), device=device)
    side = (SIZE * (0.12 + 0.38 * torch.rand(batch, 1, 1, device=device)).sqrt()).long()
    row_delta = pixels.view(1, SIZE, 1) - centers[0]
    col_delta = pixels.view(1, 1, SIZE) - centers[1]
    offset = side // 2
    mask = (
        (row_delta >= -offset) & (row_delta < side - offset)
        & (col_delta >= -offset) & (col_delta < side - offset)
    )
    mixed = torch.where(mask.unsqueeze(1), images[partners], images)
    return mixed, labels[partners], mask.float().mean(dim=(1, 2))

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x).float() + model(x.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR100(DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    # Estimate normalization from the training split only.
    train_pixels = torch.from_numpy(full.data[train.indices]).to(
        device=device, dtype=torch.float32
    ).div_(255)
    mean = train_pixels.mean(dim=(0, 1, 2))
    std = train_pixels.std(dim=(0, 1, 2)).clamp_min(1e-6)
    train_images = (train_pixels - mean) / std
    del train_pixels
    train_labels = torch.tensor([full.targets[i] for i in train.indices], device=device)
    val_images, val_labels = prepare_split(full, val, device, mean, std)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.fit_whitening(train_images)
    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (PAD, PAD, PAD, PAD), mode="reflect"
    ).permute(0, 2, 3, 1)
    pixels = torch.arange(SIZE, device=device)

    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98))
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.002, weight_decay=0.02,
    )
    batches = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.002, epochs=EPOCHS, steps_per_epoch=batches,
        pct_start=0.12, div_factor=10, final_div_factor=10, cycle_momentum=False,
    )

    mix_rng = random.Random(0)
    for epoch in range(EPOCHS):
        model.train()
        strong = epoch < EPOCHS - 2
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(batches):
            x = augment(train_images, indices, pixels, strong)
            y = train_labels[indices]
            mix = strong and epoch > 0 and mix_rng.random() < 0.35
            if mix:
                x, partner_labels, fraction = cutmix(x, y, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, reduction="none", label_smoothing=0.05)
                if mix:
                    partner_loss = F.cross_entropy(
                        logits, partner_labels, reduction="none", label_smoothing=0.05
                    )
                    loss = torch.lerp(loss, partner_loss, fraction)
                loss = loss.mean()
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= EPOCHS - 3:
                averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()