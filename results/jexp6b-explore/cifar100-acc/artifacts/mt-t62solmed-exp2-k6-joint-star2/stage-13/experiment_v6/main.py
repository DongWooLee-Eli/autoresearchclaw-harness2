"""Train on the fixed CIFAR-100 subset and score the full validation split."""

import math

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 20
PAD = 4
SIZE = 32

def prepare_split(dataset, subset, device, mean, std):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device=device, dtype=torch.float32)
    images = (images.div_(255) - mean) / std
    labels = torch.tensor([dataset.targets[i] for i in subset.indices], device=device)
    return images, labels

def augment(images, indices, pixels):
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

    centers = torch.randint(SIZE, (2, batch, 1, 1), device=device)
    erase = torch.rand(batch, 1, 1, device=device) < 0.5
    row_delta = rows - centers[0]
    col_delta = cols - centers[1]
    mask = erase & (row_delta >= -4) & (row_delta < 4) & (col_delta >= -4) & (col_delta < 4)
    return crop.masked_fill_(mask.unsqueeze(-1), 0).permute(0, 3, 1, 2)

def learning_rate_factor(step, steps_per_epoch):
    progress = min(1.0, step / (EPOCHS * steps_per_epoch - 1))
    if progress < 0.08:
        return 0.1 + 0.9 * progress / 0.08
    if progress < 0.30:
        return 1.0
    progress = (progress - 0.30) / 0.70
    return 0.04 + 0.96 * (1 + math.cos(math.pi * progress)) / 2

def training_loss(logits, labels, teacher_logits, teacher_weight):
    logits = logits.float()
    supervised = F.cross_entropy(logits, labels, label_smoothing=0.05)
    if teacher_logits is None:
        return supervised
    temperature = 2.0
    targets = F.softmax(teacher_logits.float() / temperature, dim=1)
    log_probs = F.log_softmax(logits / temperature, dim=1)
    distillation = F.kl_div(log_probs, targets, reduction="batchmean") * temperature**2
    return (1 - teacher_weight) * supervised + teacher_weight * distillation

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = 4 * (model(x).float() + model(x.flip((3,))).float())
            for top, left in ((0, 0), (0, 4), (4, 0), (4, 4)):
                view = padded[:, :, top:top + SIZE, left:left + SIZE]
                logits += model(view).float() + model(view.flip((3,))).float()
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

    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    averaged.eval()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.0016, weight_decay=0.02,
    )
    batches = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: learning_rate_factor(step, batches)
    )

    for epoch in range(EPOCHS):
        model.train()
        teacher_weight = 0.30 * min(1.0, max(0.0, (epoch - 3) / 2))
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(batches):
            x = augment(train_images, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                teacher_logits = None
                if teacher_weight > 0:
                    with torch.no_grad():
                        teacher_logits = averaged(x)
                logits = model(x)
            loss = training_loss(logits, train_labels[indices], teacher_logits, teacher_weight)
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= 2:
                averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()