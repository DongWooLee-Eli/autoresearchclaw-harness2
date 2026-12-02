"""Train on the fixed CIFAR-10 subset and report final validation accuracy."""

import math

import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
PEAK_LR = 0.0018
EMA_START_EPOCH = 5

def load_split(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device, dtype=torch.float32)
    labels = torch.as_tensor(dataset.targets, dtype=torch.long)[indices].to(device)
    return images.permute(0, 3, 1, 2).div_(255), labels

def augment(padded_images, indices, axis):
    count = indices.numel()
    device = indices.device
    rows = axis[None, :] + torch.randint(9, (count, 1), device=device)
    flip = torch.rand(count, 1, device=device) < 0.5
    columns = torch.where(flip, 31 - axis, axis)
    columns = columns + torch.randint(9, (count, 1), device=device)
    images = padded_images[indices[:, None, None], rows[:, :, None], columns[:, None, :]]

    contrast = torch.empty(count, 1, 1, 1, device=device).uniform_(0.8, 1.2)
    brightness = torch.empty_like(contrast).uniform_(-0.15, 0.15)
    color = torch.empty(count, 1, 1, 3, device=device).uniform_(-0.12, 0.12)
    image_mean = images.mean(dim=(1, 2), keepdim=True)
    images = (images - image_mean) * contrast + image_mean + brightness + color

    centers = torch.randint(32, (count, 2), device=device)
    erase_rows = (axis - centers[:, :1]).abs() < 4
    erase_columns = (axis - centers[:, 1:]).abs() < 4
    erase = erase_rows[:, :, None] & erase_columns[:, None, :]
    erase = erase & (torch.rand(count, 1, 1, device=device) < 0.5)
    return images.masked_fill_(erase[..., None], 0).permute(0, 3, 1, 2)

def mixup(images, labels, probability):
    count = labels.numel()
    strength = torch.rand(count, device=images.device).mul_(0.4)
    strength *= torch.rand_like(strength) < probability
    partner_images = images.roll(1, dims=0)
    targets = F.one_hot(labels, num_classes=10).to(images.dtype)
    images = images.lerp(partner_images, strength[:, None, None, None])
    targets = targets.lerp(targets.roll(1, dims=0), strength[:, None])
    return images, targets

def lr_multiplier(step, steps_per_epoch):
    warmup_end = steps_per_epoch
    decay_start = 4 * steps_per_epoch
    last_update = EPOCHS * steps_per_epoch - 1
    if step < warmup_end:
        return 0.1 + 0.9 * step / warmup_end
    if step < decay_start:
        return 1.0
    progress = min(1.0, (step - decay_start) / (last_update - decay_start))
    return 0.025 + 0.975 * (1 + math.cos(math.pi * progress)) / 2

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for batch, targets in zip(images.split(256), labels.split(256)):
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = (model(batch).float() + model(batch.flip(-1)).float()) * 0.25
            for top, left in ((0, 2), (4, 2), (2, 0), (2, 4)):
                view = padded[:, :, top:top + 32, left:left + 32]
                view = view.contiguous(memory_format=torch.channels_last)
                logits += (model(view).float() + model(view.flip(-1)).float()) * 0.0625
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    from torchvision.datasets import CIFAR10

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_amp = use_cuda and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train.indices, device)
    val_images, val_labels = load_split(full, val.indices, device)

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN(train_images).to(device=device, memory_format=torch.channels_last)
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
    padded_images = F.pad(train_images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    axis = torch.arange(32, device=device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=PEAK_LR,
        weight_decay=0.02,
        fused=use_cuda,
    )
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: lr_multiplier(step, steps_per_epoch)
    )
    # Average BatchNorm running statistics along with the late weights.
    averaged_model = AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(0.995), use_buffers=True
    ).requires_grad_(False)

    model.train()
    for epoch in range(EPOCHS):
        mix_probability = 0.5 * (EPOCHS - 2 - epoch) / (EPOCHS - 3)
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            images = augment(padded_images, indices, axis)
            targets = train_labels[indices]
            if 0 < epoch < EPOCHS - 2:
                images, targets = mixup(images, targets, mix_probability)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits, targets, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if epoch >= EMA_START_EPOCH:
                averaged_model.update_parameters(model)

    val_acc = accuracy(averaged_model, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()