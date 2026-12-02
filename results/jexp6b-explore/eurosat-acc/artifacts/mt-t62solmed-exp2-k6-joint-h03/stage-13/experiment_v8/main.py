"""Train on the fixed EuroSAT subset and report full validation accuracy."""

import copy
import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split

from model import CNN

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.0012

def orient(images, orientation):
    if orientation & 1:
        images = images.flip(-1)
    if orientation & 2:
        images = images.flip(-2)
    if orientation & 4:
        images = images.transpose(-1, -2)
    return images

def augment(images, rng, epoch):
    images = orient(images, rng.randrange(8))
    batch_size = images.size(0)
    device = images.device

    if epoch < 8 and rng.random() < 0.35:
        angle = torch.empty(batch_size, device=device).uniform_(-0.30, 0.30)
        scale = torch.empty(batch_size, device=device).uniform_(0.85, 1.15)
        dx, dy = torch.empty(2, batch_size, device=device).uniform_(-0.12, 0.12)
        cosine = angle.cos() * scale
        sine = angle.sin() * scale
        matrix = torch.stack((cosine, -sine, dx, sine, cosine, dy), dim=1)
        grid = F.affine_grid(matrix.reshape(-1, 2, 3), images.shape, align_corners=False)
        images = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
    else:
        padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
        offsets = torch.randint(0, 5, (2, batch_size, 1, 1), device=device)
        pixels = torch.arange(32, device=device)
        rows = pixels.view(1, 32, 1) + offsets[0]
        cols = pixels.view(1, 1, 32) + offsets[1]
        indices = (rows * padded.size(-1) + cols).reshape(batch_size, 1, -1)
        images = padded.flatten(2).gather(2, indices.expand(-1, 3, -1))
        images = images.reshape(batch_size, 3, 32, 32)

    gain = torch.empty(batch_size, 3, 1, 1, device=device).uniform_(0.88, 1.12)
    bias = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(-0.12, 0.12)
    return images * gain + bias

def mix_batch(images, mix, use_patch, rng):
    paired = images.flip(0)
    if not use_patch:
        return images.lerp(paired, 1.0 - mix), mix

    height, width = images.shape[-2:]
    side_fraction = math.sqrt(1.0 - mix)
    patch_height = round(height * side_fraction)
    patch_width = round(width * side_fraction)
    top = rng.randrange(height - patch_height + 1)
    left = rng.randrange(width - patch_width + 1)
    bottom = top + patch_height
    right = left + patch_width
    images[:, :, top:bottom, left:right] = paired[:, :, top:bottom, left:right]
    retained = 1.0 - patch_height * patch_width / (height * width)
    return images, retained

def split_tensors(split, device):
    images, labels = split.dataset.tensors
    indices = torch.as_tensor(split.indices)
    return images[indices].to(device), labels[indices].to(device, dtype=torch.long)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for batch, targets in zip(images.split(128), labels.split(128)):
        logits = torch.zeros((batch.size(0), 10), device=batch.device)
        padded = F.pad(batch, (0, 1, 0, 1), mode="reflect")
        with torch.autocast(batch.device.type, dtype=torch.bfloat16, enabled=use_amp):
            for row, col, weight in (
                (0, 0, 1.0), (0, 1, 0.25), (1, 0, 0.25), (1, 1, 0.25)
            ):
                crop = padded[:, :, row:row + 32, col:col + 32]
                for orientation in range(8):
                    view = orient(crop, orientation).contiguous(
                        memory_format=torch.channels_last,
                    )
                    logits.add_(model(view).float(), alpha=weight)
        correct += (logits.argmax(dim=1) == targets).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    augmentation_rng = random.Random(1)
    patch_rng = random.Random(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    x, y = torch.load(DATA_PATH, map_location="cpu")
    train, val, _, _ = random_split(
        TensorDataset(x.float() / 255, y),
        [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    train_images, train_labels = split_tensors(train, device)
    val_images, val_labels = split_tensors(val, device)
    del x, y, train, val, _

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).requires_grad_(False)
    current = list(model.parameters()) + [b for b in model.buffers() if b.is_floating_point()]
    shadow = list(averaged.parameters()) + [b for b in averaged.buffers() if b.is_floating_point()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.015)
    steps_per_epoch = math.ceil(train_labels.numel() / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=PEAK_LR, total_steps=EPOCHS * steps_per_epoch,
        pct_start=0.07, div_factor=10, final_div_factor=30,
        cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        total_loss = torch.zeros((), device=device)
        for step, indices in enumerate(order.split(BATCH_SIZE)):
            images = augment(train_images[indices], augmentation_rng, epoch)
            labels = train_labels[indices]
            mix = rng.betavariate(0.3, 0.3) if epoch < 7 and rng.random() < 0.3 else 1.0
            if mix < 1.0:
                images, mix = mix_batch(images, mix, step % 2 == 0, patch_rng)
            images = images.contiguous(memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.02)
                if mix < 1.0:
                    paired_loss = F.cross_entropy(logits, labels.flip(0), label_smoothing=0.02)
                    loss = loss.lerp(paired_loss, 1.0 - mix)
            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(shadow, current, 1.0 if epoch == 0 else 0.015)
                total_loss += loss.detach() * labels.numel()
        print(f"epoch {epoch + 1} train_loss {total_loss.item() / train_labels.numel():.4f}")

    score = accuracy(averaged, val_images, val_labels, use_amp)
    print(f"val_acc: {score:.4f}")

if __name__ == "__main__":
    main()