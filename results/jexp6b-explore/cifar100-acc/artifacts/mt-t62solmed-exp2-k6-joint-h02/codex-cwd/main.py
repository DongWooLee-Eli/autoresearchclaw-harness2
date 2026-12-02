"""Train a CIFAR-100 classifier on the fixed 5,000-image split."""
import copy
import math
import random

import torch
import torch.nn.functional as F
from torch.utils.data import random_split

from model import CNN


DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 80
CROP_PAD = 4


def subset_tensors(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    labels = torch.tensor([full.targets[i] for i in subset.indices], device=device)
    return images, labels


def augment(padded, indices, pixels):
    batch = indices.numel()
    offsets = torch.randint(2 * CROP_PAD + 1, (2, batch, 1, 1), device=padded.device)
    flip = torch.rand((batch, 1, 1), device=padded.device) < 0.5
    rows = offsets[0] + pixels[None, :, None]
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    return padded[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)


def main():
    from torchvision.datasets import CIFAR100

    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR100(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0),
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)

    train_x = train_x.float()
    mean = train_x.mean(dim=(0, 1, 2))
    std = train_x.std(dim=(0, 1, 2)).clamp_min(1)
    train_x = (train_x - mean) / std
    padded = F.pad(
        train_x.permute(0, 3, 1, 2), (CROP_PAD,) * 4, mode="reflect",
    ).permute(0, 2, 3, 1).contiguous()
    del train_x
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = copy.deepcopy(model).requires_grad_(False).eval()
    states = [*model.parameters(), *(
        b for b in model.buffers() if b.is_floating_point()
    )]
    averaged_states = [*averaged.parameters(), *(
        b for b in averaged.buffers() if b.is_floating_point()
    )]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup = steps_per_epoch // 2
    step = 0

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup:
                lr_scale = (step + 1) / warmup
            else:
                progress = (step - warmup) / (total_steps - warmup - 1)
                lr_scale = 0.08 + 0.92 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = 0.002 * lr_scale
            x = augment(padded, indices, pixels)
            y = train_y[indices]
            mix = 1.0
            if 2 <= epoch <= 8 and rng.random() < 0.25:
                weight = rng.betavariate(0.3, 0.3)
                mix = max(weight, 1 - weight)
                x = x.lerp(x.roll(1, dims=0), 1 - mix)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()
            loss = mix * F.cross_entropy(logits, y, label_smoothing=0.05)
            if mix < 1.0:
                loss = loss + (1 - mix) * F.cross_entropy(
                    logits, y.roll(1, dims=0), label_smoothing=0.05,
                )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(averaged_states, states, max(0.03, 1 / (step + 1)))
            step += 1

    correct = torch.zeros((), dtype=torch.long, device=device)
    with torch.inference_mode():
        for images, labels in zip(val_x.split(256), val_y.split(256)):
            x = ((images.float() - mean) / std).permute(0, 3, 1, 2)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = averaged(x).float() + averaged(x.flip((3,))).float()
            correct += (logits.argmax(dim=1) == labels).sum()
    print(f"val_acc: {correct.item() / len(val):.4f}")


if __name__ == "__main__":
    main()
