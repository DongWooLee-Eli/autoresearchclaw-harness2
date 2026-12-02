"""Train once and stop at the first measured 50% validation accuracy."""
import json

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64
TRANSLATE = 2
FAIL_SCORE = 1_000_000_000
PEAK_LR = 0.002

def learning_rate(step):
    if step <= 12:
        return PEAK_LR * (step + 3) / 15
    return PEAK_LR * 0.5 ** ((step - 12) / 160)

def cache_subset(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().sub_(127.5).div_(64.0)
    labels = torch.as_tensor(dataset.targets, device=device)[subset.indices]
    return images, labels

def augment(padded_images, indices, pixels, radius):
    device = padded_images.device
    count = indices.numel()
    dy, dx = torch.randint(
        TRANSLATE - radius, TRANSLATE + radius + 1, (2, count, 1, 1), device=device
    )
    flip = torch.rand(count, 1, 1, device=device) < 0.5
    rows = pixels[None, :, None] + dy
    cols = torch.where(flip, 31 - pixels, pixels) + dx
    images = padded_images[indices[:, None, None], rows, cols]
    return images.permute(0, 3, 1, 2)

def validation_views(images):
    height, width = images.shape[-2:]
    padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
    views = (
        images,
        images.flip((-1,)),
        padded[..., :height, :width],
        padded[..., 2:, 2:].flip((-1,)),
    )
    dtype = torch.bfloat16 if images.is_cuda else images.dtype
    return tuple(
        view.to(dtype=dtype).contiguous(memory_format=torch.channels_last)
        for view in views
    )

@torch.inference_mode()
def accuracy(model, views, labels, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        view_batches = (view.split(512) for view in views)
        for y, *inputs in zip(labels.split(512), *view_batches):
            logits = torch.stack([model(x).float() for x in inputs]).sum(dim=0)
            correct += logits.argmax(dim=1).eq(y).sum()
    model.train()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = cache_subset(full, train, device)
    val_images, val_labels = cache_subset(full, val, device)
    val_views = validation_views(val_images)
    del val_images

    train_images = F.pad(train_images, (TRANSLATE,) * 4, mode="reflect")
    train_images = train_images.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=PEAK_LR, weight_decay=0.01, fused=device.type == "cuda"
    )
    steps = 0
    next_check = 20
    val_acc = 0.0
    score = FAIL_SCORE
    total_steps = EPOCHS * ((len(train) + BATCH_SIZE - 1) // BATCH_SIZE)

    for epoch in range(EPOCHS):
        radius = 1 if epoch == 0 else TRANSLATE
        for indices in torch.randperm(len(train), device=device).split(BATCH_SIZE):
            x = augment(train_images, indices, pixels, radius)
            y = train_labels[indices]
            if steps == 0:
                model.initialize_stem(x)

            update = steps + 1
            opt.param_groups[0]["lr"] = learning_rate(update)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss = F.cross_entropy(model(x).float(), y)
            loss.backward()
            opt.step()
            steps = update

            if steps == next_check or steps == total_steps:
                val_acc = accuracy(model, val_views, val_labels, device)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                if steps < 46:
                    next_check = min(steps + 6, 46)
                elif steps < 116:
                    next_check = steps + 1
                else:
                    next_check = steps + (8 if val_acc >= 0.47 else 12)
        if score != FAIL_SCORE:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()