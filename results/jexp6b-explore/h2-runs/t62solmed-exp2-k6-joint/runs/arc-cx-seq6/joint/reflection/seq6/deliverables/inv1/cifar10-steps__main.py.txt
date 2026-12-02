"""Train on the fixed CIFAR-10 split and stop at 50% validation accuracy."""
import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10

def subset_tensors(subset, device):
    images = torch.from_numpy(subset.dataset.data)[subset.indices]
    images = images.permute(0, 3, 1, 2).to(
        device=device, dtype=torch.float32, memory_format=torch.channels_last
    )
    images.mul_(1 / 63.75).sub_(2)
    labels = torch.tensor(subset.dataset.targets)[subset.indices].to(device)
    return images, labels

@torch.inference_mode()
def accuracy(model, image_views, labels, use_amp):
    model.eval()
    correct = labels.new_zeros(())
    view_batches = [view.split(512) for view in image_views]
    with torch.autocast(device_type=labels.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for y, original, flipped, *shifted_views in zip(labels.split(512), *view_batches):
            logits = 2 * (model(original).float() + model(flipped).float())
            for shifted in shifted_views:
                logits.add_(model(shifted).float())
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(train, device)
    val_images, val_labels = subset_tensors(val, device)
    padded = F.pad(val_images, (1, 1, 0, 0), mode="replicate")
    shifted_left = padded[..., 2:].contiguous(memory_format=torch.channels_last)
    shifted_right = padded[..., :-2].contiguous(memory_format=torch.channels_last)
    val_views = (
        val_images, val_images.flip(-1),
        shifted_left, shifted_left.flip(-1),
        shifted_right, shifted_right.flip(-1),
    )
    del padded
    del full, train, val, _

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_images[::5])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    total_steps = EPOCHS * math.ceil(len(train_labels) / BATCH_SIZE)
    steps = 0
    reached = None
    val_acc = 0.0

    for epoch in range(EPOCHS):
        indices = torch.randperm(len(train_labels), device=device)
        for batch in indices.split(BATCH_SIZE):
            steps += 1
            if steps <= 10:
                lr = 0.003 * (0.2 + 0.8 * steps / 10)
            else:
                progress = min(max(steps - 30, 0) / 130, 1.0)
                lr = 0.0012 + 0.0009 * (1 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = lr

            x = train_images[batch]
            flip = torch.rand((len(batch), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x).contiguous(
                memory_format=torch.channels_last
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_labels[batch])
            loss.backward()
            optimizer.step()

            periodic_check = steps >= 40 and (steps - 40) % 6 == 0
            if periodic_check or 60 <= steps <= 150 or steps == total_steps:
                val_acc = accuracy(model, val_views, val_labels, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()