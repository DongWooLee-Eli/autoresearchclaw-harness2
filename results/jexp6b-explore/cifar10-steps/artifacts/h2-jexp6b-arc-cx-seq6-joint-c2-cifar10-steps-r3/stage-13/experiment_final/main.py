"""Train once on the fixed CIFAR-10 subset and stop at 50% validation accuracy."""
import json
import math
from time import monotonic

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_subset(full, subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(full.data)[indices].to(device, dtype=torch.float32)
    images.mul_(2 / 255).sub_(1)
    labels = torch.tensor(full.targets)[indices].to(device)
    return images, labels

def augment(images, coordinates):
    batch_size = len(images)
    offsets = torch.randint(-2, 3, (2, batch_size, 1), device=images.device)
    flip = torch.rand(batch_size, 1, device=images.device) < 0.5
    rows = (coordinates + offsets[0]).clamp(0, 31)
    columns = (torch.where(flip, 31 - coordinates, coordinates) + offsets[1]).clamp(0, 31)
    batch = torch.arange(batch_size, device=images.device)
    return images[batch[:, None, None], rows[:, :, None], columns[:, None, :]]

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(256), labels.split(256)):
            logits = model(x.permute(0, 3, 1, 2)).float()
            logits += model(x.flip((2,)).permute(0, 3, 1, 2)).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def epoch_batches(class_indices, device):
    # Interleave independently shuffled classes in proportion to their sizes.
    shuffled = []
    positions = []
    for indices in class_indices:
        count = len(indices)
        shuffled.append(indices[torch.randperm(count, device=device)])
        positions.append((torch.arange(count, device=device) + 0.5) / count)
    order = torch.cat(positions).argsort(stable=True)
    return torch.cat(shuffled)[order].split(BATCH_SIZE)

def learning_rate(step):
    if step <= 6:
        return 0.0024 * (0.25 + 0.75 * step / 6)
    progress = min((step - 6) / 104, 1.0)
    return 0.0006 + 0.0009 * (1 + math.cos(math.pi * progress))

def main():
    deadline = monotonic() + 280
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(train_x.permute(0, 3, 1, 2))
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=0.0024, weight_decay=0.01, fused=device.type == "cuda",
    )
    coordinates = torch.arange(32, device=device)
    class_indices = [(train_y == label).nonzero(as_tuple=True)[0] for label in range(10)]
    steps = 0
    score = 10**9
    val_acc = 0.0
    for epoch in range(EPOCHS):
        batches = epoch_batches(class_indices, device)
        for batch_index, indices in enumerate(batches):
            x = augment(train_x[indices], coordinates).permute(0, 3, 1, 2)
            steps += 1
            optimizer.param_groups[0]["lr"] = learning_rate(steps)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()

            out_of_time = monotonic() >= deadline
            last_batch = epoch == EPOCHS - 1 and batch_index == len(batches) - 1
            check = steps >= 30 or steps == 20
            if check or out_of_time or last_batch:
                val_acc = accuracy(model, val_x, val_y, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    break
                if monotonic() >= deadline:
                    break
        if score != 10**9 or monotonic() >= deadline:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()