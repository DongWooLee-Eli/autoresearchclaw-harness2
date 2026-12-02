"""Train once on the fixed CIFAR-10 split and report final validation accuracy."""

from copy import deepcopy

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PAD = 4
VAL_SHIFT = 2
VAL_OFFSETS = (
    (-2, -2), (-2, 2), (2, -2), (2, 2),
    (-1, 0), (1, 0), (0, -1), (0, 1),
)

def subset_tensors(subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(subset.dataset.data).index_select(0, indices)
    labels = torch.tensor(subset.dataset.targets).index_select(0, indices)
    return images.to(device=device, dtype=torch.float32).div_(255), labels.to(device)

def augmented_batch(images, indices, coordinates):
    device = images.device
    count = indices.numel()
    offsets = torch.randint(2 * PAD + 1, (2, count, 1), device=device)
    flips = torch.rand((count, 1), device=device) < 0.5
    rows = offsets[0] + coordinates
    cols = offsets[1] + torch.where(flips, coordinates.flip(0), coordinates)
    return images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

@torch.no_grad()
def update_average(average, model, step):
    weight = max(0.04, 1.0 / step)
    for target, source in zip(average.parameters(), model.parameters()):
        target.lerp_(source, weight)
    for target, source in zip(average.buffers(), model.buffers()):
        if target.is_floating_point():
            target.lerp_(source, weight)
        else:
            target.copy_(source)

@torch.inference_mode()
def accuracy(model, images, labels, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for x, y in zip(images.split(256), labels.split(256)):
        height, width = x.shape[-2:]
        padded = F.pad(x, (VAL_SHIFT,) * 4, mode="reflect")
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            # Give the centered pair half the total weight.
            logits = len(VAL_OFFSETS) * (model(x).float() + model(x.flip((3,))).float())
            for dy, dx in VAL_OFFSETS:
                top, left = VAL_SHIFT + dy, VAL_SHIFT + dx
                view = padded[:, :, top:top + height, left:left + width]
                logits += model(view).float() + model(view.flip((3,))).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = device.type == "cuda"
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(train, device)
    val_images, val_labels = subset_tensors(val, device)
    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2))
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (PAD, PAD, PAD, PAD), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    val_images = val_images.permute(0, 3, 1, 2)
    coordinates = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    average = deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    batches = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.002, epochs=EPOCHS, steps_per_epoch=batches,
        pct_start=0.15, div_factor=10.0, final_div_factor=50.0, cycle_momentum=False,
    )

    step = 0
    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augmented_batch(train_images, indices, coordinates).permute(0, 3, 1, 2)
            y = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            schedule.step()
            step += 1
            update_average(average, model, step)

    val_acc = accuracy(average, val_images, val_labels, device)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()