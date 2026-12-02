import json
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 10
CROP_PADDING = 3
PEAK_LR = 0.0035
FINAL_LR = 0.0003

def load_subset(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    images = images.to(torch.float32).mul_(2.0 / 255.0).sub_(1.0)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[subset.indices]
    return images, labels.to(device)

def augment(padded, indices, coordinates):
    batch_size = indices.numel()
    offsets = torch.randint(
        2 * CROP_PADDING + 1, (2, batch_size, 1, 1), device=padded.device
    )
    flip = torch.rand((batch_size, 1, 1), device=padded.device) < 0.5
    rows = offsets[0] + coordinates.view(1, 32, 1)
    columns = coordinates.view(1, 1, 32)
    columns = offsets[1] + torch.where(flip, 31 - columns, columns)
    return padded[indices.view(-1, 1, 1), rows, columns].permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for start in range(0, len(labels), 256):
        end = start + 256
        batch = images[start:end].permute(0, 3, 1, 2)
        padded = F.pad(batch, (2, 2, 2, 2), mode="reflect")

        logits = 4 * (model(batch) + model(batch.flip(dims=(-1,))))
        for row, column in ((2, 0), (2, 4), (0, 2), (4, 2)):
            view = padded[..., row : row + 32, column : column + 32]
            logits += model(view) + model(view.flip(dims=(-1,)))

        correct += (logits.argmax(dim=1) == labels[start:end]).sum()
    return correct.item() / len(labels)

def train_model(model, padded, train_labels, coordinates):
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    step = 0

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=train_labels.device)
        loss_sum = torch.zeros((), device=train_labels.device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                lr = PEAK_LR * (0.2 + 0.8 * step / warmup_steps)
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                cosine = 0.5 * (1 + math.cos(math.pi * progress))
                lr = FINAL_LR + (PEAK_LR - FINAL_LR) * cosine
            optimizer.param_groups[0]["lr"] = lr

            images = augment(padded, indices, coordinates)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), train_labels[indices])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * indices.numel()
            step += 1

        print(f"epoch {epoch} train_loss {loss_sum.item() / len(train_labels):.4f}")

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    padded = F.pad(
        train_images.permute(0, 3, 1, 2),
        (CROP_PADDING,) * 4,
        mode="reflect",
    ).permute(0, 2, 3, 1).contiguous()
    coordinates = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    train_model(model, padded, train_labels, coordinates)
    model.fuse_for_inference()

    val_images, val_labels = load_subset(full, val, device)
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()