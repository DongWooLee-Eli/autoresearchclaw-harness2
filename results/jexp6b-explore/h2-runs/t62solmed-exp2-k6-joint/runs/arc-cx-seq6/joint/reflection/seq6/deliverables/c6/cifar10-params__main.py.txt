"""Train on the fixed CIFAR-10 subset and report the validation score."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PADDING = 4

def tensors(subset, device):
    images = torch.from_numpy(subset.dataset.data[subset.indices])
    images = images.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
    labels = torch.tensor(subset.dataset.targets)[subset.indices].to(device)
    return images, labels

def augment(padded, indices, pixels):
    device = padded.device
    size = indices.numel()
    offsets = torch.randint(2 * PADDING + 1, (2, size, 1, 1), device=device)
    flip = torch.rand((size, 1, 1), device=device) < 0.5
    rows = offsets[0] + pixels[:, None]
    columns = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    crops = padded[indices[:, None, None], rows, columns]
    return crops.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    for x, y in zip(images.split(256), labels.split(256)):
        logits = model(x) + model(x.flip(dims=(-1,)))
        # Use the same reflected padding as training for two small shifts.
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        for start in (0, 4):
            view = padded[:, :, start:start + 32, start:start + 32]
            logits += 0.5 * (model(view) + model(view.flip(dims=(-1,))))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = tensors(train, device)
    val_images, val_labels = tensors(val, device)
    padded = F.pad(train_images.permute(0, 3, 1, 2), (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    val_images = val_images.permute(0, 3, 1, 2)
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.12, div_factor=5, final_div_factor=25, cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, pixels)
            logits = model(x)
            loss = F.cross_entropy(logits, train_labels[indices], label_smoothing=0.03)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.fold_batch_norm()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()