"""Train one compact classifier on the fixed CIFAR-10 split."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
COMPRESSION_EPOCH = 5
FADE_EPOCHS = 2
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def augment(images):
    top, left = torch.randint(5, (2,)).tolist()
    images = F.pad(images, (2, 2, 2, 2), mode="reflect")
    images = images[:, :, top:top + 32, left:left + 32]
    flip = torch.rand((len(images), 1, 1, 1), device=images.device) < 0.5
    return torch.where(flip, images.flip((-1,)), images)

@torch.inference_mode()
def accuracy(model, loader, device, flip_average=False):
    model.train(False)
    correct = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        if flip_average:
            logits = (logits + model(images.flip((-1,)))) * 0.5
        correct += (logits.argmax(dim=1) == labels).sum().item()
    return correct / len(loader.dataset)

@torch.inference_mode()
def final_accuracy(model, loader, device):
    model.train(False)
    flip_correct = 0
    shifted_correct = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images) + model(images.flip((-1,)))
        flip_correct += (logits.argmax(dim=1) == labels).sum().item()
        padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
        combined = 2 * logits
        for top, left in ((0, 1), (2, 1), (1, 0), (1, 2)):
            shifted = padded[:, :, top:top + 32, left:left + 32]
            combined += model(shifted) + model(shifted.flip((-1,)))
        shifted_correct += (combined.argmax(dim=1) == labels).sum().item()
    return flip_correct / len(loader.dataset), shifted_correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5,) * 3, (0.25,) * 3),
    ])
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transform
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(train, batch_size=48, shuffle=True, pin_memory=use_cuda)
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    steps = EPOCHS * len(train_loader)
    warmup = len(train_loader)

    def lr_scale(step):
        if step < warmup:
            return 0.2 + 0.8 * step / warmup
        progress = (step - warmup) / (steps - warmup)
        return 0.08 + 0.92 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    fade_end = COMPRESSION_EPOCH + FADE_EPOCHS
    for epoch in range(EPOCHS):
        if epoch == COMPRESSION_EPOCH:
            dense_acc = accuracy(model, val_loader, device, flip_average=True)
            model.start_compression()
            model.set_dense_fraction(0.0)
            compact_acc = accuracy(model, val_loader, device, flip_average=True)
            print(f"transition_dense_acc {dense_acc:.4f} transition_compact_acc {compact_acc:.4f}")
            optimizer = torch.optim.AdamW(
                (p for p in model.parameters() if p.requires_grad),
                lr=0.002, weight_decay=0.01,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=(EPOCHS - epoch) * len(train_loader), eta_min=0.00024
            )
        if epoch == fade_end:
            model.finish_compression()
        model.train()
        for batch, (images, labels) in enumerate(train_loader):
            if COMPRESSION_EPOCH <= epoch < fade_end:
                progress = ((epoch - COMPRESSION_EPOCH) * len(train_loader) + batch + 1)
                model.set_dense_fraction(1 - progress / (FADE_EPOCHS * len(train_loader)))
            images = augment(images.to(device, non_blocking=True))
            images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
        val_acc = accuracy(model, val_loader, device)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

    model.fuse_for_inference()
    model.compact_inference()
    flip_acc, val_acc = final_accuracy(model, val_loader, device)
    print(f"flip_only_val_acc: {flip_acc:.4f}")

    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()