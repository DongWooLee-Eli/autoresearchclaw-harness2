"""Train on the fixed CIFAR-10 subset and score the final inference model."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32

def normalize(images):
    return (images - 0.5) * 4.0

def augment(images):
    top, left = torch.randint(0, 7, (2,)).tolist()
    padded = F.pad(images, (3, 3, 3, 3), mode="reflect")
    images = padded[:, :, top:top + 32, left:left + 32]
    if torch.rand(()).item() < 0.5:
        images = images.flip(-1)
    return normalize(images)

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = normalize(images.to(device, non_blocking=True))
        images = images.contiguous(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        logits = (model(images) + model(images.flip(-1))) * 0.5
        correct += logits.argmax(dim=1).eq(labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full,
        [5000, 10000, 35000],
        generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.006,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
        div_factor=10,
        final_div_factor=100,
        cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images = augment(images.to(device, non_blocking=True))
            images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            schedule.step()

        print(f"epoch {epoch} complete", flush=True)

    model.fuse_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()