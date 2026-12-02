"""Train, prune, and score the compact CIFAR-10 classifier."""

import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
PRUNE_AFTER_EPOCHS = 7
BATCH_SIZE = 20
PAD = 3
PEAK_LR = 0.0035

def augment(images, crop_generator):
    height, width = images.shape[-2:]
    top, left = torch.randint(2 * PAD + 1, (2,), generator=crop_generator).tolist()
    padded = F.pad(images, (PAD, PAD, PAD, PAD), mode="reflect")
    cropped = padded[:, :, top:top + height, left:left + width]
    flip = torch.rand((images.size(0), 1, 1, 1), device=images.device) < 0.5
    return torch.where(flip, cropped.flip(-1), cropped)

@torch.inference_mode()
def accuracy(model, loader, device):
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True).mul_(4.0).sub_(2.0)
        labels = labels.to(device, non_blocking=True)
        logits = model(images) + model(images.flip(-1))
        correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    full = datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=False, transform=transforms.ToTensor()
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(1),
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)
    crop_generator = torch.Generator().manual_seed(2)

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=PEAK_LR,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        div_factor=8.0,
        final_div_factor=20.0,
        cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        if epoch == PRUNE_AFTER_EPOCHS:
            model.mask_weakest_final_channel()

        total_loss = torch.zeros((), device=device)
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            images = augment(images, crop_generator).mul_(4.0).sub_(2.0)

            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            schedule.step()
            total_loss += loss.detach() * labels.size(0)

        print(f"epoch {epoch} train_loss {total_loss.item() / len(train):.4f}")

    model.prepare_for_inference()
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()