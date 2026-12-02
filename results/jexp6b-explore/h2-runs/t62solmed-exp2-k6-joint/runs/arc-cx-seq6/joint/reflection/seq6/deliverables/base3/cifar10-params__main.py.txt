"""Train one CIFAR-10 classifier and score its fused inference model."""

import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 48

class TrainingImages(Dataset):
    def __init__(self, subset):
        self.subset = subset
        self.augment = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=3, padding_mode="reflect"),
                transforms.RandomHorizontalFlip(),
            ]
        )

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.augment(image), label

@torch.inference_mode()
def accuracy(model, loader, device):
    correct = 0
    for images, labels in loader:
        images = images.to(
            device=device,
            memory_format=torch.channels_last,
            non_blocking=True,
        )
        labels = labels.to(device, non_blocking=True)
        height, width = images.shape[-2:]
        padded = F.pad(images, (1, 1, 1, 1), mode="reflect")

        logits = 2.0 * (model(images) + model(images.flip(-1)))
        for row, col in ((0, 1), (2, 1), (1, 0), (1, 2)):
            view = padded[..., row : row + height, col : col + width]
            view = view.contiguous(memory_format=torch.channels_last)
            logits += model(view) + model(view.flip(-1))
        correct += (logits.argmax(dim=1) == labels).sum().item()

    return correct / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(
        TrainingImages(train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.004,
        epochs=EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.12,
        div_factor=8,
        final_div_factor=25,
        cycle_momentum=False,
    )

    model.train()
    for epoch in range(EPOCHS):
        for images, labels in train_loader:
            images = images.to(
                device=device,
                memory_format=torch.channels_last,
                non_blocking=True,
            )
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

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