"""Train and evaluate one compact classifier on the fixed CIFAR-10 split."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
PEAK_LR = 0.004

class AugmentedDataset(Dataset):
    def __init__(self, subset, augment):
        self.subset = subset
        self.augment = augment

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.augment(image), label

def validation_logits(model, images):
    logits = model(images) + model(images.flip((3,)))
    padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
    for top in range(3):
        for left in range(3):
            if top == left == 1:
                continue
            weight = 0.25 if top == 1 or left == 1 else 0.125
            crop = padded[:, :, top:top + 32, left:left + 32]
            crop = crop.contiguous(memory_format=torch.channels_last)
            logits += weight * (model(crop) + model(crop.flip((3,))))
    return logits

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    transforms = torchvision.transforms
    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.491, 0.482, 0.447), (0.247, 0.243, 0.262)),
        ]),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    augment = transforms.Compose([
        transforms.RandomCrop(32, padding=3, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
    ])
    train_loader = DataLoader(
        AugmentedDataset(train, augment),
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(val, batch_size=250, pin_memory=use_cuda)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.02)
    steps_per_epoch = len(train_loader)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    decay_start = steps_per_epoch + warmup_steps

    tracked_tensors = list(model.parameters())
    tracked_tensors.extend(buffer for buffer in model.buffers() if buffer.is_floating_point())
    averages = None

    model.train()
    for epoch in range(EPOCHS):
        for batch_index, (images, labels) in enumerate(train_loader):
            step = epoch * steps_per_epoch + batch_index
            if step < warmup_steps:
                lr_scale = 0.2 + 0.8 * step / warmup_steps
            else:
                progress = max(0, step - decay_start) / (total_steps - decay_start - 1)
                lr_scale = 0.06 + 0.47 * (1.0 + math.cos(math.pi * progress))
            optimizer.param_groups[0]["lr"] = PEAK_LR * lr_scale

            images = images.to(
                device, non_blocking=use_cuda, memory_format=torch.channels_last
            )
            labels = labels.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels, label_smoothing=0.025)
            loss.backward()
            optimizer.step()

            if epoch >= EPOCHS - 2 and (batch_index + 1) % 5 == 0:
                with torch.no_grad():
                    if averages is None:
                        averages = [tensor.detach().clone() for tensor in tracked_tensors]
                    else:
                        for average, tensor in zip(averages, tracked_tensors):
                            average.lerp_(tensor, 0.10)

        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    if averages is not None:
        with torch.no_grad():
            for tensor, average in zip(tracked_tensors, averages):
                tensor.copy_(average)

    del averages, tracked_tensors, optimizer
    model.eval()
    model.fuse_for_inference()
    with torch.inference_mode():
        correct = torch.zeros((), device=device, dtype=torch.long)
        for images, labels in val_loader:
            images = images.to(
                device, non_blocking=use_cuda, memory_format=torch.channels_last
            )
            labels = labels.to(device, non_blocking=use_cuda)
            logits = validation_logits(model, images)
            correct += (logits.argmax(dim=1) == labels).sum()
        val_acc = correct.item() / len(val)

    n_params = sum(t.numel() for t in model.parameters()) + sum(
        t.numel() for t in model.buffers()
    )
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()