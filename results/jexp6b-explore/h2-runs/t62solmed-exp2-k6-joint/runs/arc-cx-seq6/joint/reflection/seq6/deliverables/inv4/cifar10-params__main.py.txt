"""Train and validate a compact classifier on fixed CIFAR-10 subsets."""
import json
from copy import deepcopy
from math import cos, pi

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
PRUNE_EPOCH = 7

class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.transform(image), label

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), device=device, dtype=torch.long)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = 2 * (model(images) + model(images.flip((3,))))
        padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
        for top, left in ((0, 2), (4, 2), (2, 0), (2, 4)):
            view = padded[:, :, top:top + 32, left:left + 32]
            logits += model(view) + model(view.flip((3,)))
        for top, left in ((0, 0), (0, 4), (4, 0), (4, 4)):
            view = padded[:, :, top:top + 32, left:left + 32]
            logits += 0.5 * (model(view) + model(view.flip((3,))))
        correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True

    full = datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )

    normalize = transforms.Normalize((0.5,) * 3, (0.25,) * 3)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=3, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    val_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_loader = DataLoader(
        TransformedSubset(train, train_transform),
        batch_size=8,
        shuffle=True,
        num_workers=2,
        pin_memory=use_cuda,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        TransformedSubset(val, val_transform),
        batch_size=256,
        num_workers=2,
        pin_memory=use_cuda,
    )

    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.003, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.12, cycle_momentum=False,
    )
    parameters = tuple(model.parameters())
    averaged = [parameter.detach().clone() for parameter in parameters]
    model.train()
    teacher = None
    for epoch in range(EPOCHS):
        if epoch == PRUNE_EPOCH:
            teacher = deepcopy(model).train(False)
            keep = model.select_classifier_channels()
            dropped = (~keep).reshape(1, -1, 1, 1)
            fade = 0.0
            mask_hook = model.classifier[1].register_forward_hook(
                lambda module, inputs, output: output - fade * (output * dropped)
            )
        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if teacher is not None:
                steps = len(train_loader)
                elapsed = (epoch - PRUNE_EPOCH) * steps + step
                fade = min(1.0, 2.0 * elapsed / steps)
                progress = elapsed / ((EPOCHS - PRUNE_EPOCH) * steps - 1)
                recovery_lr = 0.00015 + 0.00065 * (1 + cos(pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = max(group["lr"], recovery_lr)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if teacher is not None:
                with torch.no_grad():
                    targets = F.softmax(teacher(images) / 2.0, dim=1)
                distillation = F.kl_div(
                    F.log_softmax(logits / 2.0, dim=1), targets, reduction="batchmean"
                )
                loss = 0.75 * loss + distillation
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= EPOCHS - 2 and step % 8 == 0:
                with torch.no_grad():
                    blend = 1.0 if epoch == EPOCHS - 2 and step == 0 else 0.08
                    for average, parameter in zip(averaged, parameters):
                        average.lerp_(parameter, blend)
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    with torch.no_grad():
        for parameter, average in zip(parameters, averaged):
            parameter.copy_(average)

    mask_hook.remove()
    model.prepare_for_inference(keep)
    val_acc = accuracy(model, val_loader, device)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()