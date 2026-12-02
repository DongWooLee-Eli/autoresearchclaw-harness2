import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 20
PEAK_LR = 0.0035
FINAL_LR = 0.0003

def augment(images):
    height, width = images.shape[-2:]
    top, left = torch.randint(5, (2,)).tolist()
    images = F.pad(images, (2, 2, 2, 2), mode="reflect")
    images = images[:, :, top:top + height, left:left + width]
    flip = torch.rand((len(images), 1, 1, 1), device=images.device) < 0.5
    return torch.where(flip, images.flip(-1), images)

@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images) + model(images.flip(-1))
        correct += (logits.argmax(dim=1) == labels).sum()
    return correct.item() / len(loader.dataset)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=False,
        transform=torchvision.transforms.ToTensor(),
    )
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_loader = DataLoader(
        train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        pin_memory=use_cuda,
        generator=torch.Generator().manual_seed(1),
    )
    val_loader = DataLoader(val, batch_size=256, pin_memory=use_cuda)

    model = CNN().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    steps_per_epoch = len(train_loader)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    decay_start = 2 * steps_per_epoch
    lr_floor = FINAL_LR / PEAK_LR

    def lr_multiplier(step):
        if step < warmup_steps:
            return 0.2 + 0.8 * step / warmup_steps
        progress = (step - decay_start) / (total_steps - 1 - decay_start)
        progress = max(0.0, min(progress, 1.0))
        return lr_floor + (1 - lr_floor) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    model.train()

    floating_state = [
        tensor for tensor in model.state_dict().values() if tensor.is_floating_point()
    ]
    averaged_state = []
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 2:
            averaged_state = [tensor.clone() for tensor in floating_state]

        epoch_loss = torch.zeros((), device=device)
        for step, (images, labels) in enumerate(train_loader, start=1):
            images = augment(images.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), labels, label_smoothing=0.01)
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.detach() * labels.numel()

            if averaged_state and step % 5 == 0:
                with torch.no_grad():
                    for average, current in zip(averaged_state, floating_state):
                        average.lerp_(current, 0.05)

        print(f"epoch {epoch} train_loss {(epoch_loss / len(train)).item():.4f}")

    with torch.no_grad():
        for current, average in zip(floating_state, averaged_state):
            current.copy_(average)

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