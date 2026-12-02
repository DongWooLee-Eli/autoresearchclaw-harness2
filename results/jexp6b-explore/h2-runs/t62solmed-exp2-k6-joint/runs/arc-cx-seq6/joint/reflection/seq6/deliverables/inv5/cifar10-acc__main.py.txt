"""Train on the fixed CIFAR-10 subset and report final validation accuracy."""
from copy import deepcopy

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 8
PEAK_LR = 0.0009
PADDING = 4
EMA_START = 8
EMA_INTERVAL = 4
EMA_DECAY = 0.96

def materialize(dataset, indices, device):
    images = torch.from_numpy(dataset.data[indices]).to(device=device, dtype=torch.float32)
    labels = torch.tensor(dataset.targets, device=device)[indices]
    return images.permute(0, 3, 1, 2).div_(255), labels

def augmented_batch(padded, indices, coordinates):
    count = len(indices)
    device = padded.device
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1, 1), device=device)
    flip = torch.rand((count, 1, 1), device=device) < 0.5
    rows = coordinates.view(1, 32, 1) + offsets[0]
    columns = coordinates.view(1, 1, 32)
    columns = torch.where(flip, 31 - columns, columns) + offsets[1]
    return padded[indices[:, None, None], rows, columns].permute(0, 3, 1, 2)

def floating_state(model):
    return [tensor.detach() for tensor in model.state_dict().values() if tensor.is_floating_point()]

@torch.inference_mode()
def accuracy(model, images, labels, amp):
    model.eval()
    center_correct = torch.zeros((), dtype=torch.long, device=images.device)
    correct = torch.zeros_like(center_correct)
    shifts = ((-2, 1), (0, 2), (2, 1))
    for x, y in zip(images.split(256), labels.split(256)):
        padded = F.pad(x, (2,) * 4, mode="reflect")
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=amp):
            center = model(x).float() + model(x.flip((-1,))).float()
            scores = 4 * center
            for dy, row_weight in shifts:
                top = 2 + dy
                for dx, col_weight in shifts:
                    if dy == dx == 0:
                        continue
                    left = 2 + dx
                    view = padded[:, :, top:top + 32, left:left + 32]
                    pair = model(view).float() + model(view.flip((-1,))).float()
                    scores.add_(pair, alpha=row_weight * col_weight)
        center_correct += (center.argmax(dim=1) == y).sum()
        correct += (scores.argmax(dim=1) == y).sum()
    return center_correct.item() / len(labels), correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    x_train, y_train = materialize(full, train.indices, device)
    x_val, y_val = materialize(full, val.indices, device)
    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = x_train.std(dim=(0, 2, 3), keepdim=True)
    x_train.sub_(mean).div_(std)
    x_val.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_stem(x_train)
    padded = F.pad(x_train, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    coordinates = torch.arange(32, device=device)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=PEAK_LR,
        weight_decay=0.0114,
        fused=amp,
    )
    steps = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=PEAK_LR, epochs=EPOCHS, steps_per_epoch=steps,
        pct_start=0.15, cycle_momentum=False, div_factor=10, final_div_factor=20,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    model.train()
    for epoch in range(EPOCHS):
        if epoch == EMA_START:
            averaged_model = deepcopy(model).requires_grad_(False)
            source = floating_state(model)
            averaged = floating_state(averaged_model)
        order = torch.randperm(len(train), device=device)
        epoch_loss = torch.zeros((), device=device)
        for step, indices in enumerate(order.split(BATCH_SIZE), start=1):
            x = augmented_batch(padded, indices, coordinates)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y_train[indices], label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            if epoch >= EMA_START and (step % EMA_INTERVAL == 0 or step == steps):
                torch._foreach_lerp_(averaged, source, 1.0 - EMA_DECAY)
            epoch_loss += loss.detach() * len(indices)
        print(f"epoch {epoch + 1} train_loss {epoch_loss.item() / len(train):.4f}", flush=True)

    _, final_acc = accuracy(model, x_val, y_val, amp)
    center_acc, val_acc = accuracy(averaged_model, x_val, y_val, amp)
    print(f"final_weights_acc: {final_acc:.4f}")
    print(f"center_flip_acc: {center_acc:.4f}")
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()