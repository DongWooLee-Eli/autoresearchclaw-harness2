"""Train on the fixed CIFAR-10 subset and score the inference model."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 20

def subset_tensors(subset, device):
    indices = torch.tensor(subset.indices)
    images = torch.from_numpy(subset.dataset.data)[indices].to(device)
    images = images.float().mul_(4.0 / 255.0).sub_(2.0)
    labels = torch.tensor(subset.dataset.targets)[indices].to(device)
    return images, labels

def augment(x):
    batch, height, width, _ = x.shape
    padded = F.pad(x.permute(0, 3, 1, 2), (3, 3, 3, 3), mode="reflect")
    padded = padded.permute(0, 2, 3, 1)
    offsets = torch.randint(7, (2, batch, 1, 1), device=x.device)
    rows = torch.arange(height, device=x.device)[None, :, None]
    cols = torch.arange(width, device=x.device)[None, None, :]
    flip = torch.rand(batch, 1, 1, device=x.device) < 0.5
    cols = torch.where(flip, width - 1 - cols, cols)
    indices = torch.arange(batch, device=x.device)[:, None, None]
    return padded[indices, rows + offsets[0], cols + offsets[1]].permute(0, 3, 1, 2)

def average_state(averaged_tensors, current_tensors, num_averaged):
    weight = 1.0 / (num_averaged.item() + 1)
    for averaged_tensor, current_tensor in zip(averaged_tensors, current_tensors):
        if averaged_tensor.is_floating_point() or averaged_tensor.is_complex():
            averaged_tensor.lerp_(current_tensor, weight)
        else:
            averaged_tensor.copy_(current_tensor)

@torch.inference_mode()
def accuracy(model, images, labels):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = x.permute(0, 3, 1, 2)
        logits = model(x) + model(x.flip(-1))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(train, device)
    val_images, val_labels = subset_tensors(val, device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.004, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.15, cycle_momentum=False,
    )
    averaged = AveragedModel(model, multi_avg_fn=average_state, use_buffers=True)
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        for step, indices in enumerate(order.split(BATCH_SIZE), start=1):
            logits = model(augment(train_images[indices]))
            loss = F.cross_entropy(logits, train_labels[indices], label_smoothing=0.03)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= 7 and step % 25 == 0:
                averaged.update_parameters(model)
        print(f"epoch {epoch} train_loss {loss.item():.4f}")

    model.load_state_dict(averaged.module.state_dict())
    del averaged
    model.prepare_for_inference()
    val_acc = accuracy(model, val_images, val_labels)
    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()