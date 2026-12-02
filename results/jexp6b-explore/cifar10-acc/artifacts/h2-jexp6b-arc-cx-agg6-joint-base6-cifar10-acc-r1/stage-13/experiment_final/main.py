"""Train one CIFAR-10 classifier and report accuracy on the fixed split."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 40
PADDING = 4
PEAK_LR = 0.0016
STEM_PEAK_LR = 0.0004
EMA_RATE = 0.0125

def subset_tensors(dataset, subset, device):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data).index_select(0, indices)
    labels = torch.tensor(dataset.targets, dtype=torch.long).index_select(0, indices)
    return images.to(device=device, dtype=torch.float32).div_(255.0), labels.to(device)

def augment(padded, indices, pixels, flip, cutout):
    device = padded.device
    shape = (indices.numel(), 1, 1)
    top = torch.randint(2 * PADDING + 1, shape, device=device)
    left = torch.randint(2 * PADDING + 1, shape, device=device)
    y = pixels.view(1, 32, 1)
    x = pixels.view(1, 1, 32)
    rows = top + y
    cols = left + torch.where(flip.view(shape), 31 - x, x)
    images = padded[indices.view(-1, 1, 1), rows, cols]

    if cutout:
        center_y = torch.randint(32, shape, device=device)
        center_x = torch.randint(32, shape, device=device)
        mask = (
            ((y - center_y).abs() < 3)
            & ((x - center_x).abs() < 3)
            & (torch.rand(shape, device=device) < 0.5)
        )
        images.masked_fill_(mask.unsqueeze(-1), 0.0)

    return images.permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_bf16):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    crops = (
        (1, 1, 8),
        (0, 0, 1), (0, 1, 1), (0, 2, 1),
        (1, 0, 1), (1, 2, 1),
        (2, 0, 1), (2, 1, 1), (2, 2, 1),
    )

    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for images_batch, labels_batch in zip(images.split(256), labels.split(256)):
            padded = F.pad(
                images_batch.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="reflect"
            )
            scores = torch.zeros(
                (labels_batch.numel(), 10), dtype=torch.float32, device=images.device
            )
            for top, left, weight in crops:
                crop = padded[:, :, top : top + 32, left : left + 32]
                crop = crop.contiguous(memory_format=torch.channels_last)
                scores.add_(model(crop).float(), alpha=weight)
                scores.add_(model(crop.flip(-1)).float(), alpha=weight)
            correct += (scores.argmax(dim=1) == labels_batch).sum()

    return correct.item() / labels.numel()

def ema_tensors(model):
    tensors = list(model.parameters())
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            tensors.extend((module.running_mean, module.running_var))
    return tensors

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, unused = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(full, train, device)
    val_images, val_labels = subset_tensors(full, val, device)
    del full, train, val, unused

    std, mean = torch.std_mean(train_images, dim=(0, 1, 2), correction=0)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    train_nchw = train_images.permute(0, 3, 1, 2)

    model = CNN(train_nchw).to(device=device, memory_format=torch.channels_last)
    padded = F.pad(train_nchw, (PADDING,) * 4, mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    del train_images, train_nchw
    pixels = torch.arange(32, device=device)

    averaged = deepcopy(model).requires_grad_(False)
    model_state = ema_tensors(model)
    averaged_state = ema_tensors(averaged)

    stem_weight = model.whitening.weight
    decay = [
        parameter for parameter in model.parameters()
        if parameter is not stem_weight and parameter.ndim > 1
    ]
    no_decay = [parameter for parameter in model.parameters() if parameter.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.025},
            {"params": no_decay, "weight_decay": 0.0},
            {"params": [stem_weight], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        fused=device.type == "cuda",
    )
    steps_per_epoch = (train_labels.numel() + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[PEAK_LR, PEAK_LR, STEM_PEAK_LR],
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.12,
        cycle_momentum=False,
        div_factor=10.0,
        final_div_factor=50.0,
    )

    model.train()
    stem_weight.requires_grad_(False)
    for epoch in range(EPOCHS):
        if epoch == 1:
            stem_weight.requires_grad_(True)

        if epoch % 2 == 0:
            flips = torch.rand(train_labels.numel(), device=device) < 0.5
        else:
            flips = ~flips

        order = torch.randperm(train_labels.numel(), device=device)
        loss_sum = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            images = augment(
                padded, indices, pixels, flips[indices], cutout=1 <= epoch < 9
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(images)
            loss = F.cross_entropy(
                logits.float(), train_labels[indices], label_smoothing=0.04
            )
            loss.backward()
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                loss_sum += loss.detach() * indices.numel()
                if epoch >= 4:
                    torch._foreach_lerp_(averaged_state, model_state, EMA_RATE)

        if epoch == 3:
            averaged.load_state_dict(model.state_dict())

        print(f"epoch {epoch + 1} train_loss {loss_sum.item() / train_labels.numel():.4f}")

    val_acc = accuracy(averaged, val_images, val_labels, use_bf16)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()