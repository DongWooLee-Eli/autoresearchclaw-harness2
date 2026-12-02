"""Train once on the fixed CIFAR-10 subset and score the validation split."""

import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 50
PADDING = 4
IMAGE_SIZE = 32
EVAL_SHIFT = 2

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    labels = torch.tensor(full.targets, device=device)[subset.indices]
    return images.permute(0, 3, 1, 2).float().div_(255), labels

def augment(padded, indices, pixels):
    device = padded.device
    count = indices.numel()
    offsets = torch.randint(2 * PADDING + 1, (2, count, 1, 1), device=device)
    flipped = torch.rand((count, 1, 1), device=device) < 0.5
    rows = offsets[0] + pixels.view(1, -1, 1)
    columns = offsets[1] + torch.where(flipped, IMAGE_SIZE - 1 - pixels, pixels)
    crops = padded[indices[:, None, None], rows, columns]

    return crops.permute(0, 3, 1, 2)

def lr_multiplier(step, total_steps):
    progress = min(step / total_steps, 1.0)
    if progress < 0.05:
        return 0.1 + 0.9 * progress / 0.05
    if progress < 0.5:
        return 1.0
    phase = (progress - 0.5) / 0.5
    return 0.05 + 0.475 * (1.0 + math.cos(math.pi * phase))

def translated_logits(model, images):
    padded = F.pad(images, (EVAL_SHIFT,) * 4, mode="reflect")
    logits = 4.0 * (model(images).float() + model(images.flip((3,))).float())
    # Give the center view one third of the total weight.
    for top in (0, EVAL_SHIFT, 2 * EVAL_SHIFT):
        for left in (0, EVAL_SHIFT, 2 * EVAL_SHIFT):
            if (top, left) == (EVAL_SHIFT, EVAL_SHIFT):
                continue
            view = padded[:, :, top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]
            view = view.contiguous(memory_format=torch.channels_last)
            logits += model(view).float() + model(view.flip((3,))).float()
    return logits / 24.0

@torch.inference_mode()
def accuracy(model, images, labels):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            logits = translated_logits(model, x)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    val_images, val_labels = load_subset(full, val, device)
    std, mean = torch.std_mean(train_images, dim=(0, 2, 3), correction=0, keepdim=True)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    padded = F.pad(train_images, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    pixels = torch.arange(IMAGE_SIZE, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=0.002,
        weight_decay=0.02,
    )
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, total_steps)
    )
    averaged_model = AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(0.99), use_buffers=True
    )

    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, pixels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), train_labels[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= EPOCHS // 2:
                averaged_model.update_parameters(model)

    print(f"val_acc: {accuracy(averaged_model, val_images, val_labels):.4f}")

if __name__ == "__main__":
    main()