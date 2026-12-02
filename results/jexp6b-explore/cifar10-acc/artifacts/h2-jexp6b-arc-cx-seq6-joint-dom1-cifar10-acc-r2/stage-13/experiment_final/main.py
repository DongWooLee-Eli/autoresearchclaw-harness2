"""Train on the fixed CIFAR-10 subset and score the final predictor."""

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 256
MAX_LR = 0.0021
WEIGHT_DECAY = 0.0144
PADDING = 4
CUTOUT_SIZE = 8
EVAL_SHIFT = 2

def load_split(full, subset, device, mean, std):
    indices = torch.tensor(subset.indices, dtype=torch.long)
    images = torch.from_numpy(full.data).index_select(0, indices)
    images = images.to(device=device, dtype=torch.float32).div_(255.0)
    images.sub_(mean).div_(std)
    labels = torch.tensor(full.targets, dtype=torch.long).index_select(0, indices)
    return images, labels.to(device)

@torch.no_grad()
def whitening_filters(train_images):
    covariance = torch.zeros((12, 12), device=train_images.device)
    patch_sum = torch.zeros(12, device=train_images.device)
    patch_count = 0

    for images in train_images.split(256):
        patches = F.unfold(images.permute(0, 3, 1, 2), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        covariance.addmm_(patches.T, patches)
        patch_sum += patches.sum(dim=0)
        patch_count += patches.size(0)

    patch_mean = patch_sum / patch_count
    covariance = covariance / patch_count - torch.outer(patch_mean, patch_mean)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.cpu())
    filters = eigenvectors.T * (eigenvalues.clamp_min(0) + 0.01).rsqrt()[:, None]
    return torch.cat((filters, -filters), dim=0).reshape(24, 3, 2, 2)

class TrainAugment:
    def __init__(self, images):
        self.images = F.pad(
            images.permute(0, 3, 1, 2),
            (PADDING, PADDING, PADDING, PADDING),
            mode="reflect",
        ).permute(0, 2, 3, 1).contiguous()
        self.rows = torch.arange(images.size(1), device=images.device)[None, :, None]
        self.cols = torch.arange(images.size(2), device=images.device)[None, None, :]

    def __call__(self, indices):
        count = indices.numel()
        device = indices.device
        offsets = torch.randint(2 * PADDING + 1, (2, count, 1, 1), device=device)
        flipped = torch.rand((count, 1, 1), device=device) < 0.5
        cols = torch.where(flipped, 31 - self.cols, self.cols)
        batch = self.images[
            indices[:, None, None],
            self.rows + offsets[0],
            cols + offsets[1],
        ]

        top = torch.randint(32 - CUTOUT_SIZE + 1, (count, 1, 1), device=device)
        left = torch.randint(32 - CUTOUT_SIZE + 1, (count, 1, 1), device=device)
        row_delta = self.rows - top
        col_delta = self.cols - left
        erase = (
            (row_delta >= 0)
            & (row_delta < CUTOUT_SIZE)
            & (col_delta >= 0)
            & (col_delta < CUTOUT_SIZE)
        )
        batch.masked_fill_(erase[..., None], 0.0)
        return batch.permute(0, 3, 1, 2)

def flip_logits(model, images):
    return model(images).float() + model(images.flip(dims=(3,))).float()

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    height, width = images.shape[-2:]
    shift = EVAL_SHIFT
    crop_starts = (0, 2 * shift)

    for batch, targets in zip(images.split(EVAL_BATCH_SIZE), labels.split(EVAL_BATCH_SIZE)):
        padded = F.pad(batch, (shift, shift, shift, shift), mode="reflect")
        with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = flip_logits(model, batch).mul_(4.0)
            for top in crop_starts:
                for left in crop_starts:
                    crop = padded[:, :, top:top + height, left:left + width]
                    crop = crop.contiguous(memory_format=torch.channels_last)
                    logits.add_(flip_logits(model, crop))
        correct += (logits.argmax(dim=1) == targets).sum()

    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, unused = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device=device)

    train_images, train_labels = load_split(full, train, device, mean, std)
    filters = whitening_filters(train_images)
    val_images, val_labels = load_split(full, val, device, mean, std)
    val_images = val_images.permute(0, 3, 1, 2)
    augment = TrainAugment(train_images)
    del train_images, train, val, unused, full

    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    model = CNN(filters).to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=MAX_LR,
        weight_decay=WEIGHT_DECAY,
        fused=device.type == "cuda",
    )
    steps_per_epoch = (train_labels.numel() + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.2,
        cycle_momentum=False,
    )

    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            batch = augment(indices)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(
                    model(batch), train_labels[indices], label_smoothing=0.05
                )
            loss.backward()
            optimizer.step()
            schedule.step()

    val_acc = accuracy(model, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()