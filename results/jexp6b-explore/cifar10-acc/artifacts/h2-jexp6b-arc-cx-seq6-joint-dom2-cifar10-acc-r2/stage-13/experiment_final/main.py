"""Train on the fixed CIFAR-10 subset and score the fixed validation split."""

from copy import deepcopy
from random import Random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 48
PEAK_LR = 0.002
WHITEN_PEAK_LR = 0.0002

class ResidualRefinement(nn.Module):
    def __init__(self, channels, initial_scale):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.branch[-1].weight, initial_scale)

    def forward(self, x):
        return x + self.branch(x)

class ConvStage(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.refine = ResidualRefinement(out_channels, initial_scale=0.2)

    def forward(self, x):
        x = self.project(x)
        x = F.max_pool2d(x, 2, ceil_mode=True)
        x = F.gelu(self.norm(x))
        return F.gelu(self.refine(x))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, bias=False)
        early_width, middle_width, deep_width, context_width = 96, 192, 320, 448
        self.stage1 = ConvStage(24, early_width)
        self.stage2 = ConvStage(early_width, middle_width)
        self.stage3 = ConvStage(middle_width, deep_width)
        self.stage4 = ConvStage(deep_width, context_width)
        self.classifier = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(middle_width + 5 * deep_width + 2 * context_width, 10),
        )

    @torch.no_grad()
    def initialize_whitening(self, images):
        patches = F.unfold(images.float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12).double()
        patches = patches - patches.mean(dim=0)
        covariance = patches.T @ patches / (len(patches) - 1)
        values, directions = torch.linalg.eigh(covariance)
        filters = directions.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((filters, -filters), dim=0).reshape(24, 3, 2, 2)
        self.whiten.weight.copy_(filters)

    def forward(self, x):
        x = self.stage1(F.gelu(self.whiten(x)))
        middle = self.stage2(x)
        deep = self.stage3(middle)
        context = self.stage4(deep)
        spatial = F.avg_pool2d(deep, kernel_size=2).flatten(1)
        features = torch.cat(
            (
                middle.mean(dim=(2, 3)),
                spatial,
                deep.amax(dim=(2, 3)),
                context.mean(dim=(2, 3)),
                context.amax(dim=(2, 3)),
            ),
            dim=1,
        )
        return self.classifier(features)

def normalize(images):
    return images.permute(0, 3, 1, 2).float().mul_(4.0 / 255.0).sub_(2.0)

def augment(images):
    count = len(images)
    device = images.device
    axis = torch.arange(32, device=device)
    batch = torch.arange(count, device=device)[:, None, None]
    offsets = torch.randint(9, (2, count, 1, 1), device=device)
    flip = torch.rand(count, 1, 1, device=device) < 0.5
    rows = axis[None, :, None]
    columns = axis[None, None, :]
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    cropped = padded[
        batch, offsets[0] + rows, offsets[1] + torch.where(flip, 31 - columns, columns)
    ]

    centers = torch.randint(32, (2, count, 1, 1), device=device)
    cutout = ((rows - centers[0]).abs() < 4) & ((columns - centers[1]).abs() < 4)
    return cropped.masked_fill_(cutout[..., None], 0).permute(0, 3, 1, 2)

@torch.no_grad()
def accuracy(model, images, labels, use_bf16):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for pixels, targets in zip(images.split(128), labels.split(128)):
        inputs = normalize(pixels)
        padded = F.pad(inputs, (2, 2, 2, 2), mode="reflect")
        scores = torch.zeros((len(inputs), 10), device=images.device)
        with torch.autocast(
            device_type=images.device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            for row, column, weight in (
                (2, 2, 0.5),
                (0, 2, 0.125),
                (4, 2, 0.125),
                (2, 0, 0.125),
                (2, 4, 0.125),
            ):
                view = padded[:, :, row:row + 32, column:column + 32]
                pair = torch.cat((view, view.flip(-1))).contiguous(
                    memory_format=torch.channels_last
                )
                original, mirrored = model(pair).float().chunk(2)
                scores.add_(original + mirrored, alpha=0.5 * weight)
        correct += (scores.argmax(dim=1) == targets).sum()
    return correct.item() / len(labels)

def main():
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as error:
        raise RuntimeError(
            "Running main.py requires torchvision for the fixed CIFAR-10 dataset."
        ) from error

    torch.manual_seed(0)
    mixup_rng = Random(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    pixels = torch.from_numpy(full.data)
    labels = torch.tensor(full.targets, dtype=torch.long)
    train_images = pixels[train.indices].to(device)
    train_labels = labels[train.indices].to(device)
    val_images = pixels[val.indices].to(device)
    val_labels = labels[val.indices].to(device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = deepcopy(model).train(False).requires_grad_(False)
    current_state = [
        value for value in model.state_dict().values() if value.is_floating_point()
    ]
    averaged_state = [
        value for value in averaged.state_dict().values() if value.is_floating_point()
    ]
    backbone_params = [
        param for name, param in model.named_parameters() if name != "whiten.weight"
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params},
            {"params": [model.whiten.weight], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        weight_decay=0.02,
    )
    steps = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[PEAK_LR, WHITEN_PEAK_LR],
        epochs=EPOCHS,
        steps_per_epoch=steps,
        pct_start=0.1,
        div_factor=5,
        final_div_factor=20,
        cycle_momentum=False,
    )

    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for step, indices in enumerate(order.split(BATCH_SIZE)):
            inputs = normalize(train_images[indices])
            if epoch == 0 and step == 0:
                model.initialize_whitening(inputs)
                averaged.whiten.weight.copy_(model.whiten.weight)

            inputs = augment(inputs)
            targets = train_labels[indices]
            mixup = 2 <= epoch < 8 and step % 4 == 0
            if mixup:
                donor_weight = 1.0 - mixup_rng.betavariate(0.4, 0.4)
                inputs = inputs.lerp(inputs.flip(0), donor_weight)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                logits = model(inputs)
            logits = logits.float()
            loss = F.cross_entropy(logits, targets, label_smoothing=0.05)
            if mixup:
                other_loss = F.cross_entropy(
                    logits, targets.flip(0), label_smoothing=0.05
                )
                loss = loss.lerp(other_loss, donor_weight)
            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(averaged_state, current_state, 0.025)

    val_acc = accuracy(averaged, val_images, val_labels, use_bf16)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()