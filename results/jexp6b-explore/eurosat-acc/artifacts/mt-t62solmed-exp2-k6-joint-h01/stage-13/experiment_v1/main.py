import copy
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import TensorDataset, random_split


DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 64
PEAK_LR = 0.002
FINAL_LR = 0.00008


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.SiLU(inplace=True)
        nn.init.constant_(self.features[-1].weight, 0.2)

    def forward(self, x):
        return self.activation(self.features(x) + self.skip(x))


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            ResidualBlock(48, 48),
        )
        self.stage1 = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(48, 96),
            ResidualBlock(96, 96),
        )
        self.stage2 = nn.Sequential(
            nn.AvgPool2d(2),
            ResidualBlock(96, 160),
            ResidualBlock(160, 160),
        )
        self.stage3 = nn.Sequential(
            nn.AvgPool2d(2),
            ResidualBlock(160, 256),
            ResidualBlock(256, 256),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(96 + 160 + 256),
            nn.Linear(96 + 160 + 256, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        fine = self.stage1(self.stem(x))
        middle = self.stage2(fine)
        coarse = self.stage3(middle)
        pooled = torch.cat(
            [features.mean(dim=(2, 3)) for features in (fine, middle, coarse)],
            dim=1,
        )
        return self.head(pooled)


def load_subset(subset, device):
    indices = torch.as_tensor(subset.indices)
    images, labels = subset.dataset.tensors
    return images.index_select(0, indices).to(device), labels.index_select(0, indices).to(
        device=device, dtype=torch.long
    )


def augment(images):
    batch_size, _, height, width = images.shape
    device = images.device
    shape = (batch_size, 1, 1, 1)

    flips = torch.rand((3, batch_size, 1, 1, 1), device=device) < 0.5
    images = torch.where(flips[0], images.flip(-1), images)
    images = torch.where(flips[1], images.flip(-2), images)
    images = torch.where(flips[2], images.transpose(-1, -2), images)

    # Translate each image independently with reflected borders.
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
    offsets = torch.randint(0, 5, (2, batch_size, 1, 1), device=device)
    rows = torch.arange(height, device=device)[None, :, None] + offsets[0]
    cols = torch.arange(width, device=device)[None, None, :] + offsets[1]
    batch = torch.arange(batch_size, device=device)[:, None, None]
    images = padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)

    contrast = torch.empty(shape, device=device).uniform_(0.88, 1.12)
    brightness = torch.empty(shape, device=device).uniform_(-0.035, 0.035)
    color_gain = torch.empty((batch_size, 3, 1, 1), device=device).uniform_(0.95, 1.05)
    center = images.mean(dim=(2, 3), keepdim=True)
    return ((images - center) * contrast + center * color_gain + brightness).clamp_(0, 1)


def learning_rate(step, total_steps, warmup_steps):
    if step < warmup_steps:
        fraction = (step + 1) / warmup_steps
        return PEAK_LR * (0.15 + 0.85 * fraction)

    progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
    return FINAL_LR + (PEAK_LR - FINAL_LR) * (1 + math.cos(math.pi * progress)) / 2


def precision_context(use_bfloat16):
    if use_bfloat16:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def accuracy(model, images, labels, mean, std, use_bfloat16):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for image_batch, label_batch in zip(images.split(256), labels.split(256)):
        image_batch = (image_batch - mean) / std
        scores = torch.zeros((len(image_batch), 10), device=images.device)
        for oriented in (image_batch, image_batch.transpose(-1, -2)):
            for dims in ((), (-1,), (-2,), (-2, -1)):
                view = oriented.flip(dims) if dims else oriented
                with precision_context(use_bfloat16):
                    logits = model(view.contiguous(memory_format=torch.channels_last))
                scores += logits.float()
        correct += (scores.argmax(dim=1) == label_batch).sum()
    return correct.item() / len(labels)


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    x, y = torch.load(DATA_PATH)
    train, val, _, _ = random_split(
        TensorDataset(x.float() / 255, y),
        [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    train_images, train_labels = load_subset(train, device)
    val_images, val_labels = load_subset(val, device)
    del x, y, train, val, _

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
    std = train_images.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged_model = copy.deepcopy(model).train(False).requires_grad_(False)

    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.025},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
    )

    parameters = list(model.parameters())
    averaged_parameters = list(averaged_model.parameters())
    statistics = [buffer for buffer in model.buffers() if buffer.is_floating_point()]
    averaged_statistics = [
        buffer for buffer in averaged_model.buffers() if buffer.is_floating_point()
    ]
    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    step = 0

    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        for indices in order.split(BATCH_SIZE):
            images = augment(train_images[indices])
            images = ((images - mean) / std).contiguous(memory_format=torch.channels_last)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps, steps_per_epoch)

            optimizer.zero_grad(set_to_none=True)
            with precision_context(use_bfloat16):
                logits = model(images)
            loss = F.cross_entropy(logits.float(), train_labels[indices], label_smoothing=0.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            optimizer.step()

            step += 1
            weight = max(0.025, 1 / step)
            with torch.no_grad():
                torch._foreach_lerp_(averaged_parameters, parameters, weight)
                torch._foreach_lerp_(averaged_statistics, statistics, weight)

    val_acc = accuracy(averaged_model, val_images, val_labels, mean, std, use_bfloat16)
    print(f"val_acc: {val_acc:.4f}")


if __name__ == "__main__":
    main()