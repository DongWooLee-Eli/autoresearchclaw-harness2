"""Train a shared-backbone classifier once on the fixed EuroSAT split."""

from copy import deepcopy
from math import cos, pi

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset, random_split

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 50
PEAK_LR = 1.2e-3

def conv_bn(in_channels, out_channels, kernel_size=3):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch = nn.Sequential(
            conv_bn(in_channels, out_channels),
            nn.SiLU(inplace=True),
            conv_bn(out_channels, out_channels),
        )
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else conv_bn(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.activation(self.branch(x) + self.skip(x))

def make_stage(in_channels, out_channels, pool):
    return nn.Sequential(
        pool,
        ResidualBlock(in_channels, out_channels),
        ResidualBlock(out_channels, out_channels),
    )

class ClassifierBranch(nn.Module):
    def __init__(self, average_pool):
        super().__init__()
        widths = (112, 176, 256)
        self.stages = nn.ModuleList(
            make_stage(
                in_channels, out_channels,
                nn.AvgPool2d(2) if average_pool and index < 2 else nn.MaxPool2d(2),
            )
            for index, (in_channels, out_channels) in enumerate(
                zip((64, *widths[:-1]), widths)
            )
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(sum(widths), 10),
        )

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x.mean(dim=(2, 3)))
        return self.classifier(torch.cat(features, dim=1))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 48),
            nn.SiLU(inplace=True),
            conv_bn(48, 48),
            nn.SiLU(inplace=True),
            make_stage(48, 64, nn.MaxPool2d(2)),
        )
        self.max_branch = ClassifierBranch(average_pool=False)
        self.avg_branch = ClassifierBranch(average_pool=True)

    def forward(self, x):
        x = self.stem(x)
        return torch.stack((self.max_branch(x), self.avg_branch(x)))

def load_data(device):
    x, y = torch.load(DATA_PATH, map_location="cpu")
    dataset = TensorDataset(x.float() / 255, y)
    train, val, _, _ = random_split(
        dataset, [5000, 10000, 10000, 2000],
        generator=torch.Generator().manual_seed(0),
    )
    train_x = dataset.tensors[0][train.indices].to(device)
    train_y = y[train.indices].to(device=device, dtype=torch.long)
    val_x = dataset.tensors[0][val.indices].to(device)
    val_y = y[val.indices].to(device=device, dtype=torch.long)
    return train_x, train_y, val_x, val_y

def augment(x, axis, batch_ids):
    batch, _, size, _ = x.shape
    device = x.device
    shape = (batch, 1, 1)
    row = axis.view(1, size, 1)
    col = axis.view(1, 1, size)
    transpose, flip_row, flip_col = torch.randint(
        2, (3, *shape), device=device, dtype=torch.bool
    ).unbind()
    row, col = torch.where(transpose, col, row), torch.where(transpose, row, col)
    row = torch.where(flip_row, size - 1 - row, row)
    col = torch.where(flip_col, size - 1 - col, col)
    dy, dx = torch.randint(-3, 4, (2, *shape), device=device).unbind()
    row = (size - 1) - ((size - 1) - (row + dy).abs()).abs()
    col = (size - 1) - ((size - 1) - (col + dx).abs()).abs()
    x = x.permute(0, 2, 3, 1)[batch_ids, row, col].permute(0, 3, 1, 2)

    contrast = torch.rand(batch, 1, 1, 1, device=device) * 0.32 + 0.84
    brightness = torch.rand(batch, 1, 1, 1, device=device) * 0.24 + 0.88
    channel_gain = torch.rand(batch, 3, 1, 1, device=device) * 0.12 + 0.94
    center = x.mean(dim=(2, 3), keepdim=True)
    return (((x - center) * contrast + center) * brightness * channel_gain).clamp_(0, 1)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(200), labels.split(200)):
        logits = torch.zeros(len(x), 10, device=x.device)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_amp):
            for view in (x, x.transpose(2, 3)):
                for dims in ((), (2,), (3,), (2, 3)):
                    transformed = view.flip(dims) if dims else view
                    views = transformed.contiguous(memory_format=torch.channels_last)
                    logits.add_(model(views).float().mean(dim=0))
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_x, train_y, val_x, val_y = load_data(device)
    mean = train_x.mean(dim=(0, 2, 3), keepdim=True)
    std = train_x.std(dim=(0, 2, 3), keepdim=True).clamp_min_(1e-6)
    val_x.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = deepcopy(model).train(False).requires_grad_(False)
    live_state = [value for value in model.state_dict().values() if value.is_floating_point()]
    avg_state = [value for value in averaged.state_dict().values() if value.is_floating_point()]
    opt = torch.optim.AdamW(
        model.parameters(), lr=PEAK_LR, weight_decay=0.02,
        fused=device.type == "cuda",
    )

    axis = torch.arange(train_x.size(-1), device=device)
    batch_ids = torch.arange(BATCH_SIZE, device=device).view(-1, 1, 1)
    steps_per_epoch = (len(train_y) + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    warmup = steps_per_epoch // 2
    step = 0
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_y), device=device)
        loss_sum = torch.zeros((), device=device)
        for ids in order.split(BATCH_SIZE):
            if step < warmup:
                scale = 0.1 + 0.9 * step / warmup
            else:
                progress = (step - warmup) / (total_steps - warmup - 1)
                scale = 0.05 + 0.475 * (1.0 + cos(pi * progress))
            opt.param_groups[0]["lr"] = PEAK_LR * scale

            x = augment(train_x[ids], axis, batch_ids[:len(ids)])
            x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                # Supervise both branches individually before averaging at inference.
                targets = train_y[ids].repeat(logits.size(0))
                loss = F.cross_entropy(logits.flatten(0, 1).float(), targets, label_smoothing=0.03)
            loss.backward()
            opt.step()

            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(avg_state, live_state, max(0.02, 1.0 / step))
                loss_sum.add_(loss.detach())
        print(f"epoch {epoch + 1} train_loss {loss_sum.item() / steps_per_epoch:.4f}")

    val_acc = accuracy(averaged, val_x, val_y, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()