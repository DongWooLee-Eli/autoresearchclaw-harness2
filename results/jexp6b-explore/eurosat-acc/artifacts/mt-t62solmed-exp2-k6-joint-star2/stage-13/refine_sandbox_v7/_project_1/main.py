"""Train a EuroSAT classifier with a contrastive embedding and neighbor voting."""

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
EMBEDDING_DIM = 128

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

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 48),
            nn.SiLU(inplace=True),
            conv_bn(48, 48),
            nn.SiLU(inplace=True),
        )
        widths = (64, 112, 176, 256)
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.MaxPool2d(2),
                ResidualBlock(in_channels, out_channels),
                ResidualBlock(out_channels, out_channels),
            )
            for in_channels, out_channels in zip((48, *widths[:-1]), widths)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(sum(widths[1:]), 10),
        )
        self.projector = nn.Sequential(
            nn.Linear(sum(widths[1:]), 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, EMBEDDING_DIM),
        )

    def forward(self, x, return_embedding=False):
        x = self.stem(x)
        features = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            if index > 0:
                features.append(x.mean(dim=(2, 3)))
        features = torch.cat(features, dim=1)
        logits = self.classifier(features)
        if return_embedding:
            return logits, self.projector(features)
        return logits

def supervised_contrastive_loss(embeddings, labels):
    embeddings = F.normalize(embeddings.float(), dim=1)
    similarities = (embeddings @ embeddings.T) / 0.12
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positives = labels[:, None].eq(labels[None, :]) & ~diagonal
    positive_count = positives.sum(dim=1)
    valid = positive_count > 0

    # The finite sentinel keeps singleton batches well defined.
    normalizer = similarities.masked_fill(diagonal, -1e4).logsumexp(dim=1)
    positive_mean = similarities.masked_fill(~positives, 0).sum(dim=1)
    positive_mean = positive_mean / positive_count.clamp_min(1)
    losses = (normalizer - positive_mean).masked_fill(~valid, 0)
    return losses.sum() / valid.sum().clamp_min(1)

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
def accuracy(model, images, labels, bank, bank_labels, use_amp):
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    bank_targets = F.one_hot(bank_labels, num_classes=10).float()
    for x, y in zip(images.split(200), labels.split(200)):
        logits = torch.zeros(len(x), 10, device=x.device)
        features = torch.zeros(len(x), EMBEDDING_DIM, device=x.device)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_amp):
            for view in (x, x.transpose(2, 3)):
                for dims in ((), (2,), (3,), (2, 3)):
                    transformed = view.flip(dims) if dims else view
                    views = transformed.contiguous(memory_format=torch.channels_last)
                    view_logits, view_features = model(views, return_embedding=True)
                    logits.add_(view_logits.float())
                    features.add_(F.normalize(view_features.float(), dim=1))

        similarities = F.normalize(features, dim=1) @ bank.T
        values, indices = similarities.topk(min(32, len(bank)), dim=1)
        weights = (values / 0.07).softmax(dim=1)
        neighbor_probs = (weights.unsqueeze(-1) * bank_targets[indices]).sum(dim=1)
        classifier_probs = (logits / 8).softmax(dim=1)
        predictions = 0.75 * classifier_probs + 0.25 * neighbor_probs
        correct += (predictions.argmax(dim=1) == y).sum()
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
    bank = torch.empty(len(train_y), EMBEDDING_DIM, device=device)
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
                logits, embeddings = model(x, return_embedding=True)
            targets = train_y[ids]
            classification_loss = F.cross_entropy(logits.float(), targets, label_smoothing=0.03)
            contrastive_loss = supervised_contrastive_loss(embeddings, targets)
            loss = classification_loss + 0.20 * contrastive_loss
            loss.backward()
            opt.step()

            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(avg_state, live_state, max(0.02, 1.0 / step))
                loss_sum.add_(classification_loss.detach())
                if epoch == EPOCHS - 1:
                    # Record each training tile as it is visited in the final epoch.
                    clean = ((train_x[ids] - mean) / std).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        _, bank_features = averaged(clean, return_embedding=True)
                    bank[ids] = F.normalize(bank_features.float(), dim=1)
        print(f"epoch {epoch + 1} train_loss {loss_sum.item() / steps_per_epoch:.4f}")

    val_acc = accuracy(averaged, val_x, val_y, bank, train_y, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()