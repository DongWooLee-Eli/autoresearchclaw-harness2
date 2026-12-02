"""Train one EuroSAT classifier and report its final validation accuracy."""
from copy import deepcopy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split

from model import CNN

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 32
PEAK_LR = 0.0015

def resample(images, angle, scale):
    cosine = angle.cos() * scale
    sine = angle.sin() * scale
    zero = torch.zeros_like(angle)
    matrix = torch.stack((cosine, -sine, zero, sine, cosine, zero), dim=1)
    coordinates = F.affine_grid(matrix.reshape(-1, 2, 3), images.shape, align_corners=False)
    return F.grid_sample(images, coordinates, padding_mode="reflection", align_corners=False)

def augment(images, grid):
    batch = images.size(0)
    device = images.device
    transforms = torch.rand(batch, 3, 1, 1, device=device) < 0.5
    row = torch.where(transforms[:, 0], grid.T, grid)
    col = torch.where(transforms[:, 0], grid, grid.T)
    shift = torch.randint(-3, 4, (batch, 2, 1, 1), device=device)
    row = torch.where(transforms[:, 1], 31 - row, row) + shift[:, 0]
    col = torch.where(transforms[:, 2], 31 - col, col) + shift[:, 1]
    row = 31 - (31 - row.abs()).abs()
    col = 31 - (31 - col.abs()).abs()
    index = (32 * row + col).reshape(batch, 1, 1024).expand(-1, 3, -1)
    images = images.flatten(2).gather(2, index).reshape(batch, 3, 32, 32)
    warp = torch.rand(batch, device=device) < 0.5
    angle = torch.empty(batch, device=device).uniform_(-0.32, 0.32) * warp
    scale = 1 + torch.empty(batch, device=device).uniform_(-0.18, 0.18) * warp
    images = resample(images, angle, scale)
    gain = torch.empty(batch, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    offset = torch.empty(batch, 1, 1, 1, device=device).uniform_(-0.04, 0.04)
    color = torch.empty(batch, 3, 1, 1, device=device).uniform_(-0.015, 0.015)
    return (images * gain + offset + color).clamp_(0, 1)

@torch.inference_mode()
def accuracy(model, images, labels, device):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in zip(images.split(256), labels.split(256)):
            angle = x.new_zeros(len(x))
            zoomed = resample(x, angle, x.new_full((len(x),), 0.88))
            scores = x.new_zeros((len(x), 10))
            for scaled, weight in ((x, 2.0), (zoomed, 1.0)):
                for turns in range(4):
                    view = scaled.rot90(turns, dims=(-2, -1))
                    for transformed in (view, view.flip(-1)):
                        logits = model(transformed.contiguous(memory_format=torch.channels_last))
                        scores.add_(logits.float(), alpha=weight)
            correct += (scores.argmax(1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    x, y = torch.load(DATA_PATH)
    dataset = TensorDataset(x.float() / 255, y)
    train, val, _, _ = random_split(
        dataset, [5000, 10000, 10000, 2000], generator=torch.Generator().manual_seed(0)
    )
    train_x = dataset.tensors[0][train.indices].to(device)
    train_y = y[train.indices].to(device=device, dtype=torch.long)
    val_x = dataset.tensors[0][val.indices].to(device)
    val_y = y[val.indices].to(device=device, dtype=torch.long)
    del x, y, dataset, train, val, _

    mean = train_x.mean((0, 2, 3), keepdim=True)
    std = train_x.std((0, 2, 3), keepdim=True).clamp_min_(1e-6)
    val_x = (val_x - mean) / std
    grid = torch.arange(32, device=device).reshape(32, 1)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    averaged = deepcopy(model).requires_grad_(False)
    params = list(model.parameters())
    averaged_params = list(averaged.parameters())
    optimizer = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=0.015, fused=use_cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    steps_per_epoch = math.ceil(len(train_x) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2
    step = 0

    for epoch in range(EPOCHS):
        epoch_loss = torch.zeros((), device=device)
        permutation = torch.randperm(len(train_x), device=device)
        for indices in permutation.tensor_split(steps_per_epoch):
            if step < warmup_steps:
                lr_scale = (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                lr_scale = 0.06 + 0.94 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * lr_scale

            batch = (augment(train_x[indices], grid) - mean) / std
            batch = batch.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_cuda):
                loss = F.cross_entropy(model(batch), train_y[indices], label_smoothing=0.05)
            epoch_loss += loss.detach() * len(indices)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                decay = min(0.985, step / (step + 1))
                torch._foreach_lerp_(averaged_params, params, 1 - decay)
            step += 1
        print(f"epoch {epoch + 1} train_loss {epoch_loss.item() / len(train_x):.4f}", flush=True)

    with torch.no_grad():
        for target, source in zip(averaged.buffers(), model.buffers()):
            target.copy_(source)
    val_acc = accuracy(averaged, val_x, val_y, device)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()