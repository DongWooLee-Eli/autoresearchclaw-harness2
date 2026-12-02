"""Train one EuroSAT classifier and report its final validation accuracy."""
from copy import deepcopy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, random_split

from model import CNN

DATA_PATH = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt"
EPOCHS = 10
BATCH_SIZE = 16
PEAK_LR = 0.0012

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
    gain = torch.empty(batch, 1, 1, 1, device=device).uniform_(0.85, 1.15)
    offset = torch.empty(batch, 1, 1, 1, device=device).uniform_(-0.04, 0.04)
    color = torch.empty(batch, 3, 1, 1, device=device).uniform_(-0.015, 0.015)
    return (images * gain + offset + color).clamp_(0, 1)

def mix_patches(images, grid):
    batch = images.size(0)
    shape = (batch, 1, 1)
    device = images.device
    sides = torch.randint(8, 19, (batch, 2, 1, 1), device=device)
    top = (torch.rand(shape, device=device) * (33 - sides[:, 0])).long()
    left = (torch.rand(shape, device=device) * (33 - sides[:, 1])).long()
    rows = (grid >= top) & (grid < top + sides[:, 0])
    cols = (grid.T >= left) & (grid.T < left + sides[:, 1])
    mask = rows & cols & (torch.rand(shape, device=device) < 0.35)
    mixed = torch.where(mask.unsqueeze(1), images.roll(1, dims=0), images)
    donor_weight = mask.float().mean(dim=(1, 2), keepdim=False)
    return mixed, donor_weight

@torch.inference_mode()
def accuracy(model, images, labels, device):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in zip(images.split(256), labels.split(256)):
            # Rotating this translated view covers the four diagonal shifts.
            translated = F.pad(x, (2, 2, 2, 2), mode="reflect")[..., 4:36, 4:36]
            scores = x.new_zeros((len(x), 10))
            for source, weight in ((x, 1.0), (translated, 0.5)):
                for turns in range(4):
                    view = source.rot90(turns, dims=(-2, -1))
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
    decay_start = 2 * steps_per_epoch
    step = 0

    for epoch in range(EPOCHS):
        epoch_loss = torch.zeros((), device=device)
        permutation = torch.randperm(len(train_x), device=device)
        use_patch_mix = 1 <= epoch < 7
        for indices in permutation.tensor_split(steps_per_epoch):
            if step < warmup_steps:
                lr_scale = (step + 1) / warmup_steps
            elif step < decay_start:
                lr_scale = 1.0
            else:
                progress = (step - decay_start) / (total_steps - decay_start - 1)
                lr_scale = 0.06 + 0.94 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * lr_scale

            batch = (augment(train_x[indices], grid) - mean) / std
            labels = train_y[indices]
            if use_patch_mix:
                batch, donor_weight = mix_patches(batch, grid)
            batch = batch.contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_cuda):
                logits = model(batch)
                if use_patch_mix:
                    original_loss = F.cross_entropy(
                        logits, labels, reduction="none", label_smoothing=0.05
                    )
                    donor_loss = F.cross_entropy(
                        logits, labels.roll(1), reduction="none", label_smoothing=0.05
                    )
                    loss = torch.lerp(original_loss, donor_loss, donor_weight).mean()
                else:
                    loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
            epoch_loss += loss.detach() * len(indices)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                decay = min(0.9925, step / (step + 1))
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