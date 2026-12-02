"""Train once on the fixed CIFAR-100 subset and score the final model."""
import math

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR100

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar100/data"
EPOCHS = 10
BATCH_SIZE = 10
PEAK_LR = 0.00105

def subset_tensors(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device, dtype=torch.float32)
    labels = torch.tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images.div_(255), labels

def augment(padded):
    batch = padded.size(0)
    device = padded.device
    shape = (batch, 1, 1)
    grid = torch.arange(32, device=device)
    row = grid.view(1, 32, 1)
    col = grid.view(1, 1, 32)
    rows = row + torch.randint(9, shape, device=device)
    flip = torch.rand(shape, device=device) < 0.5
    cols = torch.where(flip, 31 - col, col) + torch.randint(9, shape, device=device)
    samples = torch.arange(batch, device=device).view(shape)
    x = padded[samples, rows, cols]

    contrast = 0.8 + 0.4 * torch.rand((batch, 1, 1, 1), device=device)
    color_shift = 0.3 * (torch.rand((batch, 1, 1, 3), device=device) - 0.5)
    x = x * contrast + color_shift

    center = torch.randint(32, (2, *shape), device=device)
    erase = ((row - center[0]).abs() < 5) & ((col - center[1]).abs() < 5)
    erase = erase & (torch.rand(shape, device=device) < 0.7)
    return x.masked_fill(erase.unsqueeze(-1), 0).permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, amp_enabled):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(128), labels.split(128)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(x).float() + model(x.flip(3)).float()
            for top, left in ((0, 2), (4, 2), (2, 0), (2, 4)):
                crop = padded[:, :, top:top + 32, left:left + 32]
                logits += 0.25 * (model(crop).float() + model(crop.flip(3)).float())
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR100(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = subset_tensors(full, train, device)
    val_x, val_y = subset_tensors(full, val, device)
    std, mean = torch.std_mean(train_x, dim=(0, 1, 2), unbiased=False)
    train_x.sub_(mean).div_(std)
    val_x.sub_(mean).div_(std)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    train_x = train_x.permute(0, 3, 1, 2)
    model.initialize_whitening(train_x)
    train_x = F.pad(train_x, (4, 4, 4, 4), mode="reflect")
    train_x = train_x.permute(0, 2, 3, 1).contiguous()

    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.997), use_buffers=True)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=PEAK_LR,
        betas=(0.9, 0.995),
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    steps_per_epoch = math.ceil(train_y.numel() / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = steps_per_epoch // 2

    step = 0
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = torch.zeros((), device=device)
        order = torch.randperm(train_y.numel(), device=device)
        for indices in order.split(BATCH_SIZE):
            if step < warmup_steps:
                lr_factor = 0.1 + 0.9 * step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps - 1)
                lr_factor = 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = PEAK_LR * lr_factor

            x, y = augment(train_x[indices]), train_y[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            if epoch >= EPOCHS // 2:
                averaged.update_parameters(model)
            epoch_loss += loss.detach() * y.numel()
            step += 1
        print(f"epoch {epoch + 1} train_loss {epoch_loss.item() / train_y.numel():.4f}")

    val_acc = accuracy(averaged, val_x, val_y, amp_enabled)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()