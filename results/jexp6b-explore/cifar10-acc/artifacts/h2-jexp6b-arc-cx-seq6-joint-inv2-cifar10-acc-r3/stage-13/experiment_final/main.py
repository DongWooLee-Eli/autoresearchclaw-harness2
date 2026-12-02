"""Train once on the fixed CIFAR-10 subset and report final validation accuracy."""

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32

def load_subset(full, indices, device):
    images = torch.from_numpy(full.data[indices]).to(device, dtype=torch.float32)
    labels = torch.as_tensor(full.targets, dtype=torch.long)[indices].to(device)
    return images.permute(0, 3, 1, 2).mul_(2 / 255).sub_(1), labels

def augment(padded):
    batch_size = padded.shape[0]
    device = padded.device
    pixels = torch.arange(32, device=device)
    offsets = torch.randint(0, 9, (2, batch_size, 1), device=device)
    flip = torch.rand(batch_size, 1, device=device) < 0.5
    rows = pixels + offsets[0]
    cols = torch.where(flip, 31 - pixels, pixels) + offsets[1]
    batch = torch.arange(batch_size, device=device)
    crops = padded[batch[:, None, None], rows[:, :, None], cols[:, None, :]]
    centers = torch.randint(0, 32, (2, batch_size, 1), device=device)
    row_delta = pixels - centers[0]
    col_delta = pixels - centers[1]
    cut_rows = (row_delta >= -4) & (row_delta < 4)
    cut_cols = (col_delta >= -4) & (col_delta < 4)
    apply_cutout = torch.rand(batch_size, 1, 1, device=device) < 0.5
    mask = cut_rows[:, :, None] & cut_cols[:, None, :] & apply_cutout
    return crops.masked_fill_(mask[..., None], 0).permute(0, 3, 1, 2)

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), labels.split(256)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = (model(x).float() + model(x.flip((3,))).float()) * 0.25
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
                crop = padded[:, :, row:row + 32, col:col + 32]
                logits += (model(crop).float() + model(crop.flip((3,))).float()) * 0.0625
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.allow_tf32 = True

    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_x, train_y = load_subset(full, train.indices, device)
    val_x, val_y = load_subset(full, val.indices, device)
    padded_train = F.pad(train_x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x[:256])
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=0.0025, weight_decay=0.025, fused=device.type == "cuda"
    )
    steps_per_epoch = (len(train_y) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.0025, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.15, cycle_momentum=False, div_factor=10, final_div_factor=100,
    )

    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98))
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_y), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded_train[indices])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), train_y[indices], label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= 7:
                averaged.update_parameters(model)

    val_acc = accuracy(averaged, val_x, val_y, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()