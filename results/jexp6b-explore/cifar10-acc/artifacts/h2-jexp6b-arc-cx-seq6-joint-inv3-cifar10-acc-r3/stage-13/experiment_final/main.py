"""Train and evaluate one classifier on the fixed CIFAR-10 split."""
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16
PEAK_LR = 0.00125
EMA_INTERVAL = 16
IMAGE_SIZE = 32
PADDING = 4
EVAL_SHIFT = 2

def load_subset(subset, device):
    images = torch.from_numpy(subset.dataset.data[subset.indices]).to(device)
    targets = torch.as_tensor(subset.dataset.targets, device=device)[subset.indices]
    return images.float().mul_(4 / 255).sub_(2), targets

def augment(padded, indices, pixels):
    batch_size = indices.numel()
    shifts = torch.randint(2 * PADDING + 1, (2, batch_size, 1), device=padded.device)
    flip = torch.rand((batch_size, 1), device=padded.device) < 0.5
    rows = shifts[0] + pixels
    cols = shifts[1] + torch.where(flip, IMAGE_SIZE - 1 - pixels, pixels)
    return padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

@torch.inference_mode()
def accuracy(model, images, targets, use_bfloat16):
    model.train(False)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    for x, y in zip(images.split(256), targets.split(256)):
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (EVAL_SHIFT,) * 4, mode="reflect")
        logits = torch.zeros((x.size(0), 10), device=x.device, dtype=torch.float32)
        offsets = ((0, 1), (EVAL_SHIFT, 2), (2 * EVAL_SHIFT, 1))
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            for top, row_weight in offsets:
                for left, col_weight in offsets:
                    crop = padded[..., top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]
                    crop = crop.contiguous(memory_format=torch.channels_last)
                    pair = model(crop).float() + model(crop.flip(-1)).float()
                    logits.add_(pair, alpha=row_weight * col_weight)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / targets.numel()

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000],
                                 generator=torch.Generator().manual_seed(0))
    train_images, train_targets = load_subset(train, device)

    model = CNN()
    train_nchw = train_images.permute(0, 3, 1, 2)
    model.init_whitening(train_nchw[:512].cpu())
    model = model.to(device=device, memory_format=torch.channels_last)
    padded = F.pad(train_nchw, (PADDING,) * 4, mode="reflect").permute(0, 2, 3, 1)
    del train_images, train_nchw
    pixels = torch.arange(IMAGE_SIZE, device=device)

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=PEAK_LR, weight_decay=0.02,
                                  fused=device.type == "cuda")
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=PEAK_LR, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.15, div_factor=10, final_div_factor=100, cycle_momentum=False,
    )
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9), use_buffers=True)
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        loss_sum = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            x = augment(padded, indices, pixels).permute(0, 3, 1, 2)
            y = train_targets[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            if epoch >= 5 and step % EMA_INTERVAL == 0:
                averaged.update_parameters(model)
            loss_sum += loss.detach() * indices.numel()
        print(f"epoch {epoch + 1} train_loss {loss_sum.item() / len(train):.4f}", flush=True)

    val_images, val_targets = load_subset(val, device)
    val_acc = accuracy(averaged, val_images, val_targets, use_bfloat16)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()