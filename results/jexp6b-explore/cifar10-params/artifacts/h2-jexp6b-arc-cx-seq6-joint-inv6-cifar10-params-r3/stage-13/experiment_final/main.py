"""Train once on the fixed CIFAR-10 subset and score the pruned model."""

import json

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
PRUNE_EPOCH = 7
PRUNE_CHANNELS = 3
PADDING = 3
DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"

def subset_tensors(dataset, subset, device):
    images = torch.from_numpy(dataset.data)[subset.indices].to(device)
    labels = torch.as_tensor(dataset.targets)[subset.indices].to(device)
    return images, labels

def normalize(images):
    return images.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)

def augment(images, indices, pixels):
    n = indices.numel()
    device = indices.device
    offsets = torch.randint(2 * PADDING + 1, (2, n, 1), device=device)
    rows = pixels + offsets[0]
    flip = torch.rand((n, 1), device=device) < 0.5
    cols = torch.where(flip, pixels.flip(0), pixels) + offsets[1]
    return images[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

@torch.no_grad()
def accuracy(model, images, labels, translated=False):
    model.train(False)
    counts = torch.zeros(4, dtype=torch.long, device=labels.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x)
        logits = model(x)
        counts[0] += (logits.argmax(1) == y).sum()
        if translated:
            flip_pair = logits + model(x.flip(-1))
            counts[1] += (flip_pair.argmax(1) == y).sum()
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            combined = 4 * flip_pair
            for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
                shifted = padded[:, :, row:row + 32, col:col + 32]
                combined += model(shifted) + model(shifted.flip(-1))
            counts[2] += (combined.argmax(1) == y).sum()
            for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
                shifted = padded[:, :, row:row + 32, col:col + 32]
                combined += 0.5 * (model(shifted) + model(shifted.flip(-1)))
            counts[3] += (combined.argmax(1) == y).sum()
    return tuple(count / labels.numel() for count in counts.tolist())

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full = CIFAR10(DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(full, train, device)
    val_images, val_labels = subset_tensors(full, val, device)
    train_images = F.pad(
        train_images.permute(0, 3, 1, 2), (PADDING,) * 4, mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    steps_per_epoch = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
        pct_start=0.15, cycle_momentum=False,
    )

    energy = torch.zeros(12, device=device)
    pruned = None

    @torch.no_grad()
    def collect_channel_energy(_module, _args, output):
        energy.add_(output.square().sum(dim=(0, 2, 3)))

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train), device=device)
        collecting = epoch + 1 == PRUNE_EPOCH
        if collecting:
            hook = model.stage2[0].register_forward_hook(collect_channel_energy)

        for indices in order.split(BATCH_SIZE):
            x = normalize(augment(train_images, indices, pixels))
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), train_labels[indices])
            loss.backward()
            opt.step()
            if pruned is not None:
                model.zero_stage1_channels(pruned)
            schedule.step()

        if collecting:
            hook.remove()
        single_acc, *_ = accuracy(model, val_images, val_labels)
        print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {single_acc:.4f}")

        if collecting:
            mixing = model.stage2[1].weight.detach().square().sum(dim=(0, 2, 3))
            pruned = (energy * mixing).topk(PRUNE_CHANNELS, largest=False).indices
            model.zero_stage1_channels(pruned)
            compressed_acc, *_ = accuracy(model, val_images, val_labels)
            print(f"compression single_view_before {single_acc:.4f} after {compressed_acc:.4f}")

    model.fuse_for_inference(pruned)
    single_acc, flip_acc, axial_acc, val_acc = accuracy(
        model, val_images, val_labels, translated=True
    )
    print(
        f"final fused_single_acc {single_acc:.4f} "
        f"fused_flip_acc {flip_acc:.4f} axial_acc {axial_acc:.4f} grid_acc {val_acc:.4f}"
    )

    n_params = sum(t.numel() for t in model.parameters()) + sum(t.numel() for t in model.buffers())
    print(json.dumps({"val_acc": round(val_acc, 4), "n_params": n_params}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"params: {n_params if val_acc >= 0.50 else 10**9}")

if __name__ == "__main__":
    main()