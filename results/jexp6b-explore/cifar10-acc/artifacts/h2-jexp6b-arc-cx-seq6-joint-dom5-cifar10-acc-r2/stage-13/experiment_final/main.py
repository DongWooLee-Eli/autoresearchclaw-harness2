"""Train on the fixed CIFAR-10 subset and report final validation accuracy."""

from copy import deepcopy

import torch
from torch.nn import functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 50
PEAK_LR = 0.0018

def load_subset(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device, dtype=torch.float32)
    targets = torch.as_tensor(dataset.targets, dtype=torch.long)[subset.indices].to(device)
    return images.div_(255), targets

def augment(padded, indices, pixels):
    device = padded.device
    size = len(indices)
    offsets = torch.randint(0, 9, (2, size, 1), device=device)
    flip = torch.rand((size, 1), device=device) < 0.5
    rows = offsets[0] + pixels
    cols = offsets[1] + torch.where(flip, 31 - pixels, pixels)
    batch = padded[indices[:, None, None], rows[:, :, None], cols[:, None, :]]

    gain = torch.randn((size, 1, 1, 1), device=device).mul_(0.08).add_(1)
    bias = torch.randn((size, 1, 1, 3), device=device).mul_(0.08)
    batch.mul_(gain).add_(bias)

    centers = torch.randint(0, 32, (2, size, 1), device=device)
    cut_rows = (pixels - centers[0]).abs() < 6
    cut_cols = (pixels - centers[1]).abs() < 6
    batch.masked_fill_((cut_rows[:, :, None] & cut_cols[:, None, :]).unsqueeze(-1), 0)
    return batch.permute(0, 3, 1, 2)

def contrastive_loss(embeddings, targets):
    with torch.autocast(embeddings.device.type, enabled=False):
        unit = F.normalize(embeddings.float(), dim=1)
        similarities = unit @ unit.T / 0.12
        nonself = ~torch.eye(len(targets), dtype=torch.bool, device=targets.device)
        positives = (targets[:, None] == targets[None, :]) & nonself
        counts = positives.sum(dim=1)
        log_partition = similarities.masked_fill(~nonself, -1e4).logsumexp(dim=1)
        positive_mean = similarities.masked_fill(~positives, 0).sum(dim=1) / counts.clamp_min(1)
        valid = counts > 0
        return ((log_partition - positive_mean) * valid).sum() / valid.sum().clamp_min(1)

def view_logits(model, x, padded):
    logits = model(x).float() + model(x.flip(-1)).float()
    for row, col in ((0, 2), (4, 2), (2, 0), (2, 4)):
        shifted = padded[:, :, row:row + 32, col:col + 32]
        logits.add_(model(shifted).float(), alpha=0.25)
        logits.add_(model(shifted.flip(-1)).float(), alpha=0.25)
    return logits

@torch.inference_mode()
def accuracy(model, images, targets, use_bfloat16):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(250), targets.split(250)):
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            logits = view_logits(model, x, padded)
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / len(targets)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bfloat16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))
    train_x, train_y = load_subset(full, train, device)
    val_x, val_y = load_subset(full, val, device)
    variance, mean = torch.var_mean(train_x, dim=(0, 1, 2))
    scale = variance.sqrt()
    train_x = train_x.sub_(mean).div_(scale).permute(0, 3, 1, 2)
    val_x = val_x.sub_(mean).div_(scale).permute(0, 3, 1, 2)
    padded = F.pad(train_x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_x)
    averaged = deepcopy(model).requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=PEAK_LR, weight_decay=0.025,
        fused=device.type == "cuda",
    )
    steps_per_epoch = (len(train_y) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=PEAK_LR, epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.12, div_factor=10, final_div_factor=30, cycle_momentum=False,
    )

    source_state = model.state_dict()
    average_state = averaged.state_dict()
    floating_keys = [key for key, value in average_state.items() if value.is_floating_point()]
    sources = [source_state[key] for key in floating_keys]
    averages = [average_state[key] for key in floating_keys]
    for epoch in range(EPOCHS):
        loss_sum = torch.zeros((), device=device)
        for indices in torch.randperm(len(train_y), device=device).split(BATCH_SIZE):
            x = augment(padded, indices, pixels)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
                targets = train_y[indices]
                logits, embeddings = model(x, return_embedding=True)
                classification = F.cross_entropy(logits, targets, label_smoothing=0.05)
                loss = classification + 0.12 * contrastive_loss(embeddings, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(averages, sources, 1.0 if epoch == 0 else 0.025)
                loss_sum += classification.detach() * len(indices)
        print(f"epoch {epoch + 1} train_loss {loss_sum.item() / len(train_y):.4f}", flush=True)

    val_acc = accuracy(averaged, val_x, val_y, use_bfloat16)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()