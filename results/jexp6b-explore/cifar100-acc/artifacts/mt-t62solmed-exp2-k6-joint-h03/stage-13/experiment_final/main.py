import copy
import math

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR100

from model import CNN

DATA_ROOT = (
    "/data/mingyu/research/codebase/ppanjju/harness2/"
    "dongwoo-arc/agi-harness2/cifar100/data"
)
EPOCHS = 10
BATCH_SIZE = 40
PEAK_LR = 0.0015
FINAL_LR = 0.00008

def load_split(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(device)
    labels = torch.tensor(
        [dataset.targets[index] for index in subset.indices],
        dtype=torch.long,
        device=device,
    )
    return images.float().div_(255), labels

@torch.no_grad()
def whitening_filters(images):
    patches = images.reshape(-1, 16, 2, 16, 2, 3)
    patches = patches.permute(0, 1, 3, 5, 2, 4).reshape(-1, 12)
    patches.sub_(patches.mean(dim=0))
    covariance = (patches.T @ patches) / (len(patches) - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    filters = eigenvectors.T / (eigenvalues.clamp_min(0) + 0.035).sqrt()[:, None]
    filters = filters.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters), dim=0)

def augment(padded, indices, grid, radius, affine, erase):
    device = padded.device
    size = len(indices)
    offsets = torch.randint(
        4 - radius, 5 + radius, (2, size, 1, 1), device=device
    )
    flipped = torch.rand(size, 1, 1, device=device) < 0.5
    rows = grid[None, :, None] + offsets[0]
    cols = torch.where(flipped, 31 - grid[None, None, :], grid[None, None, :])
    images = padded[indices[:, None, None], rows, cols + offsets[1]]

    gain = torch.rand(size, 1, 1, 1, device=device).mul_(0.32).add_(0.84)
    shift = torch.rand(size, 1, 1, 3, device=device).mul_(0.28).sub_(0.14)
    saturation = torch.rand(size, 1, 1, 1, device=device).mul_(0.4).add_(0.8)
    gray = images.mean(dim=-1, keepdim=True)
    images = ((images - gray) * saturation + gray).mul_(gain).add_(shift)
    images = images.permute(0, 3, 1, 2)

    if affine:
        angle = torch.rand(size, device=device).mul_(0.36).sub_(0.18)
        scale = torch.rand(size, 2, device=device).mul_(0.24).add_(0.88)
        sx, sy = scale.unbind(dim=1)
        cosine, sine = angle.cos(), angle.sin()
        zero = torch.zeros_like(cosine)
        matrices = torch.stack(
            (sx * cosine, -sy * sine, zero, sx * sine, sy * cosine, zero),
            dim=1,
        ).reshape(-1, 2, 3)
        coords = F.affine_grid(matrices, images.shape, align_corners=False)
        images = F.grid_sample(
            images, coords, padding_mode="reflection", align_corners=False
        )

    if erase:
        centers = torch.randint(0, 32, (2, size, 1, 1), device=device)
        erase_rows = (grid[None, :, None] - centers[0]).abs() < 5
        erase_cols = (grid[None, None, :] - centers[1]).abs() < 5
        apply = torch.rand(size, 1, 1, device=device) < 0.4
        images.masked_fill_((erase_rows & erase_cols & apply).unsqueeze(1), 0)

    return images.contiguous(memory_format=torch.channels_last)

def cutmix(images, targets, grid):
    size = len(images)
    device = images.device
    partners = torch.randperm(size, device=device)
    widths = torch.randint(11, 25, (size, 1, 1), device=device)
    heights = torch.randint(11, 25, (size, 1, 1), device=device)
    centers = torch.randint(0, 32, (2, size, 1, 1), device=device)
    rows = grid[None, :, None] - (centers[0] - heights // 2)
    cols = grid[None, None, :] - (centers[1] - widths // 2)
    mask = (rows >= 0) & (rows < heights) & (cols >= 0) & (cols < widths)
    fraction = mask.float().mean(dim=(1, 2)).unsqueeze(1)
    mixed = torch.where(mask.unsqueeze(1), images[partners], images)
    return (
        mixed.contiguous(memory_format=torch.channels_last),
        targets.lerp(targets[partners], fraction),
    )

def learning_rate(step, steps_per_epoch, total_steps):
    warmup = steps_per_epoch // 2
    decay_start = steps_per_epoch * 2
    if step < warmup:
        return PEAK_LR * (0.1 + 0.9 * (step + 1) / warmup)
    if step < decay_start:
        return PEAK_LR
    progress = (step - decay_start) / (total_steps - decay_start - 1)
    return FINAL_LR + (PEAK_LR - FINAL_LR) * (1 + math.cos(math.pi * progress)) / 2

def feature_kernel(left, right):
    similarity = left @ right.T
    local = ((similarity - 1.0) * 3.0).exp_()
    return similarity.mul_(0.75).add_(local, alpha=0.25)

@torch.no_grad()
def fit_kernel_head(features, targets):
    features = F.normalize(features, dim=1)
    counts = targets.sum(dim=0)
    class_weights = ((counts.mean() + 10) / (counts + 10)).sqrt()
    sample_weights = targets @ class_weights
    sample_weights = sample_weights / sample_weights.mean()

    # A linear kernel captures global class boundaries. The Gaussian term
    # increases the contribution of nearby training examples.
    gram = feature_kernel(features, features)
    gram.diagonal().add_(0.55 / sample_weights)
    factor = torch.linalg.cholesky(gram)

    # Solve jointly for the coefficients and an unregularized intercept.
    ones = torch.ones_like(sample_weights).unsqueeze(1)
    solved = torch.cholesky_solve(torch.cat((targets, ones), dim=1), factor)
    solved_targets = solved[:, :-1]
    solved_ones = solved[:, -1:]
    intercept = solved_targets.sum(dim=0) / solved_ones.sum()
    coefficients = solved_targets - solved_ones * intercept
    return features, coefficients, intercept

def view_logits(model, images, kernel_head, use_amp):
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        logits, features = model(images, return_features=True)
    bank, coefficients, intercept = kernel_head
    features = F.normalize(features.float(), dim=1)
    kernel_logits = feature_kernel(features, bank) @ coefficients + intercept
    return logits.float(), kernel_logits

@torch.inference_mode()
def accuracy(model, kernel_head, images, labels, use_amp):
    model.train(False)
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    views = ((1, 1, 1.0), (0, 0, 0.25), (0, 2, 0.25), (2, 0, 0.25), (2, 2, 0.25))
    for batch, targets in zip(images.split(192), labels.split(192)):
        x = batch.permute(0, 3, 1, 2)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        neural_sum = torch.zeros(len(batch), 100, device=x.device)
        kernel_sum = torch.zeros_like(neural_sum)

        for row, col, weight in views:
            crop = padded[:, :, row:row + 32, col:col + 32]
            crop = crop.contiguous(memory_format=torch.channels_last)
            for view in (crop, crop.flip((3,))):
                neural, kernel = view_logits(model, view, kernel_head, use_amp)
                neural_sum.add_(neural, alpha=weight)
                kernel_sum.add_(kernel, alpha=weight)

        neural_sum.sub_(neural_sum.mean(dim=1, keepdim=True))
        kernel_sum.sub_(kernel_sum.mean(dim=1, keepdim=True))
        logits = F.normalize(neural_sum, dim=1).lerp(
            F.normalize(kernel_sum, dim=1), 0.25
        )
        correct += logits.argmax(dim=1).eq(targets).sum()
    return correct.item() / len(labels)

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    full = CIFAR100(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    std, mean = torch.std_mean(train_images, dim=(0, 1, 2), unbiased=False)
    train_images.sub_(mean).div_(std)

    model = CNN(whitening_filters(train_images)).to(
        device=device, memory_format=torch.channels_last
    )
    padded = F.pad(
        train_images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
    ).permute(0, 2, 3, 1).contiguous()
    del train_images
    grid = torch.arange(32, device=device)
    train_targets = F.one_hot(train_labels, num_classes=100).float()
    counts = train_targets.sum(dim=0)
    log_prior = ((counts + 10) / (counts.mean() + 10)).log()
    cached_features = torch.empty(
        len(train_labels), model.feature_count, device=device
    )

    averaged = copy.deepcopy(model).requires_grad_(False)
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in parameters if p.ndim > 1]},
            {"params": [p for p in parameters if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        betas=(0.9, 0.99),
        weight_decay=0.04,
        fused=device.type == "cuda",
    )
    source = parameters + [
        buffer for name, buffer in model.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    ]
    average = list(averaged.parameters()) + [
        buffer for name, buffer in averaged.named_buffers()
        if name.endswith(("running_mean", "running_var"))
    ]

    steps_per_epoch = math.ceil(len(train_labels) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    step = 0
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_labels), device=device)
        collect_features = epoch >= EPOCHS - 2
        for indices in order.split(BATCH_SIZE):
            mix = 1 <= epoch < 8 and step % 4 == 1
            x = augment(
                padded,
                indices,
                grid,
                radius=4 if epoch < 9 else 2,
                affine=epoch < 9 and step % 3 == 0,
                erase=1 <= epoch < 9 and not mix,
            )
            targets = train_targets[indices]
            if mix:
                x, targets = cutmix(x, targets, grid)

            lr = learning_rate(step, steps_per_epoch, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                if collect_features:
                    logits, features = model(x, return_features=True)
                else:
                    logits = model(x)
                loss = F.cross_entropy(
                    logits.float() + log_prior, targets, label_smoothing=0.035
                )

            # Reuse features from the training forward, with more weight on epoch ten.
            if collect_features:
                batch_features = F.normalize(features.detach().float(), dim=1)
                if epoch == EPOCHS - 1:
                    batch_features = cached_features[indices].lerp(batch_features, 0.75)
                cached_features[indices] = batch_features

            loss.backward()
            optimizer.step()
            with torch.no_grad():
                weight = max(0.0125, 1.0 / (step + 1))
                torch._foreach_lerp_(average, source, weight)
            step += 1

    kernel_head = fit_kernel_head(cached_features, train_targets)
    val_images, val_labels = load_split(full, val, device)
    val_images.sub_(mean).div_(std)
    val_acc = accuracy(averaged, kernel_head, val_images, val_labels, use_amp)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()