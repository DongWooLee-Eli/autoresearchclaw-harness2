"""Train once on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

from copy import deepcopy
import json
import math
import time

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 7
CALIBRATE_FROM = 28
CALIBRATE_THROUGH = 84
CALIBRATION_SIZE = 256
# Seven training epochs plus at most 57 calibration batches use 49,592 images.
PEAK_LR = 0.0036

def normalize(images, dtype):
    return images.permute(0, 3, 1, 2).to(dtype=dtype).mul_(1.0 / 64).sub_(2)

def augment(images, axis):
    batch = images.size(0)
    shifts = torch.randint(-2, 3, (2, batch, 1), device=images.device)
    flip = torch.rand((batch, 1), device=images.device) < 0.5
    rows = (axis + shifts[0]).clamp(0, 31)
    cols = (torch.where(flip, 31 - axis, axis) + shifts[1]).clamp(0, 31)
    image_ids = torch.arange(batch, device=images.device)
    return images[image_ids[:, None, None], rows[:, :, None], cols[:, None, :]]

def stratified_order(labels):
    shuffled = torch.randperm(labels.numel(), device=labels.device)
    shuffled_labels = labels[shuffled]
    indices = []
    positions = []
    for class_id in range(10):
        members = shuffled[shuffled_labels == class_id]
        if members.numel():
            indices.append(members)
            rank = torch.arange(members.numel(), device=labels.device)
            positions.append((rank + 0.5) / members.numel())
    return torch.cat(indices)[torch.cat(positions).argsort(stable=True)]

def contrastive_loss(features, labels):
    features = features.float()
    features = F.normalize(features - features.mean(dim=1, keepdim=True), dim=1)
    similarities = (features @ features.T) / 0.15
    diagonal = torch.eye(labels.numel(), dtype=torch.bool, device=labels.device)
    positives = (labels[:, None] == labels[None, :]) & ~diagonal
    log_probs = F.log_softmax(similarities.masked_fill(diagonal, -torch.inf), dim=1)
    positive_counts = positives.sum(dim=1)
    per_image = -log_probs.masked_fill(~positives, 0).sum(dim=1) / positive_counts.clamp_min(1)
    return per_image.sum() / (positive_counts > 0).sum().clamp_min(1)

def validation_views(images, axis):
    views = [images, images.flip((-1,))]
    for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        rows = (axis + dy).clamp(0, 31)
        cols = (axis + dx).clamp(0, 31)
        shifted = images.index_select(2, rows).index_select(3, cols)
        shifted = shifted.contiguous(memory_format=torch.channels_last)
        views.extend((shifted, shifted.flip((-1,))))
    return tuple(view.split(256) for view in views)

@torch.inference_mode()
def accuracy(model, views, labels, amp, calibration=None):
    if calibration is not None:
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            model(calibration)
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for y, *image_views in zip(labels.split(256), *views):
            logits = model(image_views[0]).float()
            for images in image_views[1:]:
                logits.add_(model(images).float())
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / labels.numel()

def learning_rate(step):
    if step <= 8:
        return PEAK_LR * (0.25 + 0.75 * step / 8)
    if step <= 24:
        return PEAK_LR
    if step <= 64:
        progress = (step - 24) / 40
        return 0.0012 + (PEAK_LR - 0.0012) * (1 + math.cos(math.pi * progress)) / 2
    progress = min((step - 64) / 336, 1.0)
    return 0.00045 + 0.00075 * (1 + math.cos(math.pi * progress)) / 2

def main():
    start = time.monotonic()
    torch.manual_seed(0)
    amp = torch.cuda.is_available()
    device = torch.device("cuda" if amp else "cpu")
    dtype = torch.bfloat16 if amp else torch.float32
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    targets = torch.tensor(full.targets)
    train_images = torch.from_numpy(full.data[train.indices]).to(device)
    train_labels = targets[train.indices].to(device)
    val_images = normalize(torch.from_numpy(full.data[val.indices]).to(device), dtype)
    val_labels = targets[val.indices].to(device)
    axis = torch.arange(32, device=device)
    views = validation_views(val_images, axis)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    evaluation_model = deepcopy(model)
    for layer in evaluation_model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.momentum = 0.85
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=PEAK_LR,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=amp,
    )

    steps = 0
    next_check = 30
    best_acc = 0.0
    val_acc = 0.0
    stop = False
    calibration = None
    for epoch in range(EPOCHS):
        order = stratified_order(train_labels)
        for batch, ids in enumerate(order.split(BATCH_SIZE)):
            images = train_images[ids]
            if steps == 0:
                model.initialize_whitening(normalize(images, torch.float32))
            images = normalize(augment(images, axis), dtype)
            optimizer.param_groups[0]["lr"] = learning_rate(steps + 1)
            optimizer.zero_grad(set_to_none=True)
            labels = train_labels[ids]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, pooled = model(images, return_features=True)
                loss = F.cross_entropy(logits, labels)
            embedding_loss = contrastive_loss(pooled, labels)
            objective = loss + 0.15 * embedding_loss
            objective.backward()
            optimizer.step()
            steps += 1

            out_of_time = time.monotonic() - start >= 277
            final_batch = epoch == EPOCHS - 1 and (batch + 1) * BATCH_SIZE >= len(train)
            early_check = CALIBRATE_FROM <= steps <= CALIBRATE_THROUGH
            if early_check or steps >= next_check or out_of_time or final_batch:
                if early_check and calibration is None:
                    calibration = normalize(train_images[order[:CALIBRATION_SIZE]], dtype)
                    calibration[::2] = calibration[::2].flip((-1,))
                evaluation_model.load_state_dict(model.state_dict())
                val_acc = accuracy(
                    evaluation_model,
                    views if early_check else views[:2],
                    val_labels,
                    amp,
                    calibration if early_check else None,
                )
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                stop = val_acc >= 0.50 or time.monotonic() - start >= 277
                if stop:
                    break
                best_acc = max(best_acc, val_acc)
                if best_acc >= 0.485 and steps < 360:
                    next_check = steps + 1
                elif best_acc >= 0.455:
                    next_check = steps + 3
                else:
                    next_check = steps + 5
        if stop:
            break

    reached = steps if val_acc >= 0.50 else None
    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()