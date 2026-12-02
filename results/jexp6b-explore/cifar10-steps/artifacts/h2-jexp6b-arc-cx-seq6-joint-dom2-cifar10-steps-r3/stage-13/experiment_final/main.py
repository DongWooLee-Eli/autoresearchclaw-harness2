"""Train once on the fixed CIFAR-10 split and report the first crossing."""
import json
import math
from time import monotonic

import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import random_split

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
BATCH_SIZE = 64
EPOCHS = 10
FAILURE_SCORE = 10**9

def load_subset(dataset, indices, device):
    indices = torch.tensor(indices, dtype=torch.long)
    images = torch.from_numpy(dataset.data)[indices].to(device)
    labels = torch.tensor(dataset.targets, dtype=torch.long)[indices].to(device)
    return images, labels

def normalize(images):
    return images.permute(0, 3, 1, 2).to(torch.float32).mul_(2.0 / 255).sub_(1)

@torch.no_grad()
def fit_whitening(images):
    scatter = torch.zeros(12, 12, device=images.device)
    total = torch.zeros(12, device=images.device)
    count = 0
    for batch in images.split(256):
        patches = F.unfold(normalize(batch), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        scatter.addmm_(patches.T, patches)
        total += patches.sum(dim=0)
        count += patches.shape[0]
    mean = total / count
    covariance = scatter / count - torch.outer(mean, mean)
    values, vectors = torch.linalg.eigh(covariance)
    filters = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
    return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

def augment(padded, indices, pixels):
    device = padded.device
    dy, dx = torch.randint(0, 5, (2, len(indices), 1, 1), device=device)
    flip = torch.rand(len(indices), 1, 1, device=device) < 0.5
    rows = pixels[None, :, None] + dy
    cols = torch.where(flip, 31 - pixels, pixels) + dx
    return padded[indices[:, None, None], rows, cols]

@torch.inference_mode()
def accuracy(model, images, labels, use_amp):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=use_amp):
        for x, y in zip(images.split(512), labels.split(512)):
            # Average over nearby pooling alignments and horizontal flips.
            padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
            upper_left = padded[:, :, :32, :32].contiguous(memory_format=torch.channels_last)
            lower_right = padded[:, :, 2:, 2:].contiguous(memory_format=torch.channels_last)
            logits = 2 * (model(x).float() + model(x.flip((-1,))).float())
            for view in (upper_left, lower_right):
                logits += model(view).float() + model(view.flip((-1,))).float()
            correct += (logits.argmax(dim=1) == y).sum()
    model.train()
    return correct.item() / len(labels)

def learning_rate(step, max_steps):
    peak = 0.003
    if step <= 16:
        return peak * (0.2 + 0.8 * step / 16)
    first_epoch_end = math.ceil(5000 / BATCH_SIZE)
    first_epoch_lr = 0.0012
    final_lr = 0.00024
    # Cool the initial updates during the first pass over the subset.
    if step <= first_epoch_end:
        progress = (step - 16) / (first_epoch_end - 16)
        return first_epoch_lr + (peak - first_epoch_lr) * (1 + math.cos(math.pi * progress)) / 2
    progress = (step - first_epoch_end) / (max_steps - first_epoch_end)
    return final_lr + (first_epoch_lr - final_lr) * (1 + math.cos(math.pi * progress)) / 2

def main():
    start = monotonic()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train.indices, device)
    val_images, val_labels = load_subset(full, val.indices, device)

    model = CNN(fit_whitening(train_images)).to(device, memory_format=torch.channels_last)
    val_images = normalize(val_images).contiguous(memory_format=torch.channels_last)
    padded = F.pad(train_images.permute(0, 3, 1, 2), (2, 2, 2, 2), mode="reflect")
    padded = padded.permute(0, 2, 3, 1).contiguous()
    pixels = torch.arange(32, device=device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.01, fused=device.type == "cuda"
    )
    max_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    steps = 0
    next_check = 5
    val_acc = 0.0
    score = FAILURE_SCORE
    finished = False
    for _ in range(EPOCHS):
        order = torch.randperm(len(train), device=device)
        for indices in order.split(BATCH_SIZE):
            x = normalize(augment(padded, indices, pixels))
            y = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(steps + 1, max_steps)
            optimizer.step()
            steps += 1

            # Reserve time for a final full validation pass.
            time_limit = monotonic() - start >= 280
            if steps >= next_check or steps == max_steps or time_limit:
                val_acc = accuracy(model, val_images, val_labels, use_amp)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    score = steps
                    finished = True
                    break
                if time_limit or monotonic() - start >= 280:
                    finished = True
                    break
                next_check = steps + (1 if steps >= 45 else 5)
        if finished:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": score}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {score}")

if __name__ == "__main__":
    main()