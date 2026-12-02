"""Train on the fixed CIFAR-10 split and stop at 50% validation accuracy."""

import json
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 64

def load_subset(full, subset, device):
    images = torch.from_numpy(full.data[subset.indices]).to(device)
    images = images.permute(0, 3, 1, 2).float().mul_(1 / 63.75).sub_(2)
    labels = torch.tensor(full.targets, dtype=torch.long)[subset.indices].to(device)
    return images, labels

def validation_views(images):
    padded = F.pad(images, (2, 2, 2, 2), mode="reflect")
    height, width = images.shape[-2:]
    return tuple(
        view.contiguous(memory_format=torch.channels_last)
        for view in (
            images,
            images.flip(-1),
            padded[..., :height, :width],
            padded[..., 4:4 + height, 4:4 + width].flip(-1),
        )
    )

def stratified_order(class_indices):
    """Shuffle within classes and spread each class evenly across the epoch."""
    shuffled = []
    positions = []
    for indices in class_indices:
        count = indices.numel()
        if count == 0:
            continue
        device = indices.device
        shuffled.append(indices[torch.randperm(count, device=device)])
        phase = torch.rand((), device=device)
        positions.append((torch.arange(count, device=device) + phase) / count)
    return torch.cat(shuffled)[torch.cat(positions).argsort()]

@torch.no_grad()
def update_kernels(kernels, velocities, rate):
    """Apply Nesterov momentum with a polar-factor approximation to each kernel."""
    for kernel, velocity in zip(kernels, velocities):
        gradient = kernel.grad
        velocity.lerp_(gradient, 0.15)
        update = gradient.lerp(velocity, 0.85).flatten(1)
        gram = update @ update.T
        bound = gram.abs().sum(dim=1).amax().clamp_min(1e-12).sqrt()
        update = update / bound
        if kernel.is_cuda:
            update = update.to(torch.bfloat16)
        for _ in range(7):
            update = 1.5 * update - 0.5 * ((update @ update.T) @ update)
        update = update.float()
        # A row-orthogonal update has squared Frobenius norm equal to its row count.
        # Cap the correction so weak or low-rank directions cannot inflate the step.
        correction = (update.shape[0] / update.square().sum().clamp_min(1e-12)).sqrt()
        update.mul_(correction.clamp_max(1.25))
        kernel.mul_(1 - 0.02 * rate)
        kernel.add_(update.reshape_as(kernel), alpha=-rate)
        kernel.grad = None

@torch.inference_mode()
def accuracy(model, views, labels, use_cuda):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=labels.device)
    with torch.autocast(device_type=labels.device.type, dtype=torch.bfloat16, enabled=use_cuda):
        for offset in range(0, labels.numel(), 512):
            batch = slice(offset, offset + 512)
            logits = sum(model(view[batch]).float() for view in views)
            correct += (logits.argmax(dim=1) == labels[batch]).sum()
    model.train()
    return correct.item() / labels.numel()

@torch.no_grad()
def precondition_classifier(classifier, features, logits, labels):
    """Damp correlated example gradients with a regularized batch Gram solve."""
    features = features.float()
    residuals = logits.float().softmax(dim=1)
    residuals.scatter_add_(1, labels[:, None], -torch.ones_like(residuals[:, :1]))
    gram = features @ features.T
    ridge = (0.25 * gram.diagonal().mean()).clamp_min(1e-6)
    gram = gram / ridge
    gram.diagonal().add_(1)
    adjusted = torch.linalg.solve_ex(gram, residuals).result
    classifier.weight.grad.copy_(adjusted.T @ features / labels.numel())

def main():
    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_subset(full, train, device)
    class_indices = tuple(
        (train_labels == label).nonzero(as_tuple=True)[0] for label in range(10)
    )
    val_images, val_labels = load_subset(full, val, device)
    views = validation_views(val_images)

    model = CNN().to(device=device, memory_format=torch.channels_last)
    model.initialize_whitening(train_images[:1024])
    kernels = [p for p in model.parameters() if p.requires_grad and p.ndim == 4]
    velocities = [torch.zeros_like(p) for p in kernels]
    parameters = [p for p in model.parameters() if p.requires_grad and p.ndim != 4]
    optimizer = torch.optim.AdamW(
        parameters, lr=0.003, betas=(0.9, 0.99), weight_decay=0.02, fused=use_cuda
    )

    steps = 0
    reached = None
    val_acc = 0.0
    next_validation = 12
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_SIZE)
    for _ in range(EPOCHS):
        order = stratified_order(class_indices)
        for indices in order.split(BATCH_SIZE):
            x = train_images[indices]
            flip = torch.rand((len(indices), 1, 1, 1), device=device) < 0.5
            x = torch.where(flip, x.flip(-1), x).contiguous(memory_format=torch.channels_last)

            steps += 1
            progress = max(0, steps - 100) / (total_steps - 100)
            decay = 0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2
            multiplier = min(1, steps / 5) * decay
            early_progress = min(1, max(0, steps - 10) / 22)
            kernel_rate = 0.048 + 0.042 * (1 + math.cos(math.pi * early_progress)) / 2
            optimizer.param_groups[0]["lr"] = 0.003 * multiplier
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_cuda):
                features = model.encode(x)
                logits = model.classifier(features)
                labels = train_labels[indices]
                loss = F.cross_entropy(logits, labels)
            loss.backward()
            precondition_classifier(model.classifier, features, logits, labels)
            update_kernels(kernels, velocities, kernel_rate * multiplier)
            optimizer.step()

            if steps == next_validation or steps == total_steps:
                val_acc = accuracy(model, views, val_labels, use_cuda)
                print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
                if val_acc >= 0.50:
                    reached = steps
                    break
                if steps < 18 and val_acc < 0.41:
                    interval = 2
                elif steps < 75:
                    interval = 1
                elif steps < 150:
                    interval = 5
                else:
                    interval = 12
                next_validation = steps + interval
        if reached is not None:
            break

    print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
    print(f"val_acc: {val_acc:.4f}")
    print(f"steps: {reached if reached is not None else 10**9}")

if __name__ == "__main__":
    main()