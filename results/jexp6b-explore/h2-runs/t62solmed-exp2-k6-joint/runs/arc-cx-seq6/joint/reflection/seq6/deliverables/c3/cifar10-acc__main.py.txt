"""Train and evaluate a CIFAR-10 classifier on the fixed split."""
import math

import torch
import torch.nn.functional as F
import torchvision
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import random_split

from model import CNN

ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 16

def subset_tensors(dataset, subset, device):
    indices = torch.as_tensor(subset.indices)
    images = torch.from_numpy(dataset.data)[indices].to(device)
    labels = torch.as_tensor(dataset.targets)[indices].to(device)
    return images.permute(0, 3, 1, 2), labels

def augment(x, pixels):
    batch_size = x.size(0)
    device = x.device
    offsets = torch.randint(-4, 5, (batch_size, 2), device=device)
    flip = torch.rand(batch_size, device=device) < 0.5
    direction = 1.0 - 2.0 * flip.float()
    deform = (torch.rand(batch_size, device=device) < 0.5).float()
    angle = (torch.rand(batch_size, device=device) - 0.5) * 0.42 * deform
    scale = 1.0 + (torch.rand(batch_size, device=device) - 0.5) * 0.28 * deform
    cosine, sine = scale * angle.cos(), scale * angle.sin()
    theta = torch.stack(
        (direction * cosine, -sine, offsets[:, 0] / 16,
         direction * sine, cosine, offsets[:, 1] / 16),
        dim=1,
    ).reshape(batch_size, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)

    contrast = 0.85 + 0.30 * torch.rand(batch_size, 1, 1, 1, device=device)
    color_shift = 0.20 * (torch.rand(batch_size, 3, 1, 1, device=device) - 0.5)
    brightness = 0.30 * (torch.rand(batch_size, 1, 1, 1, device=device) - 0.5)
    x = x * contrast + color_shift + brightness

    centers = torch.randint(0, 32, (2, batch_size, 1), device=device)
    covered_rows = ((pixels - centers[0]) >= -4) & ((pixels - centers[0]) < 4)
    covered_cols = ((pixels - centers[1]) >= -4) & ((pixels - centers[1]) < 4)
    apply_cutout = torch.rand((batch_size, 1, 1), device=device) < 0.5
    mask = covered_rows[:, :, None] & covered_cols[:, None, :] & apply_cutout
    return x.masked_fill(mask[:, None], 0).contiguous(memory_format=torch.channels_last)

def patch_whitening(images):
    patches = F.unfold(images, kernel_size=2, stride=2)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    patches = patches - patches.mean(dim=0)
    covariance = patches.T @ patches / patches.size(0)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    scales = eigenvalues.clamp_min(0).add(0.005).rsqrt()
    filters = (eigenvectors * scales).T.reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters))

@torch.inference_mode()
def accuracy(model, images, labels, normalize, amp_enabled):
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=images.device)
    for x, y in zip(images.split(256), labels.split(256)):
        x = normalize(x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = 2.0 * (model(x).float() + model(x.flip(-1)).float())
            padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
            for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
                view = padded[:, :, row:row + 32, col:col + 32]
                view = view.contiguous(memory_format=torch.channels_last)
                logits += model(view).float() + model(view.flip(-1)).float()
        correct += (logits.argmax(dim=1) == y).sum()
    return correct.item() / labels.numel()

def lr_multiplier(step, total_steps):
    progress = min(step / (total_steps - 1), 1.0)
    if progress < 0.08:
        return 0.1 + 0.9 * progress / 0.08
    if progress < 0.28:
        return 1.0
    decay = (progress - 0.28) / 0.72
    return 0.02 + 0.49 * (1.0 + math.cos(math.pi * decay))

def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    full = torchvision.datasets.CIFAR10(root=ROOT, train=True, download=False)
    train, val, _ = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = subset_tensors(full, train, device)
    val_images, val_labels = subset_tensors(full, val, device)

    # Compute channel statistics exclusively from the training subset.
    train_float = train_images.float().div_(255)
    mean = train_float.mean(dim=(0, 2, 3), keepdim=True)
    std = train_float.std(dim=(0, 2, 3), keepdim=True)
    whitening = patch_whitening(train_float[:1024].sub_(mean).div_(std))
    del train_float

    def normalize(images):
        return images.float().div_(255).sub_(mean).div_(std).contiguous(
            memory_format=torch.channels_last
        )

    model = CNN(whitening).to(device=device, memory_format=torch.channels_last)
    averaged = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.00105,
        betas=(0.9, 0.99),
        weight_decay=0.02,
        fused=device.type == "cuda",
    )
    steps = (len(train) + BATCH_SIZE - 1) // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, EPOCHS * steps)
    )
    pixels = torch.arange(32, device=device)
    for epoch in range(EPOCHS):
        epoch_loss = torch.zeros((), device=device)
        order = torch.randperm(len(train), device=device)
        for indices in order.tensor_split(steps):
            x = augment(normalize(train_images[indices]), pixels)
            y = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            epoch_loss += loss.detach() * y.numel()
            loss.backward()
            optimizer.step()
            schedule.step()
            if epoch >= 2:
                averaged.update_parameters(model)
        print(f"epoch {epoch + 1} train_loss {epoch_loss.item() / len(train):.4f}", flush=True)

    val_acc = accuracy(averaged, val_images, val_labels, normalize, amp_enabled)
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()