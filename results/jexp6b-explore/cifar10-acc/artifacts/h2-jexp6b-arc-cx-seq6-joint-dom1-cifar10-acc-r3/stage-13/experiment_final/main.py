import copy

import torch
import torch.nn.functional as F
from torch.utils.data import random_split
from torchvision.datasets import CIFAR10

from model import CNN

DATA_ROOT = "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 25
VAL_BATCH_SIZE = 250
PEAK_LR = 0.0017
WEIGHT_DECAY = 0.011
EMA_MIN_WEIGHT = 0.01
EMA_WARMUP = 36.0
PADDING = 4
VAL_SHIFT = 2

def load_split(dataset, subset, device):
    images = torch.from_numpy(dataset.data[subset.indices]).to(
        device=device, dtype=torch.float32
    )
    labels = torch.as_tensor(dataset.targets, dtype=torch.long)[subset.indices]
    return images.div_(255), labels.to(device)

@torch.no_grad()
def whitening_filters(train_images):
    images = train_images[:1024].permute(0, 3, 1, 2).contiguous()
    patches = F.unfold(images, kernel_size=2, stride=2)
    patches = patches.transpose(1, 2).reshape(-1, 12)
    patches = patches - patches.mean(dim=0)
    covariance = (patches.T @ patches) / (patches.shape[0] - 1)
    values, vectors = torch.linalg.eigh(covariance)
    scales = values.clamp_min(0).add(0.005).rsqrt()
    filters = (vectors.T * scales[:, None]).reshape(12, 3, 2, 2)
    return torch.cat((filters, -filters))

def augment(padded_images, indices, coordinates, color_generator):
    device = padded_images.device
    shape = (indices.numel(), 1, 1)
    offset_y, offset_x = torch.randint(2 * PADDING + 1, (2, *shape), device=device)
    rows = coordinates.view(1, 32, 1)
    cols = coordinates.view(1, 1, 32)
    flip = torch.rand(shape, device=device) < 0.5
    crops = padded_images[
        indices[:, None, None],
        rows + offset_y,
        torch.where(flip, 31 - cols, cols) + offset_x,
    ]

    jitter = torch.rand((*shape, 5), device=device, generator=color_generator)
    jitter = jitter.mul_(2).sub_(1)
    contrast = 1.0 + 0.12 * jitter[..., :1]
    brightness = 0.18 * jitter[..., 1:2]
    color = jitter[..., 2:]
    color = 0.09 * (color - color.mean(dim=-1, keepdim=True))
    crops.mul_(contrast.to(crops.dtype))
    crops.add_((brightness + color).to(crops.dtype))

    center_y, center_x = torch.randint(32, (2, *shape), device=device)
    erase = torch.rand(shape, device=device) < 0.5
    square = ((rows - center_y).abs() < 4) & ((cols - center_x).abs() < 4)
    crops.masked_fill_((erase & square).unsqueeze(-1), 0)
    return crops.permute(0, 3, 1, 2)

def paired_logits(model, batch):
    return model(batch).float() + model(batch.flip((-1,))).float()

@torch.inference_mode()
def validation_accuracy(model, images, labels, use_cuda):
    model.train(False)
    center_correct = torch.zeros((), dtype=torch.long, device=labels.device)
    total_correct = torch.zeros_like(center_correct)
    shift = VAL_SHIFT
    offsets = ((0, shift), (2 * shift, shift), (shift, 0), (shift, 2 * shift))

    for batch, targets in zip(images.split(VAL_BATCH_SIZE), labels.split(VAL_BATCH_SIZE)):
        batch = batch.permute(0, 3, 1, 2)
        padded = F.pad(batch, (shift,) * 4, mode="reflect")
        height, width = batch.shape[-2:]
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            center_logits = paired_logits(model, batch)
            logits = 2.0 * center_logits
            for top, left in offsets:
                view = padded[:, :, top:top + height, left:left + width]
                view = view.contiguous(memory_format=torch.channels_last)
                logits.add_(paired_logits(model, view))

        center_correct.add_((center_logits.argmax(dim=1) == targets).sum())
        total_correct.add_((logits.argmax(dim=1) == targets).sum())

    return center_correct.item() / labels.numel(), total_correct.item() / labels.numel()

def main():
    torch.manual_seed(0)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.backends.cudnn.benchmark = use_cuda

    full = CIFAR10(root=DATA_ROOT, train=True, download=False)
    train, val, unused = random_split(
        full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0)
    )
    train_images, train_labels = load_split(full, train, device)
    val_images, val_labels = load_split(full, val, device)
    del full, train, val, unused

    mean = train_images.mean(dim=(0, 1, 2))
    std = train_images.std(dim=(0, 1, 2)).clamp_min_(1e-6)
    train_images.sub_(mean).div_(std)
    val_images.sub_(mean).div_(std)
    filters = whitening_filters(train_images)
    model = CNN(filters).to(device=device, memory_format=torch.channels_last)

    image_dtype = torch.float16 if use_cuda else torch.float32
    padded_images = F.pad(
        train_images.permute(0, 3, 1, 2),
        (PADDING,) * 4,
        mode="reflect",
    ).permute(0, 2, 3, 1).to(dtype=image_dtype).contiguous()
    val_images = val_images.to(dtype=image_dtype)
    del train_images
    coordinates = torch.arange(32, device=device)
    color_generator = torch.Generator(device=device).manual_seed(1)

    averaged = copy.deepcopy(model).requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in parameters if p.ndim > 1], "weight_decay": WEIGHT_DECAY},
            {"params": [p for p in parameters if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        fused=use_cuda,
    )
    batches_per_epoch = (train_labels.numel() + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=PEAK_LR,
        total_steps=EPOCHS * batches_per_epoch,
        pct_start=0.12,
        cycle_momentum=False,
        div_factor=10,
        final_div_factor=20,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    averaged_state = []
    current_state = []
    for target, source in zip(averaged.parameters(), model.parameters()):
        if source.requires_grad:
            averaged_state.append(target)
            current_state.append(source.detach())
    for target, source in zip(averaged.buffers(), model.buffers()):
        if source.is_floating_point():
            averaged_state.append(target)
            current_state.append(source)

    step = 0
    for epoch in range(EPOCHS):
        order = torch.randperm(train_labels.numel(), device=device)
        loss_sum = torch.zeros((), device=device)
        for indices in order.split(BATCH_SIZE):
            inputs = augment(padded_images, indices, coordinates, color_generator)
            labels = train_labels[indices]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                loss = F.cross_entropy(model(inputs), labels, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1
            with torch.no_grad():
                weight = max(EMA_MIN_WEIGHT, EMA_WARMUP / (step + EMA_WARMUP))
                torch._foreach_lerp_(averaged_state, current_state, weight)
                loss_sum.add_(loss.detach() * indices.numel())

        mean_loss = loss_sum.item() / train_labels.numel()
        print(f"epoch {epoch + 1} train_loss {mean_loss:.4f}")

    center_accuracy, val_acc = validation_accuracy(
        averaged, val_images, val_labels, use_cuda
    )
    print(f"center_and_flip_accuracy: {center_accuracy:.4f}")
    print(f"val_acc: {val_acc:.4f}")

if __name__ == "__main__":
    main()