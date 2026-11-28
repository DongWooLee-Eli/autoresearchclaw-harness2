import math
import time

import torch

from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
max_lr = 6e-4
min_lr = 6e-5

torch.manual_seed(1337)
if device == "cuda":
    torch.cuda.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# Tiny Shakespeare is ASCII, so its byte offsets and character offsets match.
# Read only the training and validation portions.
path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
with open(path, "rb") as f:
    f.seek(0, 2)
    length = f.tell()
    train_end = int(0.90 * length)
    val_end = int(0.95 * length)
    f.seek(0)
    text = f.read(val_end).decode("ascii")

# The training portion contains all 65 characters of the original vocabulary.
chars = sorted(set(text[:train_end]))
if len(chars) != 65 or not set(text[train_end:]).issubset(chars):
    raise ValueError("The training vocabulary does not match Tiny Shakespeare.")
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
train_data = data[:train_end]
val_data = data[train_end:val_end]
offsets = torch.arange(block_size, device=device)

def get_batch():
    starts = torch.randint(
        len(train_data) - block_size, (batch_size, 1), device=device
    )
    indices = starts + offsets
    return train_data[indices], train_data[indices + 1]

@torch.no_grad()
def val_loss():
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[: m * block_size].view(m, block_size)
    y = val_data[1 : m * block_size + 1].view(m, block_size)
    total = 0.0
    for i in range(0, m, batch_size):
        with torch.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")
        ):
            _, loss = model(x[i : i + batch_size], y[i : i + batch_size])
        total += loss.item() * len(x[i : i + batch_size])
    model.train()
    return total / m

model = GPTLanguageModel().to(device)
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW(
    [
        {"params": decay, "weight_decay": 0.1},
        {"params": no_decay, "weight_decay": 0.0},
    ],
    lr=max_lr,
    betas=(0.9, 0.95),
    fused=(device == "cuda"),
)

if device == "cuda":
    torch.cuda.synchronize()
t0 = time.monotonic()
step = 0
while True:
    elapsed = time.monotonic() - t0
    if elapsed >= TIME_BUDGET:
        break
    warmup = min(1.0, (elapsed + 0.1) / 5.0)
    progress = min(elapsed / TIME_BUDGET, 1.0)
    lr = warmup * (
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    )
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")
    ):
        _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step += 1

if device == "cuda":
    torch.cuda.synchronize()
score = val_loss()
print(f"val_loss: {score:.4f}")