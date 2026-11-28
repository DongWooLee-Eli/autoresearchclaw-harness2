"""Train a character-level language model on Tiny Shakespeare."""

import math
import os
import time
from contextlib import nullcontext

import torch

from model import GPTLanguageModel, block_size, device, vocab_size

TIME_BUDGET = 300
BATCH_SIZE = 64
MAX_LR = 6e-4
MIN_LR = 6e-5
WARMUP_SECONDS = 5.0

torch.manual_seed(1337)
if device == "cuda":
    torch.cuda.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# Tiny Shakespeare is ASCII. Read only the first 95% of the file;
# the final 5% is reserved for testing and is never loaded.
path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
file_size = os.path.getsize(path)
train_end = int(0.90 * file_size)
val_end = int(0.95 * file_size)
with open(path, "rb") as f:
    text = f.read(val_end).decode("ascii")

# The original sorted Tiny Shakespeare character vocabulary.
chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
assert len(chars) == vocab_size
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long, device=device)
train_data = data[:train_end]
val_data = data[train_end:val_end]
del data, text

offsets = torch.arange(block_size, device=device)

def get_batch():
    starts = torch.randint(
        0, len(train_data) - block_size, (BATCH_SIZE, 1), device=device
    )
    indices = starts + offsets
    return train_data[indices], train_data[indices + 1]

def autocast_context():
    if device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()

@torch.no_grad()
def val_loss():
    """Mean cross-entropy over non-overlapping validation windows."""
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[: m * block_size].view(m, block_size)
    y = val_data[1 : m * block_size + 1].view(m, block_size)
    total = 0.0
    for i in range(0, m, BATCH_SIZE):
        with autocast_context():
            _, loss = model(x[i : i + BATCH_SIZE], y[i : i + BATCH_SIZE])
        total += loss.item() * len(x[i : i + BATCH_SIZE])
    model.train()
    return total / m

model = GPTLanguageModel().to(device)
decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
optimizer = torch.optim.AdamW(
    [
        {"params": decay, "weight_decay": 0.1},
        {"params": no_decay, "weight_decay": 0.0},
    ],
    lr=MAX_LR,
    betas=(0.9, 0.95),
    fused=(device == "cuda"),
)

t0 = time.monotonic()
step = 0
while True:
    elapsed = time.monotonic() - t0
    if elapsed >= TIME_BUDGET:
        break

    if elapsed < WARMUP_SECONDS:
        lr = MAX_LR * max(0.05, elapsed / WARMUP_SECONDS)
    else:
        progress = min(
            1.0, (elapsed - WARMUP_SECONDS) / (TIME_BUDGET - WARMUP_SECONDS)
        )
        lr = MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (
            1.0 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    with autocast_context():
        _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step += 1

    if step % 500 == 0:
        print(
            f"step {step} {time.monotonic() - t0:.0f}s "
            f"train_loss {loss.item():.4f}",
            flush=True,
        )

final_val_loss = val_loss()
print(f"val_loss: {final_val_loss:.4f}")