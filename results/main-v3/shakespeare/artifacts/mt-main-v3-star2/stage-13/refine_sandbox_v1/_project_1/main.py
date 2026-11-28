import math
import os
import time
from contextlib import nullcontext

import torch
from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
torch.manual_seed(1337)
torch.set_float32_matmul_precision("high")

path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
# This corpus is ASCII, so byte offsets are also character offsets.
size = os.path.getsize(path)
n, n_val = int(0.9 * size), int(0.95 * size)
with open(path, "rb") as f:
    text = f.read(n_val).decode("ascii")

chars = sorted(set(text))
assert len(chars) == 65
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
train_data, val_data = data[:n], data[n:n_val]
offsets = torch.arange(block_size, device=device)

def get_batch():
    starts = torch.randint(
        len(train_data) - block_size, (batch_size, 1), device=device
    )
    indices = starts + offsets
    return train_data[indices], train_data[indices + 1]

def amp():
    if device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()

@torch.no_grad()
def val_loss():
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[: m * block_size].view(m, block_size)
    y = val_data[1 : m * block_size + 1].view(m, block_size)
    total = 0.0
    for i in range(0, m, batch_size):
        with amp():
            _, loss = model(x[i : i + batch_size], y[i : i + batch_size])
        total += loss.item() * len(x[i : i + batch_size])
    model.train()
    return total / m

model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=6e-4,
    betas=(0.9, 0.95),
    weight_decay=0.1,
    fused=(device == "cuda"),
)

t0 = time.monotonic()
step = 0
while True:
    elapsed = time.monotonic() - t0
    if elapsed >= TIME_BUDGET:
        break

    progress = min(elapsed / TIME_BUDGET, 1.0)
    warmup = min(1.0, (step + 1) / 100)
    lr = 6e-4 * warmup * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    )
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    with amp():
        _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step += 1

print(f"val_loss: {val_loss():.4f}")