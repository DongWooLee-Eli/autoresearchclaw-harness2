import math
import time

import torch

from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
torch.manual_seed(1337)

if device == "cuda":
    torch.cuda.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# Tiny Shakespeare is ASCII, so byte and character offsets coincide.
# Read only the training and validation portions.
path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
with open(path, "rb") as f:
    f.seek(0, 2)
    length = f.tell()
    n = int(0.9 * length)
    n_val = int(0.95 * length)
    f.seek(0)
    text = f.read(n_val).decode("ascii")

chars = sorted(set(text[:n]))
if len(chars) != 65 or not set(text[n:]).issubset(chars):
    raise ValueError("Unexpected Tiny Shakespeare vocabulary")
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
train_data = data[:n]
val_data = data[n:n_val]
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
    lr=3e-4,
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

    if elapsed < 5:
        lr = 3e-4 * (0.1 + 0.9 * elapsed / 5)
    elif elapsed < 210:
        lr = 3e-4
    else:
        progress = min((elapsed - 210) / 90, 1.0)
        lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (
            1 + math.cos(math.pi * progress)
        )
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if device == "cuda":
        torch.cuda.synchronize()
    step += 1
    if step % 500 == 0:
        print(
            f"step {step} {time.monotonic() - t0:.0f}s "
            f"train_loss {loss.item():.4f}"
        )

final_val_loss = val_loss()
print(f"val_loss: {final_val_loss:.4f}")