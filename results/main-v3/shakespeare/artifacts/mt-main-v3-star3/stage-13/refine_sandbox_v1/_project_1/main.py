import math
import time

import torch

from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Fixed Tiny Shakespeare character vocabulary, in sorted order.
chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
stoi = {c: i for i, c in enumerate(chars)}
path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"

# The corpus is ASCII, so byte offsets equal character offsets.
with open(path, "rb") as f:
    f.seek(0, 2)
    size = f.tell()
    n, n_val = int(0.9 * size), int(0.95 * size)
    f.seek(0)
    text = f.read(n_val).decode("utf-8")

train_data = torch.tensor(
    [stoi[c] for c in text[:n]], dtype=torch.long, device=device
)
val_data = torch.tensor(
    [stoi[c] for c in text[n:n_val]], dtype=torch.long, device=device
)
del text
positions = torch.arange(block_size, device=device)

def get_batch():
    ix = torch.randint(len(train_data) - block_size, (batch_size,), device=device)
    offsets = ix[:, None] + positions
    return train_data[offsets], train_data[offsets + 1]

@torch.no_grad()
def val_loss():
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[:m * block_size].view(m, block_size)
    y = val_data[1:m * block_size + 1].view(m, block_size)
    total = 0.0
    for i in range(0, m, batch_size):
        with torch.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"
        ):
            _, loss = model(x[i:i + batch_size], y[i:i + batch_size])
        total += loss.item() * len(x[i:i + batch_size])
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

    warmup = min(1.0, (step + 1) / 100)
    progress = min(1.0, elapsed / TIME_BUDGET)
    lr = 6e-4 * warmup * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
    )
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(
        device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"
    ):
        _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step += 1

print(f"val_loss: {val_loss():.4f}")