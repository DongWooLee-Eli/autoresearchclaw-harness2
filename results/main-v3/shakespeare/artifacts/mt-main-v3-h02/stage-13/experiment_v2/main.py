import math
import time

import torch

from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
torch.manual_seed(1337)

if device == "cuda":
    torch.cuda.manual_seed_all(1337)
    torch.set_float32_matmul_precision("high")

# Tiny Shakespeare is ASCII, so byte offsets equal character offsets.
# Read only the first 95% of the file.
path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
with open(path, "rb") as f:
    f.seek(0, 2)
    length = f.tell()
    n = int(0.9 * length)
    n_val = int(0.95 * length)
    f.seek(0)
    raw = f.read(n_val)

text = raw.decode("ascii")
chars = sorted(set(text))
assert len(chars) == 65
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
train_data = data[:n]
val_data = data[n:n_val]
del raw, text, data

def get_batch():
    starts = torch.randint(
        len(train_data) - block_size, (batch_size,), device=device
    )
    offsets = torch.arange(block_size + 1, device=device)
    chunks = train_data[starts[:, None] + offsets]
    return chunks[:, :-1], chunks[:, 1:]

model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=3e-4, weight_decay=0.01,
    fused=(device == "cuda")
)

@torch.no_grad()
def val_loss():
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[:m * block_size].view(m, block_size)
    y = val_data[1:m * block_size + 1].view(m, block_size)
    total = 0.0
    for i in range(0, m, batch_size):
        _, loss = model(x[i:i + batch_size], y[i:i + batch_size])
        total += loss.item() * len(x[i:i + batch_size])
    model.train()
    return total / m

t0 = time.monotonic()
step = 0
while time.monotonic() - t0 < TIME_BUDGET:
    elapsed = time.monotonic() - t0
    # Keep the baseline learning rate through most of training, then decay.
    if elapsed < 240:
        lr = 3e-4
    else:
        progress = min((elapsed - 240) / 60, 1.0)
        lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(xb, yb)
    loss.backward()
    optimizer.step()
    step += 1

    # Synchronize periodically so elapsed wall time reflects GPU work.
    if step % 20 == 0 and device == "cuda":
        torch.cuda.synchronize()

final_val_loss = val_loss()
print(f"val_loss: {final_val_loss:.4f}")