import math
import time

import torch

from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
learning_rate = 3e-4
torch.manual_seed(1337)

chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
stoi = {ch: i for i, ch in enumerate(chars)}

# Tiny Shakespeare is ASCII, so byte offsets match character offsets.
with open(
    "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt", "rb"
) as f:
    f.seek(0, 2)
    size = f.tell()
    n, n_val = int(0.9 * size), int(0.95 * size)
    f.seek(0)
    text = f.read(n_val).decode("ascii")

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
train_data, val_data = data[:n], data[n:n_val]

def get_batch():
    ix = torch.randint(len(train_data) - block_size, (batch_size,))
    offsets = ix[:, None] + torch.arange(block_size)
    return train_data[offsets].to(device), train_data[offsets + 1].to(device)

@torch.no_grad()
def val_loss():
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[:m * block_size].view(m, block_size)
    y = val_data[1:m * block_size + 1].view(m, block_size)
    losses = [
        model(x[i:i + batch_size].to(device), y[i:i + batch_size].to(device))[1].item()
        * len(x[i:i + batch_size])
        for i in range(0, m, batch_size)
    ]
    model.train()
    return sum(losses) / m

model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
t0, step = time.time(), 0

while time.time() - t0 < TIME_BUDGET:
    progress = min(1.0, max(0.0, (time.time() - t0 - 180.0) / 120.0))
    lr = learning_rate * (
        0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    )
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    step += 1
    if step % 500 == 0:
        print(f"step {step} {time.time() - t0:.0f}s train_loss {loss.item():.4f}")

print(f"val_loss: {val_loss():.4f}")