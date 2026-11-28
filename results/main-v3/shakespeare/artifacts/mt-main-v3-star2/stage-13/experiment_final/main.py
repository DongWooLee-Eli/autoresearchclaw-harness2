import os
import time

import torch

from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
learning_rate = 3e-4
torch.manual_seed(1337)

path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
# The corpus is ASCII, so byte offsets equal character offsets.
size = os.path.getsize(path)
n, n_val = int(0.9 * size), int(0.95 * size)
with open(path, "rb") as f:
    text = f.read(n_val).decode("ascii")

chars = sorted(set(text))
assert len(chars) == 65
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
train_data, val_data = data[:n], data[n:n_val]

def get_batch():
    ix = torch.randint(len(train_data) - block_size, (batch_size,))
    x = torch.stack([train_data[i : i + block_size] for i in ix])
    y = torch.stack([train_data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def val_loss():
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[: m * block_size].view(m, block_size)
    y = val_data[1 : m * block_size + 1].view(m, block_size)
    losses = [
        model(x[i : i + batch_size].to(device), y[i : i + batch_size].to(device))[1].item()
        * len(x[i : i + batch_size])
        for i in range(0, m, batch_size)
    ]
    model.train()
    return sum(losses) / m

model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
t0, step = time.time(), 0
while time.time() - t0 < TIME_BUDGET:
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    step += 1
    if step % 500 == 0:
        print(f"step {step} {time.time() - t0:.0f}s train_loss {loss.item():.4f}")

print(f"val_loss: {val_loss():.4f}")