import math
import time

import torch

from model import GPTLanguageModel, block_size, device

TIME_BUDGET = 300
batch_size = 64
learning_rate = 3e-4
torch.manual_seed(1337)

# The fixed dataset is ASCII, so byte offsets are also character offsets.
path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
with open(path, "rb") as f:
    f.seek(0, 2)
    size = f.tell()
    f.seek(0)
    text = f.read(int(0.95 * size)).decode("utf-8")

chars = sorted(set(text))
assert len(chars) == 65
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * size)
train_data, val_data = data[:n], data[n:]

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
        model(
            x[i : i + batch_size].to(device),
            y[i : i + batch_size].to(device),
        )[1].item()
        * len(x[i : i + batch_size])
        for i in range(0, m, batch_size)
    ]
    model.train()
    return sum(losses) / m

model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
t0 = time.monotonic()
step = 0

while True:
    elapsed = time.monotonic() - t0
    if elapsed >= TIME_BUDGET:
        break

    # Keep the baseline learning rate for the first two thirds of the run,
    # then gradually reduce it to refine the final model.
    progress = max(0.0, (elapsed - 200.0) / 100.0)
    lr_scale = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = learning_rate * lr_scale

    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    step += 1

final_val_loss = val_loss()
print(f"val_loss: {final_val_loss:.4f}")