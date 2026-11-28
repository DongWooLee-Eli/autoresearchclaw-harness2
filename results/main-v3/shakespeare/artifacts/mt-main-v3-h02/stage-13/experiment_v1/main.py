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

# Read only the training and validation portions. The file is UTF-8; reading
# characters rather than bytes preserves the original character-based split.
path = "@AGI_ROOT@/agi-harness2/shakespeare/data/input.txt"
with open(path, "r", encoding="utf-8") as f:
    # The corpus is ASCII, so its byte length is also its character length.
    f.seek(0, 2)
    length = f.tell()
    f.seek(0)
    text = f.read(int(0.95 * length))

n = int(0.9 * length)
n_val = int(0.95 * length)
assert len(text) == n_val and text.isascii()

# All 65 characters of the original Tiny Shakespeare vocabulary occur before
# the test split. Sorting preserves the original character-to-index mapping.
chars = sorted(set(text))
assert len(chars) == 65
stoi = {ch: i for i, ch in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
train_data, val_data = data[:n], data[n:n_val]
del data, text


def get_batch():
    starts = torch.randint(
        len(train_data) - block_size, (batch_size,), device=device
    )
    offsets = torch.arange(block_size + 1, device=device)
    chunks = train_data[starts[:, None] + offsets[None, :]]
    return chunks[:, :-1], chunks[:, 1:]


model = GPTLanguageModel().to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.1,
    fused=(device == "cuda"),
)
amp_enabled = device == "cuda"


@torch.no_grad()
def val_loss():
    model.eval()
    m = (len(val_data) - 1) // block_size
    x = val_data[:m * block_size].view(m, block_size)
    y = val_data[1:m * block_size + 1].view(m, block_size)
    total = 0.0
    for i in range(0, m, batch_size):
        with torch.autocast(device_type=device, dtype=torch.bfloat16,
                            enabled=amp_enabled):
            _, loss = model(x[i:i + batch_size], y[i:i + batch_size])
        total += loss.item() * len(x[i:i + batch_size])
    model.train()
    return total / m


t0 = time.monotonic()
step = 0
while True:
    elapsed = time.monotonic() - t0
    if elapsed >= TIME_BUDGET:
        break

    # Time-based warmup and cosine decay work without predicting step count.
    if elapsed < 10:
        lr = 8e-4 * (0.1 + 0.9 * elapsed / 10)
    else:
        progress = min((elapsed - 10) / (TIME_BUDGET - 10), 1.0)
        lr = 8e-5 + 0.5 * (8e-4 - 8e-5) * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.bfloat16,
                        enabled=amp_enabled):
        _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step += 1

final_val_loss = val_loss()
print(f"val_loss: {final_val_loss:.4f}")