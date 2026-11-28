import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

from model import CNN

EPOCHS = 10
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(0)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True

x, y = torch.load(
    "@AGI_ROOT@/agi-harness2/eurosat/data/eurosat32.pt",
    map_location="cpu",
)
train, val, _, _ = random_split(
    TensorDataset(x.float() / 255, y),
    [5000, 10000, 10000, 2000],
    generator=torch.Generator().manual_seed(0),
)
del x, y

train_loader = DataLoader(
    train,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=DEVICE.type == "cuda",
)
val_loader = DataLoader(
    val,
    batch_size=256,
    shuffle=False,
    num_workers=2,
    pin_memory=DEVICE.type == "cuda",
)

model = CNN().to(DEVICE)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.001, weight_decay=0.01
)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.001,
    epochs=EPOCHS,
    steps_per_epoch=len(train_loader),
    pct_start=0.15,
    div_factor=10,
    final_div_factor=100,
)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

def augment(images):
    rotations = torch.randint(4, (images.size(0),), device=images.device)
    flips = torch.rand(images.size(0), device=images.device) < 0.5
    output = torch.empty_like(images)
    for k in range(4):
        mask = rotations == k
        output[mask] = torch.rot90(images[mask], k, (-2, -1))
    return torch.where(flips[:, None, None, None], output.flip(-1), output)

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        images = augment(images.to(DEVICE, non_blocking=True))
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=DEVICE.type, enabled=DEVICE.type == "cuda"
        ):
            logits = model(images)
            loss = F.cross_entropy(logits, labels, label_smoothing=0.05)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item() * labels.size(0)

    print(f"epoch {epoch + 1} train_loss {total_loss / len(train):.4f}")

model.eval()
correct = 0
with torch.inference_mode():
    for images, labels in val_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        with torch.autocast(
            device_type=DEVICE.type, enabled=DEVICE.type == "cuda"
        ):
            logits = None
            for k in range(4):
                rotated = torch.rot90(images, k, (-2, -1))
                for transformed in (rotated, rotated.flip(-1)):
                    prediction = model(transformed).float()
                    logits = prediction if logits is None else logits + prediction
        correct += (logits.argmax(dim=1) == labels).sum().item()

val_acc = correct / len(val)
print(f"val_acc: {val_acc:.4f}")