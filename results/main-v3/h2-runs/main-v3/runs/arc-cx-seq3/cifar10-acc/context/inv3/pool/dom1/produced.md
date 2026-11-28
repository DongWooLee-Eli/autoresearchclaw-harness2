--- result.txt ---
best val_acc (maximize): 0.7894
starting code val_acc: 0.5301


--- main.py ---
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from model import CNN

DATA_ROOT = "@AGI_ROOT@/agi-harness2/cifar10/data"
EPOCHS = 10
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(0)
if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True

full = torchvision.datasets.CIFAR10(
    root=DATA_ROOT, train=True, download=False
)
train_subset, val_subset, _ = random_split(
    full, [5000, 10000, 35000],
    generator=torch.Generator().manual_seed(0),
)

mean = (0.4914, 0.4822, 0.4465)
std = (0.2470, 0.2435, 0.2616)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        image, label = self.subset[index]
        return self.transform(image), label

train_data = TransformedSubset(train_subset, train_transform)
val_data = TransformedSubset(val_subset, val_transform)
train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=2, pin_memory=DEVICE.type == "cuda",
)
val_loader = DataLoader(
    val_data, batch_size=256, shuffle=False,
    num_workers=2, pin_memory=DEVICE.type == "cuda",
)

model = CNN().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=0.0015, epochs=EPOCHS,
    steps_per_epoch=len(train_loader), pct_start=0.2,
)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for images, labels in train_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=DEVICE.type, enabled=DEVICE.type == "cuda"
        ):
            logits = model(images)
            loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
        scaler.scale(loss).backward()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
        total_loss += loss.item() * labels.size(0)
    print(f"epoch {epoch + 1} train_loss {total_loss / len(train_data):.4f}")

model.eval()
correct = 0
with torch.inference_mode():
    for images, labels in val_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        with torch.autocast(
            device_type=DEVICE.type, enabled=DEVICE.type == "cuda"
        ):
            logits = model(images) + model(images.flip(-1))
        correct += (logits.argmax(dim=1) == labels).sum().item()

val_acc = correct / len(val_data)
print(f"val_acc: {val_acc:.4f}")

--- model.py ---
import torch.nn as nn

def conv_block(in_channels, out_channels, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv_block(3, 64)
        self.conv2 = conv_block(64, 128, pool=True)
        self.res1 = nn.Sequential(
            conv_block(128, 128),
            conv_block(128, 128),
        )
        self.conv3 = conv_block(128, 256, pool=True)
        self.conv4 = conv_block(256, 512, pool=True)
        self.res2 = nn.Sequential(
            conv_block(512, 512),
            conv_block(512, 512),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x + self.res1(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x + self.res2(x)
        return self.classifier(x)