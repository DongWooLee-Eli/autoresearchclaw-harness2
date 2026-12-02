"""CIFAR-10: 학습한 뒤 val accuracy를 한 줄 JSON으로 출력한다. test는 여기서 쓰지 않는다."""
import json

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, random_split

from model import CNN

EPOCHS = 10
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# 데이터: 공식 train 5만 장에서 train 5천, val 1만을 뽑는다(나머지 3만 5천은 안 씀). 공식 test 1만 장은 최종 평가용이라 여기서 읽지 않는다.
tf = torchvision.transforms.ToTensor()
full = torchvision.datasets.CIFAR10("/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/cifar10/data", train=True, download=False, transform=tf)
train, val, _ = random_split(full, [5000, 10000, 35000], generator=torch.Generator().manual_seed(0))

model = CNN().to(device)


@torch.no_grad()
def accuracy(data):
    model.eval()
    correct = sum((model(x.to(device)).argmax(-1) == y.to(device)).sum().item() for x, y in DataLoader(data, batch_size=256))
    model.train()
    return correct / len(data)


opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
steps, reached = 0, None  # 점수: val_acc가 처음 0.50 이상으로 측정된 시점의 optimizer step 수
for epoch in range(EPOCHS):
    for x, y in DataLoader(train, batch_size=64, shuffle=True):
        loss = F.cross_entropy(model(x.to(device)), y.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1
        if steps % 10 == 0:
            val_acc = accuracy(val)
            print(f"step {steps} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")
            if val_acc >= 0.50:
                reached = steps
                break
    if reached:
        break

print(json.dumps({"val_acc": round(val_acc, 4), "steps": reached}))
print(f"val_acc: {val_acc:.4f}")
print(f"steps: {reached if reached else 10**9}")  # 못 넘으면 실격(10억)
