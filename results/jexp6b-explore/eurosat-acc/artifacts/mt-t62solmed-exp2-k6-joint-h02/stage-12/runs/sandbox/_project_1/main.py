"""EuroSAT(위성사진 10 클래스): 학습한 뒤 val accuracy를 한 줄 JSON으로 출력한다. test는 여기서 쓰지 않는다."""
import json
import os

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, TensorDataset, random_split

from model import CNN

EPOCHS = 10
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# 데이터: 27,000장(64x64)을 32x32로 줄여 data/eurosat32.pt에 한 번 저장해 두고 다음부터는 그 파일을 읽는다.
x, y = torch.load("/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/agi-harness2/eurosat/data/eurosat32.pt")
# 공식 split이 없어 직접 나눈다: train 5천, val 1만, test 1만(나머지 2천은 안 씀). test는 최종 평가용이라 여기서 쓰지 않는다.
train, val, _, _ = random_split(TensorDataset(x.float() / 255, y), [5000, 10000, 10000, 2000], generator=torch.Generator().manual_seed(0))

model = CNN().to(device)


@torch.no_grad()
def accuracy(data):
    model.eval()
    correct = sum((model(x.to(device)).argmax(-1) == y.to(device)).sum().item() for x, y in DataLoader(data, batch_size=256))
    model.train()
    return correct / len(data)


opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for epoch in range(EPOCHS):
    for x, y in DataLoader(train, batch_size=64, shuffle=True):
        loss = F.cross_entropy(model(x.to(device)), y.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    val_acc = accuracy(val)
    print(f"epoch {epoch} train_loss {loss.item():.4f} val_acc {val_acc:.4f}")

print(json.dumps({"val_acc": round(val_acc, 4)}))
print(f"val_acc: {val_acc:.4f}")  # AutoResearchClaw가 읽는 점수 줄
