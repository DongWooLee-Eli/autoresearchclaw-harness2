"""과제 데이터를 <저장소>/agi-harness2/<과제>/data 에 받는다. 한 번만 실행하면 된다 (약 300MB 내려받음).
사용: python arc-runs/prepare-data.py"""
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

root = Path(__file__).resolve().parent.parent / "agi-harness2"

torchvision.datasets.CIFAR10(str(root / "cifar10/data"), train=True, download=True)

# EuroSAT: 27,000장(64x64)을 2x2 평균으로 32x32로 줄여 저장한다.
path = root / "eurosat/data/eurosat32.pt"
if not path.exists():
    raw = torchvision.datasets.EuroSAT(str(path.parent), download=True, transform=torchvision.transforms.ToTensor())
    x = torch.stack([F.avg_pool2d(img, 2) for img, _ in raw])
    torch.save(((x * 255).round().byte(), torch.tensor(raw.targets)), path)

path = root / "shakespeare/data/input.txt"
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt", path)
print("데이터 준비 끝:", root)
