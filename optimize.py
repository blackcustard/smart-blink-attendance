import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import time
import os

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32*8*8, 64),
            nn.ReLU(),
            nn.Linear(64,2)
        )
    def forward(self, x): return self.net(x)

transform = T.Compose([
    T.Grayscale(),
    T.Resize((32,32)),
    T.ToTensor()
])

data = ImageFolder("eye_dataset", transform=transform)
loader = DataLoader(data, batch_size=32, shuffle=True)

# load baseline
model = TinyCNN()
model.load_state_dict(torch.load("baseline.pth"))

# PRUNE 40%
for m in model.modules():
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        prune.l1_unstructured(m, name="weight", amount=0.4)

torch.save(model.state_dict(), "pruned.pth")
print("Saved pruned model.")

# QUANTIZE (int8)
model_q = torch.quantization.quantize_dynamic(
    model, {nn.Linear}, dtype=torch.qint8
)
torch.save(model_q.state_dict(), "quantized.pth")
print("Saved quantized model.")
